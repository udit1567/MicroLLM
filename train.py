"""Train the Micro LLM on data.txt.   Usage: python train.py

A note on overfitting
---------------------
100-200 lines is a tiny dataset, and this model has far more parameters than
the text has characters. It can therefore MEMORISE the text instead of learning
general patterns. To make that visible we hold out part of the text:
    train loss falls, val loss falls  -> learning patterns that generalise
    train loss falls, val loss rises  -> memorising (overfitting)
"""

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from config import Config, get_device
from model import MicroLLM


class CharTokenizer:
    """Maps each unique character to an integer id, and back again."""

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.char_to_id = {ch: i for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.char_to_id[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)


def split_data(data: torch.Tensor, config: Config) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split into train/validation parts, coping with very small files."""
    # One sample needs context_length inputs plus 1 extra token for the last target.
    min_tokens = config.context_length + 1
    if len(data) < min_tokens:
        raise SystemExit(
            f"{config.data_path} has {len(data)} characters but at least {min_tokens} are "
            "needed. Add more text or lower context_length in config.py."
        )

    val_size = int(len(data) * config.val_fraction)
    if val_size < min_tokens or len(data) - val_size < min_tokens:
        print("Warning: not enough text for a validation set, so overfitting can't be measured.")
        return data, None
    return data[:-val_size], data[-val_size:]


def find_line_starts(data: torch.Tensor, tokenizer: CharTokenizer, config: Config) -> torch.Tensor:
    """Positions where a line begins (and a full training sample still fits)."""
    if "\n" not in tokenizer.char_to_id:
        return torch.tensor([0])
    after_newline = (data == tokenizer.char_to_id["\n"]).nonzero().flatten() + 1
    starts = torch.cat([torch.tensor([0]), after_newline])
    return starts[starts < len(data) - config.context_length]


def get_batch(data: torch.Tensor, config: Config, device: str,
              line_starts: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick random chunks of text as inputs, with targets shifted one step ahead.

    For the text "hello" and context_length 4:
        input  x = h e l l
        target y = e l l o     (the correct next character at every position)

    If line_starts is given, half of the chunks begin at the start of a line.
    A prompt always begins at position 0, so the model needs practice with
    questions that begin there, not only with chunks cut mid-sentence.
    """
    T = config.context_length
    starts = torch.randint(len(data) - T, (config.batch_size,))
    if line_starts is not None:
        half = config.batch_size // 2
        starts[:half] = line_starts[torch.randint(len(line_starts), (half,))]
    starts = starts.tolist()
    x = torch.stack([data[i : i + T] for i in starts])
    y = torch.stack([data[i + 1 : i + T + 1] for i in starts])
    return x.to(device), y.to(device)


def compute_loss(model: MicroLLM, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy: low when the correct next character got a high probability."""
    logits = model(x)  # (B, T, vocab_size)
    # cross_entropy wants a flat list of predictions, so merge B and T.
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.no_grad()  # we are only measuring, so no gradients are needed
def estimate_loss(model: MicroLLM, data: torch.Tensor, config: Config, device: str) -> float:
    """Average several batches, because a single batch gives a noisy loss."""
    model.eval()  # turn dropout off
    losses = [
        compute_loss(model, *get_batch(data, config, device)).item()
        for _ in range(config.eval_batches)
    ]
    model.train()  # turn dropout back on
    return sum(losses) / len(losses)


def save_checkpoint(path: str, model: MicroLLM, tokenizer: CharTokenizer, config: Config) -> None:
    """Save everything generate.py needs to rebuild this exact model."""
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": asdict(config),
            "chars": tokenizer.chars,
        },
        path,
    )


def main() -> None:
    config = Config()
    torch.manual_seed(config.seed)
    device = get_device()

    # 1. Read the text and turn it into token ids.
    path = Path(config.data_path)
    if not path.exists():
        raise SystemExit(f"{path} not found. Create it with some training text first.")
    text = path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_data, val_data = split_data(data, config)
    line_starts = find_line_starts(train_data, tokenizer, config)

    # 2. Create the model and the optimizer that updates its weights.
    model = MicroLLM(config, tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    # Take big steps early on and smaller, more careful ones towards the end.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_steps)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | characters: {len(data):,} | "
          f"vocabulary: {tokenizer.vocab_size} | parameters: {num_params:,}")

    # 3. The training loop.
    best_val_loss = float("inf")
    best_step = 0
    for step in range(config.max_steps + 1):
        # Report progress now and then.
        if step % config.eval_interval == 0 or step == config.max_steps:
            message = f"step {step:5d} | train loss {estimate_loss(model, train_data, config, device):.4f}"
            if val_data is not None:
                val_loss = estimate_loss(model, val_data, config, device)
                message += f" | val loss {val_loss:.4f}"
                if val_loss < best_val_loss:
                    best_val_loss, best_step = val_loss, step
                    save_checkpoint(config.best_checkpoint_path, model, tokenizer, config)
            print(message)

        if step == config.max_steps:
            break  # the last pass only reports the final loss

        x, y = get_batch(train_data, config, device, line_starts)
        loss = compute_loss(model, x, y)       # forward pass: how wrong are we?
        optimizer.zero_grad()                  # clear gradients from the last step
        loss.backward()                        # backward pass: how to change each weight?
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid huge updates
        optimizer.step()                       # nudge the weights
        scheduler.step()                       # lower the learning rate a little

    # 4. Save the final model.
    save_checkpoint(config.checkpoint_path, model, tokenizer, config)
    print(f"\nSaved final model to {config.checkpoint_path}")
    if val_data is not None:
        print(f"Saved best-validation model (step {best_step}, val loss {best_val_loss:.4f}) "
              f"to {config.best_checkpoint_path}")
        if best_step < config.max_steps:
            print("Validation loss was lowest before the end of training: after that point the "
                  "model was mostly memorising. See 'Overfitting' in README.md.")


if __name__ == "__main__":
    main()
