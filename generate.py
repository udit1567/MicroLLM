"""Generate text with a trained checkpoint.

Usage:
    python generate.py                                  (asks for a prompt)
    python generate.py --prompt "Who is Udit?" --temperature 0.8 --top_k 10
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from config import Config, get_device
from model import MicroLLM
from train import CharTokenizer


def load_model(path: str, device: str) -> tuple[MicroLLM, CharTokenizer]:
    if not Path(path).exists():
        raise SystemExit(f"{path} not found. Run 'python train.py' first.")
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    # Use the saved config, so later edits to config.py can't cause shape mismatches.
    config = Config(**checkpoint["config"])
    tokenizer = CharTokenizer(checkpoint["chars"])
    model = MicroLLM(config, tokenizer.vocab_size).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()  # turn dropout off
    return model, tokenizer


def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    """Choose one token id from (1, vocab_size) scores. Returns shape (1, 1)."""
    # Temperature: below 1 = safer and more repetitive, above 1 = more surprising.
    logits = logits / temperature

    # Top-k: rule out everything except the k highest-scoring tokens.
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        kth_best = torch.topk(logits, k).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))

    # Turn scores into probabilities, then roll the weighted dice.
    probabilities = F.softmax(logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)


@torch.no_grad()
def generate(model: MicroLLM, token_ids: torch.Tensor, max_new_tokens: int,
             temperature: float, top_k: int) -> torch.Tensor:
    """Autoregressive loop: predict a token, append it, feed it all back in."""
    for _ in range(max_new_tokens):
        # The model can only look at the last context_length tokens.
        context = token_ids[:, -model.context_length:]
        logits = model(context)
        # Only the last position predicts a token we don't have yet.
        next_token = sample_next_token(logits[:, -1, :], temperature, top_k)
        token_ids = torch.cat([token_ids, next_token], dim=1)
    return token_ids


def main() -> None:
    defaults = Config()
    parser = argparse.ArgumentParser(description="Generate text with the Micro LLM.")
    parser.add_argument("--prompt", help="starting text (asked for if omitted)")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8, help="must be above 0")
    parser.add_argument("--top_k", type=int, default=10, help="0 disables top-k filtering")
    parser.add_argument("--checkpoint", default=defaults.checkpoint_path)
    args = parser.parse_args()
    if args.temperature <= 0:
        parser.error("--temperature must be greater than 0 (try 0.1 for near-deterministic text)")
    if args.top_k < 0:
        parser.error("--top_k must be 0 or more")

    device = get_device()
    model, tokenizer = load_model(args.checkpoint, device)
    prompt = args.prompt if args.prompt is not None else input("Enter a starting prompt: ")

    # The model only knows characters that appeared in its training text.
    unknown = sorted(set(prompt) - set(tokenizer.chars))
    if unknown:
        print(f"Note: ignoring characters not seen in training: {unknown}")
        prompt = "".join(ch for ch in prompt if ch in tokenizer.char_to_id)
    if not prompt:
        # The model needs at least one token to start from.
        prompt = "\n" if "\n" in tokenizer.char_to_id else tokenizer.chars[0]

    token_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    output = generate(model, token_ids, args.max_new_tokens, args.temperature, args.top_k)

    print("\n--- Generated text ---")
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
