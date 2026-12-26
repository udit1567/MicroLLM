# Micro LLM

A small GPT-style, decoder-only Transformer written from scratch in PyTorch.
It learns to predict the next character of `data.txt`, then writes new text one
character at a time.

## Quick start

```bash
# 1. Create and activate a virtual environment (skip creation if .venv exists)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies (numpy only silences a PyTorch startup warning)
pip install torch numpy

# 3. Train
python train.py

# 4. Generate (asks for a prompt)
python generate.py
```

Apple Silicon (MPS) is used automatically when available, otherwise the CPU.

More ways to generate:

```bash
python generate.py --prompt "Who is Udit?" --temperature 0.3
python generate.py --prompt "What is SmartHive V2?" --temperature 0.3 --max_new_tokens 150
python generate.py --prompt "Udit" --checkpoint checkpoint_best.pt
```

- **temperature**: below 1 is safer and more repetitive, above 1 more surprising.
- **top_k**: sample only from the k most likely characters (0 = no limit).

`data.txt` describes Udit Maurya, using facts from
https://uditmaurya-dev.vercel.app/ (collected December 2026). For best results,
prompt with a question worded as it is in that file and a low temperature. The
model continues text rather than understanding questions, so it can mix up facts
and will make up an answer to anything the file doesn't cover.

To change what it knows, edit `data.txt` and train again. Don't put new facts in
the last 10% of the file: that part is held out for validation and never trained
on. It currently holds a recap of facts stated earlier. The model only knows
characters that appear in that file; `generate.py` skips any others.

## How it works

```text
"Who is Udi"
   |  tokenizer: each character becomes an integer id      (train.py)
   v
token embedding + position embedding                       (model.py)
   v
decoder block x 4                                          (model.py)
   |   x = x + attention(norm(x))     tokens share info    (attention.py)
   |   x = x + feedforward(norm(x))   each token processes (feedforward.py)
   v
layer norm -> linear layer -> one score per character      (model.py)
   v
temperature + top-k -> sample "t" -> append -> repeat      (generate.py)
```

Suggested reading order: `config.py`, `attention.py`, `feedforward.py`,
`model.py`, `train.py`, `generate.py`.

**Why the causal mask matters.** Training predicts the next character at every
position at once. Without the mask, a position could look ahead and copy the
answer, and would learn nothing useful for generation.

**Reading the loss.** The text has 68 distinct characters, so random
guessing gives a loss of about ln(68) = 4.22. Training should start near there
and fall.

## Overfitting

The model has about 817,000 parameters and the text about 7,500
characters, so it can simply memorise the text. A run on this data gave:

| step | train loss | val loss | |
|-----:|-----------:|---------:|---|
| 0    | 4.28 | 4.27 | random guessing |
| 400  | 1.39 | 1.42 | learning general patterns |
| 1000 | 0.33 | 0.90 | best validation loss |
| 1500 | 0.19 | 1.02 | memorising |

Validation loss is measured on the last 10% of the text, which is never trained
on. Because that part restates earlier facts, its loss looks better than it would
on truly new text. Training saves two checkpoints so you can compare them:

- `checkpoint.pt` (default): the final model. Largely repeats phrases from
  `data.txt`, which is what you want for recalling facts.
- `checkpoint_best.pt`: lowest validation loss. It has memorised less, so
  it garbles more words and facts.

Neither is a bug: a few thousand characters are not enough to learn English.
With so little validation text, the val loss is also only a rough guide.

To reduce overfitting, most effective first:

1. Add more text.
2. Shrink the model (`embed_dim`, `num_layers`).
3. Train for fewer steps (`max_steps`).
4. Raise `dropout`.

## Experiments to try

- Set `num_layers = 1` and see how the text changes.
- Generate with `--temperature 0.2`, then `1.5`.
- Remove the `masked_fill` line in `attention.py` and retrain. The loss drops
  suspiciously low, but generated text gets worse: the model learned to cheat.
