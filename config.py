"""All hyperparameters live here, so experiments only need edits in one place."""

from dataclasses import dataclass

import torch


@dataclass
class Config:
    # --- Model shape ---
    context_length: int = 128  # T: how many characters the model can look back at
    embed_dim: int = 128       # C: size of the vector that represents each character
    num_heads: int = 4         # attention heads per block (must divide embed_dim)
    num_layers: int = 4        # how many decoder blocks are stacked
    dropout: float = 0.2       # randomly zero 20% of values in training (fights overfitting)

    # --- Training ---
    batch_size: int = 32       # B: sequences processed in parallel per step
    learning_rate: float = 1e-3
    weight_decay: float = 0.01  # gently pulls weights toward zero (fights overfitting)
    max_steps: int = 3000      # number of weight updates
    eval_interval: int = 250   # print losses every N steps
    eval_batches: int = 20     # batches averaged for each printed loss
    val_fraction: float = 0.1  # share of the text held out to detect overfitting
    seed: int = 1337

    # --- Files ---
    data_path: str = "data.txt"
    checkpoint_path: str = "checkpoint.pt"            # weights after the last step
    best_checkpoint_path: str = "checkpoint_best.pt"  # weights with lowest validation loss


def get_device() -> str:
    """Use the Apple Silicon GPU (MPS) when available, otherwise the CPU."""
    return "mps" if torch.backends.mps.is_available() else "cpu"
