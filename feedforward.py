"""The Transformer's position-wise feed-forward network."""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """A small neural network applied to each token separately.

    Attention moves information BETWEEN tokens; this layer then processes
    what each token gathered. It expands to 4x the width (the usual GPT
    choice), applies a non-linearity, and shrinks back.
    """

    def __init__(self, embed_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),  # (B, T, C)  -> (B, T, 4C)
            nn.GELU(),                            # smooth non-linearity used by GPT
            nn.Linear(4 * embed_dim, embed_dim),  # (B, T, 4C) -> (B, T, C)
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
