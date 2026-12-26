"""Masked (causal) multi-head self-attention, written from scratch.

Shape letters used in the comments:
    B = batch size, T = sequence length, C = embed_dim,
    H = number of heads, D = head_dim = C / H
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Lets every token gather information from itself and EARLIER tokens.

    Each token produces three vectors:
        query - "what am I looking for?"
        key   - "what do I contain?"
        value - "what do I pass on if someone attends to me?"

    Several heads do this side by side, so each can learn a different pattern.
    """

    def __init__(self, embed_dim: int, num_heads: int, context_length: int, dropout: float):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # One layer computes the values for all heads; we split them up later.
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.value = nn.Linear(embed_dim, embed_dim, bias=False)

        # Mixes the results of the separate heads back together.
        self.projection = nn.Linear(embed_dim, embed_dim)

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

        # The causal mask: True on and below the diagonal. For T = 4:
        #     1 0 0 0     token 0 sees only itself
        #     1 1 0 0     token 1 sees tokens 0-1
        #     1 1 1 0     token 2 sees tokens 0-2
        #     1 1 1 1     token 3 sees tokens 0-3
        # A "buffer" moves to the GPU with the model but is not trained.
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, C) -> (B, H, T, D), so each head works independently."""
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # 1. Compute queries, keys and values, each (B, H, T, D).
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))

        # 2. Score every query against every key: (B, H, T, T).
        #    scores[..., i, j] = how relevant token j is to token i.
        #    Dividing by sqrt(D) stops large scores from saturating the softmax.
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        # 3. Hide the future: a score of -infinity becomes probability 0.
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))

        # 4. Turn scores into weights; each row sums to 1.
        weights = F.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)

        # 5. Weighted average of the values: (B, H, T, D).
        out = weights @ v

        # 6. Glue the heads back together: (B, H, T, D) -> (B, T, C).
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.output_dropout(self.projection(out))
