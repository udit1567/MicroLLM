"""The decoder-only Transformer (GPT-style) language model.

    token ids -> token + position embeddings -> N decoder blocks
              -> layer norm -> linear layer -> a score for every possible next token
"""

import torch
import torch.nn as nn

from attention import MultiHeadAttention
from config import Config
from feedforward import FeedForward


class DecoderBlock(nn.Module):
    """Attention (tokens communicate), then feed-forward (each token "thinks").

    The `x + ...` parts are residual connections: each layer adds a correction
    to x instead of replacing it, which keeps gradients flowing in deep stacks.
    LayerNorm is applied before each layer ("pre-norm", as in GPT-2) to keep
    values in a stable range.
    """

    def __init__(self, config: Config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.attention = MultiHeadAttention(
            config.embed_dim, config.num_heads, config.context_length, config.dropout
        )
        self.norm2 = nn.LayerNorm(config.embed_dim)
        self.feedforward = FeedForward(config.embed_dim, config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.feedforward(self.norm2(x))
        return x


class MicroLLM(nn.Module):
    def __init__(self, config: Config, vocab_size: int):
        super().__init__()
        self.context_length = config.context_length

        # WHAT each token is: one learned vector per vocabulary entry.
        self.token_embedding = nn.Embedding(vocab_size, config.embed_dim)
        # WHERE each token is: attention alone has no built-in sense of order.
        self.position_embedding = nn.Embedding(config.context_length, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.num_layers)]
        )

        self.final_norm = nn.LayerNorm(config.embed_dim)
        # Converts each token's vector into one score per vocabulary entry.
        self.output_layer = nn.Linear(config.embed_dim, vocab_size)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Start with small random weights (GPT-2 uses std = 0.02)."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """(B, T) token ids -> (B, T, vocab_size) scores, called "logits".

        logits[:, t] is the prediction for the token at position t + 1.
        """
        _, T = token_ids.shape
        if T > self.context_length:
            raise ValueError(f"Sequence length {T} exceeds context_length {self.context_length}")

        positions = torch.arange(T, device=token_ids.device)  # 0, 1, ..., T-1

        # (B, T, C) + (T, C): the position vectors are shared by the whole batch.
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)  # the shape stays (B, T, C) throughout

        return self.output_layer(self.final_norm(x))
