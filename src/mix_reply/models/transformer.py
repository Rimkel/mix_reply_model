"""Bidirectional attention over one draft token and the visible history."""

import torch
from torch import Tensor, nn


class MessageTransformer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_layers: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=4 * hidden_dim,
                activation="gelu",
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, tokens: Tensor, mask: Tensor) -> Tensor:
        # PyTorch 的 key_padding_mask 使用 True 表示忽略。草稿永远可见。
        draft_padding = mask.new_zeros((mask.size(0), 1))
        padding = torch.cat((draft_padding, ~mask), dim=1)
        for layer in self.layers:
            tokens = layer(tokens, src_key_padding_mask=padding)
        return self.norm(tokens[:, 1:])
