"""Convert each message and the complete draft into a comparison token."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FeatureFusion(nn.Module):
    def __init__(self, input_dim: int, feature_dim: int, hidden_dim: int, max_history: int):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.compare = nn.Sequential(
            nn.Linear(4 * hidden_dim + 1 + feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        # 距离 0 为草稿，1 为最近一条真实消息。与同批其他样本的长度无关。
        self.distance = nn.Embedding(max_history + 1, hidden_dim)
        nn.init.normal_(self.distance.weight, std=0.02)

    def forward(self, history: Tensor, draft: Tensor, features: Tensor, mask: Tensor) -> Tensor:
        history = history.masked_fill(~mask.unsqueeze(-1), 0)
        features = features.masked_fill(~mask.unsqueeze(-1), 0)
        h = self.project(history)
        d = self.project(draft).unsqueeze(1)
        cosine = F.cosine_similarity(history, draft.unsqueeze(1), dim=-1).unsqueeze(-1)
        pairs = torch.cat((h, d.expand_as(h), (h - d).abs(), h * d, cosine, features), dim=-1)
        tokens = torch.cat((d, self.compare(pairs)), dim=1)
        distance = mask.flip(1).long().cumsum(1).flip(1)
        positions = F.pad(distance, (1, 0), value=0)
        return tokens + self.distance(positions)
