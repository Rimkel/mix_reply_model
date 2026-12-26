"""Trainable network above the frozen text embeddings."""

import torch
from torch import Tensor, nn

from .classifier import MessageClassifier
from .feature_fusion import FeatureFusion
from .transformer import MessageTransformer


class ReplyModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 384,
        feature_dim: int = 10,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
        max_history: int = 32,
    ):
        super().__init__()
        if min(input_dim, hidden_dim, num_heads, num_layers, max_history) < 1 or feature_dim < 0:
            raise ValueError("Invalid embedding, feature, attention or context dimensions")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.input_dim = input_dim
        self.feature_dim = feature_dim
        self.max_history = max_history
        self.fusion = FeatureFusion(input_dim, feature_dim, hidden_dim, max_history)
        self.transformer = MessageTransformer(hidden_dim, num_heads, num_layers, dropout)
        self.classifier = MessageClassifier(hidden_dim, dropout)

    def forward(self, history: Tensor, draft: Tensor, features: Tensor, mask: Tensor) -> Tensor:
        """[B,L,D], [B,D], [B,L,F], [B,L] (True = visible) -> [B,L,3]."""
        if history.ndim != 3 or history.size(2) != self.input_dim:
            raise ValueError(f"history must be [batch, length, {self.input_dim}]")
        batch, length = history.shape[:2]
        if length > self.max_history:
            raise ValueError(f"History length exceeds max_history={self.max_history}")
        if draft.shape != (batch, self.input_dim):
            raise ValueError("draft shape must be [batch, input_dim]")
        if features.shape != (batch, length, self.feature_dim):
            raise ValueError("features shape must be [batch, length, feature_dim]")
        if mask.shape != (batch, length) or mask.dtype != torch.bool:
            raise ValueError("mask must be boolean [batch, length] with True on real messages")
        tokens = self.fusion(history, draft, features, mask)
        messages = self.transformer(tokens, mask)
        return self.classifier(messages, mask)
