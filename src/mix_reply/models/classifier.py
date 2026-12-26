"""Shared message classifier. Output classes: not_direct, possible, confirmed."""

from torch import Tensor, nn


class MessageClassifier(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, 3)

    def forward(self, messages: Tensor, mask: Tensor) -> Tensor:
        # 输出原始分数给交叉熵。损失和评测仍需显式排除补齐位置。
        logits = self.output(self.dropout(messages))
        return logits.masked_fill(~mask.unsqueeze(-1), 0)
