"""Network checks with synthetic tensors only. No internet or pretrained files."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from mix_reply.models import FrozenE5, HashEncoder, ReplyModel


def test_smoke_encoder_reproducible_across_batches():
    texts = ["八点半", "何時から？", "八点半", "Can you heal?"]
    a = HashEncoder().encode(texts, batch_size=1)
    b = HashEncoder().encode(texts, batch_size=3)
    assert a.shape == (4, 384)
    assert a.dtype == torch.float32 and a.device.type == "cpu"
    assert torch.equal(a, b) and torch.equal(a[0], a[2])
    assert not torch.equal(a[0], a[1])
    torch.testing.assert_close(a.norm(dim=-1), torch.ones(4))
    assert HashEncoder().encode([]).shape == (0, 384)


def test_e5_local_loading_prefix_mask_and_normalization(tmp_path, monkeypatch):
    seen = []

    def tokenize(texts, *, max_length, padding, truncation, return_tensors):
        seen.extend(texts)
        assert max_length == 128 and padding and truncation and return_tensors == "pt"
        return {"attention_mask": torch.tensor([[1, 1, 0]] * len(texts))}

    class TinyE5(torch.nn.Module):
        config = SimpleNamespace(hidden_size=384)

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, attention_mask):
            assert not self.training and not torch.is_grad_enabled()
            # The deliberately huge third token must be excluded from mean pooling.
            x = torch.zeros(*attention_mask.shape, 384)
            x[:, 0, 0], x[:, 1, 1], x[:, 2, 2] = 3.0, 4.0, 1000.0
            return SimpleNamespace(last_hidden_state=x * self.scale)

    def local_loader(value):
        def load(path, *, local_files_only):
            assert path == tmp_path and local_files_only
            return value

        return SimpleNamespace(from_pretrained=load)

    fake = SimpleNamespace(AutoModel=local_loader(TinyE5()), AutoTokenizer=local_loader(tokenize))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    encoder = FrozenE5(tmp_path, device="cpu")
    vectors = encoder.encode(["hi", "你好"], batch_size=1)
    assert seen == ["query: hi", "query: 你好"]
    assert not encoder.model.scale.requires_grad
    assert not vectors.requires_grad and vectors.shape == (2, 384)
    torch.testing.assert_close(vectors[:, :3], torch.tensor([[0.6, 0.8, 0.0]] * 2))
    assert encoder.encode([]).shape == (0, 384)


def test_message_logits_exclude_draft_and_ignore_padding():
    torch.manual_seed(7)
    model = ReplyModel().eval()
    history = torch.randn(2, 32, 384)
    draft = torch.randn(2, 384)
    features = torch.randn(2, 32, 10)
    mask = torch.ones(2, 32, dtype=torch.bool)
    mask[0, 2:] = False
    history[~mask] = float("nan")
    features[~mask] = float("nan")
    with torch.no_grad():
        logits = model(history, draft, features, mask)
        short = model(history[:1, :2], draft[:1], features[:1, :2], mask[:1, :2])
    assert logits.shape == (2, 32, 3)
    assert torch.isfinite(logits).all()
    assert not logits[~mask].any()
    torch.testing.assert_close(logits[0, :2], short[0], atol=1e-5, rtol=1e-5)


def test_empty_history_and_invalid_inputs():
    model = ReplyModel(input_dim=8, hidden_dim=8, num_heads=2, num_layers=1, max_history=2)
    h, d, f = torch.randn(1, 3, 8), torch.randn(1, 8), torch.zeros(1, 3, 10)
    mask = torch.zeros(1, 3, dtype=torch.bool)
    assert model(h[:, :0], d, f[:, :0], mask[:, :0]).shape == (1, 0, 3)
    with pytest.raises(ValueError, match="max_history"):
        model(h, d, f, mask)
    with pytest.raises(ValueError, match="mask"):
        model(h[:, :2], d, f[:, :2], mask[:, :2].float())


def test_cross_entropy_reaches_fusion_attention_and_classifier():
    torch.manual_seed(17)
    model = ReplyModel(input_dim=8, hidden_dim=16, num_heads=2, num_layers=1, dropout=0)
    history = torch.randn(2, 3, 8, requires_grad=True)
    draft = torch.randn(2, 8, requires_grad=True)
    features = torch.randn(2, 3, 10, requires_grad=True)
    labels = torch.tensor([[1, 1, 2], [0, 2, -100]])
    mask = labels != -100
    logits = model(history, draft, features, mask)
    F.cross_entropy(logits[mask], labels[mask]).backward()
    for module in (model.fusion, model.transformer, model.classifier):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        assert any(p.grad.abs().sum() > 0 for p in module.parameters())
    assert draft.grad.abs().sum() > 0 and features.grad[mask].abs().sum() > 0
    assert not history.grad[~mask].any() and not features.grad[~mask].any()
