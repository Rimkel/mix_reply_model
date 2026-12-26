"""Frozen text encoders. Both return ordinary CPU float32 tensors for caching."""

from hashlib import blake2b
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F


class FrozenE5:
    """Encode both sides using the same multilingual E5 sentence convention."""

    dim = 384

    def __init__(self, model_path: str | Path, device: str | torch.device, max_length: int = 128):
        path = Path(model_path)
        if not path.is_dir():
            raise FileNotFoundError(f"Missing local multilingual-e5-small directory: {path}")
        if max_length < 4:
            raise ValueError("max_length must leave room for the E5 prefix and special tokens")

        # Lazy import keeps the smoke path independent of Transformers and its model files.
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True)
        if self.model.config.hidden_size != self.dim:
            raise ValueError(f"Expected a {self.dim}-dimensional multilingual-e5-small encoder")
        self.model.requires_grad_(False).eval().to(self.device)

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 32) -> Tensor:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        vectors = []
        for start in range(0, len(texts), batch_size):
            encoded = self.tokenizer(
                ["query: " + text for text in texts[start : start + batch_size]],
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in encoded.items()}
            tokens = self.model(**inputs).last_hidden_state.float()
            valid = inputs["attention_mask"].unsqueeze(-1).bool()
            pooled = tokens.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)
            vectors.append(F.normalize(pooled, dim=-1).cpu())
        return torch.cat(vectors, dim=0) if vectors else torch.empty(0, self.dim, dtype=torch.float32)


class HashEncoder:
    """Stable character unigram/bigram features for offline plumbing tests only."""

    def __init__(self, dim: int = 384):
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim

    def encode(self, texts: list[str], batch_size: int = 32) -> Tensor:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        vectors = torch.zeros(len(texts), self.dim, dtype=torch.float32)
        for i, text in enumerate(texts):
            padded = "^" + text + "$"
            bins = [0] * self.dim
            for n in (1, 2):
                for j in range(len(padded) - n + 1):
                    gram = padded[j : j + n].encode("utf-8")
                    digest = blake2b(gram, digest_size=8).digest()
                    bins[int.from_bytes(digest, "little") % self.dim] += 1
            vectors[i] = torch.tensor(bins, dtype=torch.float32)
        return F.normalize(vectors, dim=-1)
