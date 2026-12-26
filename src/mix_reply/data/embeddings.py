"""Cache the frozen encoder outputs by content, model files and tokenization."""
import hashlib
import json
from pathlib import Path

import torch
from ..models import FrozenE5
from ..utils.runtime import atomic_save, resolve, sha256
from .dataset import collect_texts

E5_FILES = ("config.json", "model.safetensors", "special_tokens_map.json",
            "tokenizer.json", "tokenizer_config.json")
E5_REPO = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CHECKSUMS = {
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}


def verify_encoder(path):
    path = Path(path)
    for name in E5_FILES:
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing {path / name}. Run scripts/download_encoder.py first.")
    hashes = {name: sha256(path / name) for name in E5_FILES}
    for name, expected in CHECKSUMS.items():
        if hashes[name] != expected:
            raise ValueError(f"Different E5 file: {name}. Check the pinned revision.")
    return hashes


def encoder_info(cfg, directory=None):
    from importlib.metadata import version
    enc = cfg["encoder"]
    if enc["repo"] != E5_REPO:
        raise ValueError("This version supports only the pinned E5-small model.")
    return {"revision": E5_REVISION, "repo": E5_REPO, "max_length": enc["max_length"],
            "prefix": "query: ", "pooling": "masked_mean_l2", "transformers": version("transformers"),
            "files": verify_encoder(directory or resolve(enc["path"]))}


def split_embeddings(cfg, parts, dev, info):
    """Only open the explicitly requested parts. No implicit access to the test set."""
    enc, cache = cfg["encoder"], resolve(cfg["dataset"]["cache_dir"])
    model, result = None, {}
    for split, rows in parts.items():
        texts = collect_texts(rows)
        payload = json.dumps([info, texts], ensure_ascii=False, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        path = cache / f"{split}-{digest[:24]}.pt"
        if path.exists():
            stored = torch.load(path, map_location="cpu", weights_only=True)
            if stored["digest"] != digest:
                raise ValueError(f"Stale embedding cache: {path}")
            matrix = stored["vectors"]
        else:
            if model is None:
                model = FrozenE5(resolve(enc["path"]), dev, enc["max_length"])
            matrix = model.encode(texts, enc["batch_size"])
            atomic_save({"digest": digest, "vectors": matrix}, path)
        if matrix.shape != (len(texts), cfg["model"]["input_dim"]) or not torch.isfinite(matrix).all():
            raise ValueError(f"Invalid embedding cache: {path}")
        result.update(zip(texts, matrix, strict=True))
    return result
