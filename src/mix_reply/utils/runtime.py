"""Use project-relative defaults even when scripts are launched elsewhere."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from datetime import datetime, timezone

import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
CLASSES = ("not_direct", "possible", "confirmed")


def resolve(path):
    return (ROOT / Path(path)).resolve()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def config(override=None):
    cfg = {}
    for filename in ("dataset", "model", "train"):
        cfg.update(yaml.safe_load((ROOT / "configs" / f"{filename}.yaml").read_text("utf-8")))
    if override:
        diff = yaml.safe_load(resolve(override).read_text("utf-8"))
        for section, params in diff.items():
            if section not in cfg or not isinstance(params, dict):
                raise ValueError(f"Unknown config section: {section}")
            for key, value in params.items():
                if key not in cfg[section]:
                    raise ValueError(f"Unknown option: {section}.{key}")
                cfg[section][key] = value
    return cfg


def device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install CUDA PyTorch or select --device cpu.")
    return torch.device(requested)


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_run(name, root=None):
    base = Path(root) if root is not None else ROOT / "runs"
    name = name or datetime.now(timezone.utc).strftime("exp_%Y%m%d_%H%M%S_UTC")
    if not name or name in {".", ".."} or Path(name).name != name or ":" in name:
        raise ValueError("Use a simple run name, not a path.")
    folder = base / name
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "checkpoints").mkdir()
    (folder / "logs").mkdir()
    return folder


def environment(dev):
    from importlib.metadata import version
    return {"python": sys.version, "torch": str(torch.__version__),
            "transformers": version("transformers"), "device": str(dev),
            "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None}


def atomic_save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        torch.save(data, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
