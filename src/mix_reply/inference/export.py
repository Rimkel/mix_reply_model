"""A portable weights bundle for the Python predictor, without optimizer or raw data."""
import shutil
from pathlib import Path

from safetensors.torch import save_file

from ..data.embeddings import E5_FILES, encoder_info
from ..training.checkpoint import load_checkpoint
from ..utils.runtime import resolve, write_json, sha256


def export_bundle(run, target):
    model, meta = load_checkpoint(run, "cpu")
    cfg = meta["config"]
    if encoder_info(cfg) != meta["provenance"]["encoder"]:
        raise ValueError("Mismatch between frozen and current encoder.")
    source = resolve(cfg["encoder"]["path"])
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    (target / "encoder").mkdir()
    for name in E5_FILES:
        shutil.copyfile(source / name, target / "encoder" / name)
    save_file(model.state_dict(), str(target / "reply.safetensors"))
    meta["weights_sha256"] = sha256(target / "reply.safetensors")
    meta["config"]["encoder"]["path"] = "encoder"
    write_json(target / "metadata.json", meta)
