"""Do not select the test split from the training/validation command."""
import json

from ..data.embeddings import encoder_info, split_embeddings
from ..data.splits import identities, load_part
from ..inference.predictor import classify
from ..training.checkpoint import load_checkpoint
from ..utils.runtime import device, resolve, sha256, write_json
from .evaluator import evaluate


def score_run(run_path, requested_device, *, final=False):
    run = resolve(run_path)
    output = run / ("final_test.json" if final else "validation.json")
    if final and output.exists():
        raise FileExistsError(f"Final test already recorded at {output}")
    dev = device(requested_device)
    model, meta = load_checkpoint(run, dev)
    cfg = meta["config"]
    if final and cfg["dataset"]["pilot_only"]:
        raise ValueError("Use a full-training run for final evaluation.")
    if meta["provenance"]["dataset"] != identities(cfg):
        raise ValueError("Dataset version differs from training.")
    info = encoder_info(cfg)
    if meta["provenance"]["encoder"] != info:
        raise ValueError("Encoder or tokenizer differs from training.")
    split = "test" if final else "validation"
    rows = load_part(cfg, split)
    embeddings = split_embeddings(cfg, {split: rows}, dev, info)
    predictions = classify(model, rows, embeddings, dev, cfg["train"]["batch_size"])
    scores = evaluate(rows, predictions)
    report = {"split": split, "checkpoint": sha256(run / "checkpoints" / "best.pt"),
              "data": identities(cfg)[f"{split}.jsonl"], "scores": scores}
    write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
