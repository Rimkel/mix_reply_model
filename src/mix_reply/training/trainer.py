import json
import random
from time import perf_counter

import torch
import yaml

from ..data import FEATURE_NAMES, collate
from ..evaluation import evaluate, error_records
from ..inference.predictor import tensors, classify
from ..models import ReplyModel
from ..utils.runtime import CLASSES, environment, seed_all, write_json
from .checkpoint import save_checkpoint
from .losses import class_weights, message_loss
from .optimizer import make_optimizer


def fit(cfg, train_rows, valid_rows, embeddings, run, dev, provenance):
    settings = cfg["train"]
    for key in ("batch_size", "epochs", "patience"):
        if not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"Invalid {key}")
    train_rows = [r for r in train_rows if r["context"]]
    if not any(r["context"] for r in valid_rows):
        raise ValueError("Validation requires nonempty windows")
    seed_all(settings["seed"])
    counts, weights = class_weights(train_rows, settings["class_weights"])
    model = ReplyModel(**cfg["model"]).to(dev)
    optimizer = make_optimizer(model, settings)
    metadata = {"config": cfg, "features": list(FEATURE_NAMES), "labels": list(CLASSES),
                "counts": counts.tolist(), "class_weights": weights.tolist(),
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "provenance": provenance, "environment": environment(dev)}
    write_json(run / "metadata.json", metadata)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), "utf-8")
    weights = weights.to(dev)
    size = settings["batch_size"]
    best, best_epoch = -1.0, 0
    for epoch in range(1, settings["epochs"] + 1):
        start = perf_counter()
        model.train()
        order = list(train_rows)
        random.Random(settings["seed"] + epoch).shuffle(order)
        total_loss, total_weight = 0.0, 0.0
        for offset in range(0, len(order), size):
            batch = collate(order[offset:offset + size], embeddings)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**tensors(batch, dev))
            loss_sum, weight = message_loss(logits, batch["labels"].to(dev), weights)
            loss = loss_sum / weight
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad_norm"],
                                           error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss_sum.item()
            total_weight += weight.item()
        preds = classify(model, valid_rows, embeddings, dev, size)
        scores = evaluate(valid_rows, preds)
        score = scores["macro_f1"]
        line = {"epoch": epoch, "train_loss": total_loss / total_weight,
                "validation_macro_f1": score, "seconds": round(perf_counter() - start, 3)}
        print(json.dumps(line), flush=True)
        with (run / "logs" / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        save_checkpoint(run / "checkpoints" / "last.pt", model, optimizer, epoch, metadata, score)
        if score > best:
            best, best_epoch = score, epoch
            save_checkpoint(run / "checkpoints" / "best.pt", model, None, epoch, metadata, score)
            write_json(run / "metrics.json", {"epoch": epoch, "validation": scores})
            with (run / "errors.jsonl").open("w", encoding="utf-8") as f:
                for record in error_records(valid_rows, preds):
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        elif epoch - best_epoch >= settings["patience"]:
            break
    return {"best_epoch": best_epoch, "validation_macro_f1": best}
