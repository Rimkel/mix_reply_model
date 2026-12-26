"""Classify the visible messages for a single draft, without translation or auto-send."""
import argparse
import json
from _bootstrap import ROOT
from mix_reply.data import collect_texts
from mix_reply.data.embeddings import encoder_info
from mix_reply.inference.predictor import probabilities, load_bundle
from mix_reply.models import FrozenE5
from mix_reply.training.checkpoint import load_checkpoint
from mix_reply.utils.runtime import CLASSES, device, resolve, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="Training run directory")
    source.add_argument("--bundle", help="Export directory")
    parser.add_argument("--input", default="examples/preview.json")
    args = parser.parse_args()
    row = json.loads(resolve(args.input).read_text("utf-8-sig"))
    row = {"context": row["context"], "draft": row["draft"]}
    ids = [m["message_id"] for m in row["context"]]
    if len(set(ids)) != len(ids) or not all(ids):
        parser.error("Each message must have a unique nonempty message_id")
    if not row["draft"]["text"].strip() or not all(m["text"].strip() for m in row["context"]):
        parser.error("Provide nonempty text for all messages and the draft")
    if not ids:
        print("[]")
        return
    dev = device(args.device)
    if args.bundle:
        root = resolve(args.bundle)
        model, meta = load_bundle(root, dev)
        if sha256(root / "reply.safetensors") != meta["weights_sha256"]:
            raise ValueError("Invalid exported weights")
        directory = root / "encoder"
    else:
        model, meta = load_checkpoint(resolve(args.run), dev)
        directory = resolve(meta["config"]["encoder"]["path"])
    cfg = meta["config"]
    if len(ids) > cfg["model"]["max_history"]:
        parser.error("History longer than the trained maximum")
    if encoder_info(cfg, directory) != meta["provenance"]["encoder"]:
        raise ValueError("Incompatible E5 encoder or Transformers version")
    encoder = FrozenE5(directory, dev, cfg["encoder"]["max_length"])
    texts = collect_texts([row])
    vectors = dict(zip(texts, encoder.encode(texts), strict=True))
    probs = probabilities(model, [row], vectors, dev)[0]
    result = [{"message_id": mid, "label": CLASSES[int(p.argmax())],
               "scores": dict(zip(CLASSES, p.tolist(), strict=True))}
              for mid, p in zip(ids, probs, strict=True)]
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
