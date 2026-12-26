"""Measure forced-choice baselines on validation windows only."""
import argparse
import json
from _bootstrap import ROOT
from mix_reply.data.embeddings import encoder_info, split_embeddings
from mix_reply.data.splits import load_part
from mix_reply.evaluation import baseline_predictions, evaluate
from mix_reply.utils.runtime import config, device, write_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["last", "cosine", "both"], default="both")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cfg = config()
    rows = load_part(cfg, "validation")
    vectors = None
    if args.method != "last":
        vectors = split_embeddings(cfg, {"validation": rows}, device(args.device), encoder_info(cfg))
    for method in (("last", "cosine") if args.method == "both" else (args.method,)):
        metrics = evaluate(rows, baseline_predictions(rows, method, vectors))
        write_json(ROOT / "runs" / "baselines" / f"{method}.json", metrics)
        print(method, json.dumps(metrics, ensure_ascii=False, indent=2))
