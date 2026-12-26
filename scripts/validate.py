"""Independently re-evaluate the best checkpoint on validation.jsonl."""
import argparse
from _bootstrap import ROOT
from mix_reply.evaluation.runner import score_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="e.g. runs/exp_001")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    score_run(args.run, args.device)
