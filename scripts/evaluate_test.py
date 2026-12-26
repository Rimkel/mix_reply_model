"""Final evaluation on held-out test data, after all model decisions are frozen."""
import argparse
from _bootstrap import ROOT
from mix_reply.evaluation.runner import score_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confirm-final", action="store_true", required=True,
                        help="I have frozen the model and evaluation protocol")
    args = parser.parse_args()
    score_run(args.run, args.device, final=True)
