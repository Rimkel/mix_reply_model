"""Export E5, tokenizer, reply weights and feature schema for the Python predictor."""
import argparse
from _bootstrap import ROOT
from mix_reply.inference.export import export_bundle
from mix_reply.utils.runtime import resolve

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True, help="New path, e.g. exports/v1")
    args = parser.parse_args()
    export_bundle(resolve(args.run), resolve(args.out))
    print(f"Exported to {resolve(args.out)}")
