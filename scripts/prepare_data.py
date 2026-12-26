"""Read-only checks on development splits. Does not rebuild the supplied corpus."""
import argparse
import json
from _bootstrap import ROOT
from mix_reply.data.splits import development, summarize
from mix_reply.utils.runtime import config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Optional experiment override YAML")
    args = parser.parse_args()
    parts = development(config(args.config))
    print(json.dumps({k: summarize(rows) for k, rows in parts.items()}, indent=2))
