"""Train on train.jsonl, select by validation macro-F1. Never opens test.jsonl."""
import argparse
from _bootstrap import ROOT
from mix_reply.data.embeddings import encoder_info, split_embeddings
from mix_reply.data.splits import development, identities
from mix_reply.training.trainer import fit
from mix_reply.utils.runtime import config, device, make_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Optional experiment override YAML")
    parser.add_argument("--name", help="New directory name beneath runs/")
    parser.add_argument("--device", help="auto, cuda or cpu")
    args = parser.parse_args()
    cfg = config(args.config)
    if args.device:
        cfg["train"]["device"] = args.device
    dev = device(cfg["train"]["device"])
    parts = development(cfg)
    info = encoder_info(cfg)
    vectors = split_embeddings(cfg, parts, dev, info)
    run = make_run(args.name)
    print(f"Run: {run}  Device: {dev}")
    result = fit(cfg, parts["train"], parts["validation"], vectors, run, dev,
                 {"encoder": info, "dataset": identities(cfg)})
    print(result)


if __name__ == "__main__":
    main()
