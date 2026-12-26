"""Cache local E5 embeddings for training and validation only."""
import argparse
from _bootstrap import ROOT
from mix_reply.data.splits import development
from mix_reply.data.embeddings import encoder_info, split_embeddings
from mix_reply.utils.runtime import config, device


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--device")
    args = parser.parse_args()
    cfg = config(args.config)
    dev = device(args.device or cfg["train"]["device"])
    embeddings = split_embeddings(cfg, development(cfg), dev, encoder_info(cfg))
    print(f"{len(embeddings)} distinct texts, device={dev}")
