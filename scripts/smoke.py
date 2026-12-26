"""One disposable optimizer step on a hand-written fixture. No dataset files or saved runs."""
import argparse
import json
import tempfile
from pathlib import Path

from _bootstrap import ROOT
import torch

from mix_reply.data import collate, collect_texts
from mix_reply.data.embeddings import encoder_info, split_embeddings
from mix_reply.inference.export import export_bundle
from mix_reply.inference.predictor import load_bundle, probabilities
from mix_reply.models import HashEncoder
from mix_reply.training.checkpoint import load_checkpoint
from mix_reply.training.trainer import fit
from mix_reply.utils.runtime import config, device, make_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e5", action="store_true", help="Verify real local weights and export bundle.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    dev = device(args.device)
    cfg = config()
    cfg["train"].update(epochs=1, batch_size=4)
    with tempfile.TemporaryDirectory(prefix="mix-reply-check-") as d:
        cfg["dataset"]["cache_dir"] = d
        example = json.loads((ROOT / "examples" / "preview.json").read_text("utf-8"))
        history = example["context"]
        train = [
            dict(example, sample_id="fixture-1", label={
                "target_message_ids": ["m2"], "candidate_groups": [], "no_target_reason": None}),
            {"sample_id": "fixture-2", "context": history[:1], "draft": {"text": "晚上见。"},
             "label": {"target_message_ids": [], "candidate_groups": [], "no_target_reason": "NO_DIRECT_REPLY"}},
        ]
        valid = [{"sample_id": "fixture-3", "draft": {"text": "三个人。"}, "context": history[1:],
                  "label": {"target_message_ids": ["m3"], "candidate_groups": [], "no_target_reason": None}}]
        rows = train + valid
        if args.e5:
            info = encoder_info(cfg)
            embeddings = split_embeddings(cfg, {"fixture": rows}, dev, info)
            cached = split_embeddings(cfg, {"fixture": rows}, dev, info)
            assert all(torch.equal(v, cached[k]) for k, v in embeddings.items())
        else:
            info = {"fixture": True}
            texts = collect_texts(rows)
            embeddings = dict(zip(texts, HashEncoder().encode(texts), strict=True))
        run = make_run("smoke", d)
        fit(cfg, train, valid, embeddings, run, dev, {"encoder": info, "fixture": True})
        model, meta = load_checkpoint(run, dev)
        p = probabilities(model, [example], embeddings, dev)[0]
        assert p.shape == (3, 3) and torch.isfinite(p).all()
        if args.e5:
            export_bundle(run, Path(d) / "exported")
            restored, _ = load_bundle(Path(d) / "exported", dev)
            torch.testing.assert_close(p, probabilities(restored, [example], embeddings, dev)[0])
        print({"device": str(dev), "encoder": "E5" if args.e5 else "fixture-only",
               "parameters": meta["trainable_parameters"], "shape": list(p.shape),
               "status": "PASS (plumbing only, no corpus scores)"})

if __name__ == "__main__":
    main()
