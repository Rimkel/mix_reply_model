"""Explicit dependency acquisition. Other commands use local_files_only."""
from _bootstrap import ROOT
from huggingface_hub import snapshot_download
from mix_reply.data.embeddings import E5_FILES, E5_REPO, E5_REVISION, verify_encoder
from mix_reply.utils.runtime import config, resolve


if __name__ == "__main__":
    folder = resolve(config()["encoder"]["path"])
    snapshot_download(repo_id=E5_REPO, revision=E5_REVISION, local_dir=folder,
                      allow_patterns=list(E5_FILES))
    verify_encoder(folder)
    print(f"Verified {E5_REPO} @ {E5_REVISION} in {folder}")
