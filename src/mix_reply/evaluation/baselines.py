"""Comparison systems that always select one message from a nonempty window."""


def baseline_predictions(rows, method, embeddings=None):
    """Use only visible text and order. Cosine ties go to the most recent match."""
    if method not in {"last", "cosine"}:
        raise ValueError("method must be 'last' or 'cosine'")
    if method == "cosine":
        if embeddings is None:
            raise ValueError("cosine requires text embeddings")
        import torch

    predictions = []
    for row in rows:
        context = row["context"]
        result = [0] * len(context)
        if context:
            index = len(context) - 1
            if method == "cosine":
                query = embeddings[row["draft"]["text"]].float()
                history = torch.stack([embeddings[m["text"]] for m in context]).float()
                scores = torch.cosine_similarity(history, query.unsqueeze(0), dim=1)
                if not torch.isfinite(scores).all():
                    raise ValueError("Non-finite cosine similarity")
                index -= int(scores.flip(0).argmax().item())
            result[index] = 2
        predictions.append(result)
    return predictions
