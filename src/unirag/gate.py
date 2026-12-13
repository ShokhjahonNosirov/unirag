"""Refuse to answer when the best passage is not relevant enough."""
from . import config

REFUSAL = "I couldn't find this in the documents."


def passes(hits: list[dict], threshold: float | None = None) -> bool:
    if threshold is None:
        threshold = config.load_threshold()
    return bool(hits) and hits[0]["score"] >= threshold


def tune_threshold(answerable: list[float], unanswerable: list[float]) -> tuple[float, float]:
    """Return the threshold with the best balanced accuracy, and that accuracy."""
    if not answerable or not unanswerable:
        raise ValueError("need scores for both answerable and unanswerable questions")
    values = sorted(set(answerable + unanswerable))
    candidates = [values[0] - 1.0] + [(a + b) / 2 for a, b in zip(values, values[1:])]

    def balanced_accuracy(t: float) -> float:
        kept = sum(s >= t for s in answerable) / len(answerable)
        refused = sum(s < t for s in unanswerable) / len(unanswerable)
        return (kept + refused) / 2

    best = max(candidates, key=lambda t: (balanced_accuracy(t), -t))
    return best, balanced_accuracy(best)
