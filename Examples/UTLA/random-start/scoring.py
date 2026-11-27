"""Fixed positive-probability GE and empirical rank for this declared case."""
import numpy as np
from scipy.special import ndtr


def score_logits(logits, plaintext, labels, sbox, key=1, tolerance=1e-9):
    logits = np.asarray(logits)
    labels = np.asarray(labels)
    plaintext = np.asarray(plaintext)
    assert logits.shape == (5000, 256) and labels.shape == plaintext.shape == (5000,)
    assert np.isfinite(logits).all() and np.isfinite(labels).all()
    assert np.array_equal(labels, np.floor(labels)) and labels.min() >= 0 and labels.max() < 256
    assert np.issubdtype(plaintext.dtype, np.integer) and plaintext.min() >= 0 and plaintext.max() < 256
    hypothesis = np.asarray(sbox)[plaintext[:, None] ^ np.arange(256)[None, :]]
    assert np.array_equal(hypothesis[:, key], labels)
    z = logits.astype(np.float64)
    probabilities = np.exp(z - z.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    scores = probabilities[np.arange(len(labels))[:, None], hypothesis]
    delta = np.delete(scores - scores[:, key:key + 1], key, axis=1)
    mean, variance = delta.mean(0), delta.var(0)
    ratio = np.divide(mean, np.sqrt(variance), out=np.zeros(255), where=variance > 0)
    ratio[(variance == 0) & (mean > 0)] = np.inf
    ratio[(variance == 0) & (mean < 0)] = -np.inf
    curve = 1 + ndtr(np.sqrt(np.arange(1, len(labels) + 1))[:, None] * ratio).sum(1)
    crossing = np.flatnonzero(curve <= 1 + tolerance)
    totals = scores.sum(0)
    rank = 1 + int((totals > totals[key]).sum()) + 0.5 * int(
        ((totals == totals[key]) & (np.arange(256) != key)).sum())
    metrics = {
        'correct': int((logits.argmax(1) == labels).sum()),
        'ge': float(curve[-1]),
        'ntge': int(crossing[0] + 1) if len(crossing) else 5001,
        'empirical_full_sum_rank': rank,
        'recovery_passed': bool(curve[-1] <= 1 + tolerance and rank == 1),
    }
    return metrics, dict(probabilities=probabilities, curve=curve, mean=mean, variance=variance)
