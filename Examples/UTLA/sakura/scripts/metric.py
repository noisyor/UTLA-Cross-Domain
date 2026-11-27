"""Sakura's pinned empirical key-rank calculation, without plotting."""

import json
import random

import numpy as np


def score_probabilities(probabilities, ciphertexts, inv_sbox, key, source, target, name, output):
    assert probabilities.shape == (9400, 256)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(1), 1, atol=1e-5)
    candidates = np.arange(256)
    classes = (
        inv_sbox[ciphertexts[:, 1, None].astype(int) ^ candidates[None, :]]
        ^ ciphertexts[:, 5, None].astype(int)
    )
    scores = np.log(probabilities[np.arange(len(probabilities))[:, None], classes].astype(np.float64) + 1e-40)
    trial_ranks = np.zeros((100, 1000))
    trial_success = np.zeros_like(trial_ranks)
    counts = np.arange(1, 5000, 5)
    first_permutation = None
    random.seed(19019)
    for trial in range(100):
        ordering = list(range(len(ciphertexts)))
        random.shuffle(ordering)
        ordering = ordering[:5000]
        if first_permutation is None:
            first_permutation = ordering
        cumulative = np.cumsum(scores[ordering], axis=0)[::5]
        ranks = np.argsort(cumulative, axis=1)[:, ::-1]
        trial_ranks[trial] = np.argmax(ranks == key, axis=1)
        trial_success[trial] = trial_ranks[trial] == 0

    mean_rank = trial_ranks.mean(0)
    mean_success = trial_success.mean(0)

    def crossing(curve, threshold, stable):
        accepted = curve <= threshold
        if stable:
            accepted = np.logical_and.accumulate(accepted[::-1])[::-1]
        matches = np.flatnonzero(accepted)
        return int(counts[matches[0]]) if len(matches) else None

    report = {
        'source': source,
        'target': target,
        'stage': name,
        'key': key,
        'assessment_rows': len(probabilities),
        'repetitions': 100,
        'shuffle_seed': 19019,
        'sample_counts': '1,6,...,4996',
        'score': 'descending sum of log(softmax_probability + 1e-40)',
        'ge_final': float(mean_rank[-1]),
        'sr_final': float(mean_success[-1]),
        'first_mean_ge_zero': crossing(mean_rank, 0, False),
        'stable_mean_ge_zero': crossing(mean_rank, 0, True),
        'trials_recovered_stably': sum(crossing(row, 0, True) is not None for row in trial_ranks),
    }
    stem = f'{name}_device{target}'
    if output is not None:
        np.save(output / f'{stem}_probabilities.npy', probabilities)
        np.savez_compressed(
            output / f'{stem}_ge.npz',
            counts=counts,
            trial_ge=trial_ranks,
            mean_ge=mean_rank,
            mean_sr=mean_success,
            first_permutation=np.asarray(first_permutation),
        )
        (output / f'{stem}_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
