"""Score clean random-initialization states on separate Power1 attack traces."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import normalize, sha
from model import UTLA_Net
from scoring import score_logits


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    plan = json.loads((ROOT / 'case.json').read_text())
    assert args.seed in plan['execution']['seeds']
    assert json.loads((run_root / 'evaluation/result.json').read_text())['seed'] == args.seed
    receipt = json.loads((ROOT / 'attack_input_receipt.json').read_text())
    attack_dir = args.data_root.resolve() / 'XMEGA-Power/Data/device01'
    for name, entry in receipt.items():
        path = attack_dir / name
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
    traces = normalize(np.load(attack_dir / 'X_attack.npy', allow_pickle=False))
    labels = np.load(attack_dir / 'Y_ID_attack.npy', allow_pickle=False)
    plaintext = np.load(attack_dir / 'plaintexts_attack.npy', allow_pickle=False)
    sbox = np.asarray(json.loads((ROOT / 'sbox.json').read_text()))
    assert traces.shape == (5000, 500)
    assert np.array_equal(sbox[plaintext ^ 1], labels)
    source_path = ROOT / 'models/source_native.pth'
    assert sha(source_path) == plan['source_sha256']
    source = torch.load(source_path, map_location='cpu', weights_only=True)['model_state_dict']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    reports = []
    arrays = {}
    for variant in ('clean_no_adapt', 'clean_adapt'):
        state_path = run_root / 'training' / (variant + '.pth')
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        assert all(torch.equal(state[k], source[k]) for k in source if not k.startswith('features_'))
        model = UTLA_Net().to(device).eval().requires_grad_(False)
        model.load_state_dict(state, strict=True)
        parts = []
        with torch.inference_mode():
            for start in range(0, 5000, 50):
                batch = torch.from_numpy(traces[start:start + 50, None]).to(device)
                parts.append(model(batch)[0].cpu().numpy())
        logits = np.concatenate(parts)
        metrics, details = score_logits(logits, plaintext, labels, sbox, 1, 1e-9)
        hypotheses = sbox[plaintext[:, None] ^ np.arange(256)[None, :]]
        totals = details['probabilities'][np.arange(5000)[:, None], hypotheses].sum(0)
        reports.append({
            'seed': args.seed,
            'variant': variant,
            'state_sha256': sha(state_path),
            'source_sha256': sha(source_path),
            'attack_input_hashes': {name: entry['sha256'] for name, entry in receipt.items()},
            'positive_ge': metrics['ge'],
            'positive_rank': metrics['empirical_full_sum_rank'],
            'positive_top_key': int(totals.argmax()),
            'positive_ge_below_two': bool(details['curve'][-1] < 2.0),
            'correct_classifications': metrics['correct'],
            'classifier_exactly_source': True,
        })
        arrays[variant + '_logits'] = logits
    out = run_root / 'attack_evaluation'
    out.mkdir(exist_ok=False)
    np.savez_compressed(out / 'logits.npz', **arrays)
    (out / 'result.json').write_text(json.dumps({'reports': reports}, indent=2) + '\n')
    print(json.dumps({'seed': args.seed, 'reports': reports}, indent=2))


if __name__ == '__main__':
    main()
