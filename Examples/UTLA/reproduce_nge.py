"""Recompute one archived transfer trace-count result."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def verified(path, expected):
    assert path.is_file() and digest(path) == expected, path
    return path


def run_xmega(case, data_root, device):
    import numpy as np
    import torch

    code = ROOT / case['code_dir']
    plan = json.loads((code / 'plan.json').read_text())
    task = plan['tasks'][case['task_index']]
    assert task['method'] == 'utla'
    assert task['source_modality'] == case['source_modality']
    assert task['target_modality'] == case['target_modality']
    assert task['source_device'] == case['source_device']
    assert task['target_device'] == case['target_device']
    assert task['source_state_sha256'] == case['source_model_sha256']
    attack = data_root / f"XMEGA-{case['target_modality']}" / 'Data' / f"device{case['target_device']:02d}"
    meta = plan['inputs'][case['target_modality']][str(case['target_device'])]
    for name in ('X_attack.npy', 'Y_ID_attack.npy', 'plaintexts_attack.npy'):
        entry = meta[name]
        path = attack / name
        assert path.stat().st_size == entry['bytes']
        verified(path, entry['sha256'])

    x = np.load(attack / 'X_attack.npy', allow_pickle=False)
    y = np.load(attack / 'Y_ID_attack.npy', allow_pickle=False).astype(np.int64)
    plain = np.load(attack / 'plaintexts_attack.npy', allow_pickle=False)
    count = 10000 if case['target_modality'] == 'EM' else 5000
    width = 1500 if case['target_modality'] == 'EM' else 500
    assert x.shape == (count, width) and y.shape == plain.shape == (count,)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    if width == 1500:
        start = task.get('target_window_start', 450)
        assert isinstance(start, int) and 0 <= start <= 1000
        x = x[:, start:start + 500].copy()
    else:
        assert task.get('target_window_start', 0) == 0
    sbox = np.asarray(json.loads((code / 'sbox.json').read_text()))
    hypotheses = sbox[plain[:, None] ^ np.arange(256)[None, :]]
    true_key = case['target_device']
    assert np.array_equal(hypotheses[:, true_key], y)

    sys.path.insert(0, str(code))
    from evaluate import nge_report
    from model import UTLA_Net

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = UTLA_Net().to(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(ROOT / case['observed_state'], map_location='cpu', weights_only=True), strict=True)
    pieces = []
    with torch.inference_mode():
        for left in range(0, count, 100):
            batch = torch.from_numpy(x[left:left + 100, None].copy()).to(device)
            pieces.append(model(batch)[0].cpu().numpy())
    logits = np.concatenate(pieces)
    z = logits.astype(np.float64)
    z -= z.max(1, keepdims=True)
    probability = np.exp(z)
    probability /= probability.sum(1, keepdims=True)
    scores = probability[np.arange(count)[:, None], hypotheses]
    totals = scores.sum(0)
    selected = int(totals.argmax())
    analytic = nge_report(probability, hypotheses, true_key)
    return {
        'metric': 'analytic integer GE=1 crossing from positive summed probabilities',
        'n_ge': analytic['nge_paper_integer_ge1'],
        'selected_key': selected,
        'true_key_rank': analytic['rank_full'],
        'attack_rows': count,
        'recorded_n_ge': case['observed_nge'],
        'matches_recorded_n_ge': analytic['nge_paper_integer_ge1'] == case['observed_nge'],
        'matches_recorded_key': selected == case['observed_selected_key'],
    }


def run_sakura(case, data_root, device):
    import io
    import numpy as np
    import torch
    import zipfile

    code = ROOT / 'sakura'
    plan = json.loads((code / 'plan.json').read_text())
    task = plan['tasks'][case['task_index']]
    assert task == {'source': case['source_device'], 'target': case['target_device']}
    target = case['target_device']
    trace_entry = plan['inputs'][f'{target}/X_attack.npy']
    ciphertext_entry = plan['inputs'][f'{target}/ciphertexts_attack.npy']
    def load_array(entry, name):
        path = data_root / entry['path']
        if path.is_file():
            return np.load(verified(path, entry['sha256']), mmap_mode='r', allow_pickle=False)
        archives = (
            data_root / f'device{target}_dataset.zip',
            data_root / 'Sakura-AES' / f'device{target}_dataset.zip',
        )
        archive = next((item for item in archives if item.is_file()), None)
        if archive is None:
            raise FileNotFoundError(path)
        with zipfile.ZipFile(archive) as source:
            raw = source.read(f'device{target}/{name}')
        assert hashlib.sha256(raw).hexdigest() == entry['sha256'], (archive, name)
        return np.load(io.BytesIO(raw), allow_pickle=False)

    trace_data = load_array(trace_entry, 'X_attack.npy')
    ciphertext_data = load_array(ciphertext_entry, 'ciphertexts_attack.npy')
    rows = slice(*plan['assessment']['transfer_rows'])

    sys.path.insert(0, str(code / 'scripts'))
    from common import MatchedNet, normalize
    from evaluate import inverse_sbox
    from metric import score_probabilities

    traces = normalize(trace_data[rows])
    ciphertexts = ciphertext_data[rows]
    key = {1: 0x21, 2: 0xCD, 3: 0x8F}[target]
    torch.set_num_threads(2)
    model = MatchedNet().to(device).eval().requires_grad_(False)
    state = torch.load(ROOT / case['observed_state'], map_location='cpu', weights_only=True)
    model.load_state_dict(state['model_state_dict'], strict=True)
    parts = []
    with torch.inference_mode():
        for left in range(0, len(traces), 200):
            batch = torch.from_numpy(traces[left:left + 200, None]).to(device)
            parts.append(torch.softmax(model(batch)[0], 1).cpu().numpy())
    report = score_probabilities(
        np.concatenate(parts), ciphertexts, inverse_sbox(), key,
        case['source_device'], target, 'utla', None,
    )
    return {
        'metric': 'Sakura empirical stable mean rank zero across 100 fixed shuffles',
        'n_ge': report['stable_mean_ge_zero'],
        'final_mean_rank': report['ge_final'],
        'stable_recovery_trials': report['trials_recovered_stably'],
        'assessment_rows': len(traces),
        'recorded_n_ge': case['observed_value'],
        'matches_recorded_n_ge': report['stable_mean_ge_zero'] == case['observed_value'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List case IDs with a numeric trace-count result')
    parser.add_argument('--case', help='One ID from cases.json')
    parser.add_argument('--data-root', type=Path, help='Root of extracted public datasets')
    parser.add_argument('--output', type=Path, help='Optional JSON result path')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    cases = {case['id']: case for case in json.loads((ROOT / 'cases.json').read_text())['cases']}
    if args.list:
        print('\n'.join(cases))
        return
    if not args.case or not args.data_root:
        parser.error('--case and --data-root are required')
    if args.case not in cases:
        parser.error(f'Unknown case: {args.case}')

    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but is unavailable')
    device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    case = cases[args.case]
    for field, hash_field in (
        ('source_model', 'source_model_sha256'),
        ('observed_state', 'observed_state_sha256'),
        ('observed_result', 'observed_result_sha256'),
        ('training_review', 'training_review_sha256'),
    ):
        verified(ROOT / case[field], case[hash_field])
    values = (run_sakura if case['family'] == 'sakura' else run_xmega)(case, args.data_root.resolve(), device)
    result = {'case': case['id'], 'device': str(device), **values}
    print(json.dumps(result, indent=2))
    if args.output:
        path = args.output.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        assert not path.exists(), path
        path.write_text(json.dumps(result, indent=2) + '\n')
    if not values['matches_recorded_n_ge']:
        raise SystemExit('Recomputed trace count differs from the archived result')


if __name__ == '__main__':
    main()
