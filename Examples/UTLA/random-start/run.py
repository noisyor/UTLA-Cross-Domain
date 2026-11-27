"""Portable path handling and staging for a fixed EM1-to-Power1 experiment."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from common import normalize, sha, save_json, manifest


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Run under SLURM on a CUDA host'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--source-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--seed', type=int, default=42)
    opts = parser.parse_args()
    code = Path(__file__).resolve().parent
    plan = json.loads((code / 'case.json').read_text())
    assert opts.variant in plan['variants'] and opts.seed in plan['execution']['seeds']
    root = opts.data_root.resolve()
    source = opts.source_model.resolve()
    out = opts.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(code, out / 'executed_code', ignore=shutil.ignore_patterns('__pycache__', '*.lock', 'submission.json'))
    package = out / 'package'
    package.mkdir()
    assert source.stat().st_size == plan['source_model']['bytes']
    assert sha(source) == plan['source_model']['sha256']
    shutil.copy2(source, package / 'source_state.pth')
    for role in ('source_traces', 'target_traces'):
        entry = plan[role]
        path = root / entry['path']
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
        raw = np.load(path, mmap_mode='r', allow_pickle=False)
        lo, hi = entry['rows']
        assert raw.ndim == 2 and raw.shape[1] == entry['raw_width'] and 0 <= lo < hi <= len(raw)
        assert entry['normalize_full_row_before_crop']
        values = normalize(raw[lo:hi])
        left, right = entry['crop']
        np.save(package / (role + '.npy'), values[:, left:right].copy(), allow_pickle=False)
        del raw, values
    for name in ('train.py', 'model.py', 'common.py', 'core.py', 'step_evidence.py', 'isolation.py'):
        shutil.copy2(code / name, package / name)
    assert sha(package / 'model.py') == plan['model_sha256']
    shutil.copy2(code / 'training_plan.json', package / 'training_plan.json')
    # Raw arrays, source model outside the package and target metadata are denied.
    forbidden = [source]
    for role in ('source_traces', 'target_traces'):
        forbidden.extend(sorted((root / plan[role]['path']).parent.glob('*.npy')))
    forbidden = sorted(set(path.resolve() for path in forbidden))
    required = [root / entry['path'] for entry in plan['inputs'].values()]
    assert all(path.is_file() for path in forbidden + required)
    assert all(path.resolve() in forbidden for path in required)
    assert len(forbidden) >= 5
    hashes = {path.name: sha(path) for path in package.iterdir()}
    assert all(path.stat().st_size <= 50_000_000 for path in package.iterdir())
    save_json(out / 'staging_receipt.json', {
        'variant': opts.variant, 'seed': opts.seed, 'package_hashes': hashes,
        'source_model': str(source), 'reference_model': None,
        'verified_inputs': {role: plan[role] for role in ('source_model', 'source_traces', 'target_traces')},
        'labels_or_final_arrays_copied': False, 'forbidden_paths': [str(path) for path in forbidden],
        'target_supervision_in_initialization': False,
    })
    subprocess.run([
        sys.executable, str(package / 'train.py'), '--package', str(package),
        '--output', str(out / 'training'), '--variant', opts.variant,
        '--seed', str(opts.seed), '--forbidden', *[str(path) for path in forbidden],
    ], check=True, close_fds=True)
    assert hashes == {path.name: sha(path) for path in package.iterdir()}
    subprocess.run([
        sys.executable, str(code / 'evaluate.py'), '--data-root', str(root),
        '--source-model', str(source), '--output', str(out),
        '--variant', opts.variant, '--seed', str(opts.seed),
    ], check=True, close_fds=True)
    manifest(out)
    print('EM1_POWER1_COMPLETE', opts.variant, opts.seed, flush=True)


if __name__ == '__main__':
    main()
