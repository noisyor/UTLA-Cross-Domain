"""Run one catalogued transfer with its pinned inputs and source model."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def invoke(script, *arguments, environment=None):
    subprocess.run(
        [sys.executable, str(script), *map(str, arguments)],
        check=True,
        cwd=script.parent,
        env=environment,
    )


def run_xmega(case, data_root, run_root):
    code = ROOT / case['code_dir']
    index = case['task_index']
    source = case['source_device']
    target = case['target_device']
    source_dir = data_root / f"XMEGA-{case['source_modality']}" / 'Data' / f'device{source:02d}'
    target_dir = data_root / f"XMEGA-{case['target_modality']}" / 'Data' / f'device{target:02d}'
    package = run_root / 'package'
    training = run_root / 'training'
    evaluation = run_root / 'evaluation'
    invoke(code / 'package.py', '--root', data_root, '--package', package, '--task', index)
    forbidden = [
        target_dir / 'Y_ID_train.npy',
        target_dir / 'plaintexts_train.npy',
        target_dir / 'X_attack.npy',
        target_dir / 'Y_ID_attack.npy',
        target_dir / 'plaintexts_attack.npy',
        source_dir / 'Y_ID_train.npy',
    ]
    invoke(
        code / 'train.py', '--package', package, '--output', training,
        '--task', index, '--forbidden', *forbidden,
    )
    invoke(
        code / 'evaluate.py', '--attack', target_dir, '--training', training,
        '--output', evaluation, '--task', index,
    )
    result = json.loads((evaluation / 'result.json').read_text())
    final = next(item for item in result['reports'] if item['state'] == 'adapt_10000')
    primary = final['summed_probability_nge']
    selected = final['prefixes'][str(result['attack_rows'])]['positive_top_key']
    return {
        'positive_nge': primary['nge_paper_integer_ge1'],
        'positive_rank': primary['rank_full'],
        'selected_key': selected,
        'one_key_recovered': selected == target,
        'recorded_positive_nge': case['observed_nge'],
        'recorded_positive_rank': case['observed_rank'],
        'matches_recorded_nge': primary['nge_paper_integer_ge1'] == case['observed_nge'],
        'matches_recorded_rank': primary['rank_full'] == case['observed_rank'],
    }


def run_sakura(case, data_root, run_root):
    import hashlib
    import numpy as np

    code = ROOT / 'sakura'
    plan = json.loads((code / 'plan.json').read_text())
    target = case['target_device']
    entry = plan['inputs'][f'{target}/X_attack.npy']
    attack_path = data_root / entry['path']
    assert hashlib.sha256(attack_path.read_bytes()).hexdigest() == entry['sha256']
    sys.path.insert(0, str(code / 'scripts'))
    from common import normalize

    traces = np.load(attack_path, mmap_mode='r', allow_pickle=False)
    trace_only = run_root / 'trace_only' / f'target{target}_200.npy'
    trace_only.parent.mkdir(parents=True)
    np.save(trace_only, normalize(traces[:200]), allow_pickle=False)
    expected = plan['inputs'][f'target{target}_200']['sha256']
    assert hashlib.sha256(trace_only.read_bytes()).hexdigest() == expected
    environment = os.environ.copy()
    environment['UTLA_DATA_ROOT'] = str(data_root)
    environment['UTLA_RUN_ROOT'] = str(run_root)
    invoke(code / 'scripts/train.py', '--task', case['task_index'], environment=environment)
    invoke(code / 'scripts/evaluate.py', '--task', case['task_index'], environment=environment)
    result_path = run_root / 'runs' / f"{case['source_device']}_to_{target}" / f'utla_device{target}_metrics.json'
    result = json.loads(result_path.read_text())
    return {
        'stable_mean_rank_zero': result['stable_mean_ge_zero'],
        'recorded_stable_mean_rank_zero': case['observed_value'],
        'stable_recovery_trials': result['trials_recovered_stably'],
        'one_key_recovered': result['ge_final'] == 0 and result['trials_recovered_stably'] == 100,
        'matches_recorded_value': result['stable_mean_ge_zero'] == case['observed_value'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List included case IDs')
    parser.add_argument('--case', help='ID from cases.json')
    parser.add_argument('--data-root', type=Path, help='Root containing dataset directories')
    parser.add_argument('--work-root', type=Path, help='Scratch directory for large run files')
    args = parser.parse_args()
    cases = {case['id']: case for case in json.loads((ROOT / 'cases.json').read_text())['cases']}
    if args.list:
        for case_id in cases:
            print(case_id)
        return
    if not args.case or not args.data_root or not args.work_root:
        parser.error('--case, --data-root, and --work-root are required for a run')
    if args.case not in cases:
        parser.error(f'Unknown case {args.case}')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run a transfer inside a Slurm GPU job')

    case = cases[args.case]
    data_root = args.data_root.resolve()
    run_root = args.work_root.resolve() / f"{args.case}_{os.environ['SLURM_JOB_ID']}"
    run_root.mkdir(parents=True, exist_ok=False)
    if case['family'] == 'sakura':
        comparison = run_sakura(case, data_root, run_root)
    else:
        comparison = run_xmega(case, data_root, run_root)
    (run_root / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    print(json.dumps({'case': args.case, 'run_root': str(run_root), **comparison}, indent=2))


if __name__ == '__main__':
    main()
