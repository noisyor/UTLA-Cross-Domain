"""Run current fixed-protocol UTLA code for one XMEGA transfer pair."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FAMILIES = {
    'xmega-em': ('xmega-em', 'EM', 'EM'),
    'xmega-power': ('xmega-power', 'Power', 'Power'),
    'xmega-em-to-power': ('xmega-cross', 'EM', 'Power'),
    'xmega-power-to-em': ('xmega-cross', 'Power', 'EM'),
}


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def invoke(script, *arguments):
    subprocess.run([sys.executable, str(script), *map(str, arguments)], check=True, cwd=script.parent)


def resolve(family, source, target):
    if family not in FAMILIES:
        raise ValueError(f'Unknown transfer family: {family}')
    if source not in range(1, 9) or target not in range(1, 9):
        raise ValueError('XMEGA device IDs must be in 1..8')
    code_dir, source_modality, target_modality = FAMILIES[family]
    if source_modality == target_modality and source == target:
        raise ValueError('A same-device run is a profiling control, not a transfer pair')
    plan = json.loads((ROOT / code_dir / 'plan.json').read_text())
    matches = [
        (index, task) for index, task in enumerate(plan['tasks'])
        if (task['source_modality'], task['source_device'],
            task['target_modality'], task['target_device'])
        == (source_modality, source, target_modality, target)
    ]
    assert len(matches) == 1, (family, source, target)
    task_index, task = matches[0]
    assert task['method'] == 'utla' and task['start'] == 'copy' and task['perturbation'] == 'clean'
    assert task['target_budget'] == 20000 and plan['training']['steps'] == 10000
    source_model = ROOT / code_dir / 'source_models' / 'selected' / source_modality / f'device{source:02d}.pth'
    assert digest(source_model) == task['source_state_sha256']
    return {
        'id': f'{family}-{source}-to-{target}',
        'family': family,
        'code_dir': code_dir,
        'task_index': task_index,
        'source_modality': source_modality,
        'source_device': source,
        'target_modality': target_modality,
        'target_device': target,
        'source_model_sha256': task['source_state_sha256'],
        'seed': task['seed'],
    }, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List parameterized XMEGA transfer families')
    parser.add_argument('--family', choices=FAMILIES)
    parser.add_argument('--source-device', type=int)
    parser.add_argument('--target-device', type=int)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--work-root', type=Path)
    parser.add_argument('--preflight', action='store_true', help='Verify pinned inputs without starting training')
    args = parser.parse_args()
    if args.list:
        for family in FAMILIES:
            print(f'{family}  source=1..8  target=1..8')
        return
    if not args.family or args.source_device is None or args.target_device is None or not args.data_root or (not args.preflight and not args.work_root):
        parser.error('--family, --source-device, --target-device, and --data-root are required; --work-root is required for training')
    if not args.preflight and not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run adaptation inside a Slurm GPU job')

    try:
        case, plan = resolve(args.family, args.source_device, args.target_device)
    except ValueError as error:
        parser.error(str(error))
    code = ROOT / case['code_dir']

    data_root = args.data_root.resolve()
    source_dir = data_root / f"XMEGA-{case['source_modality']}" / 'Data' / f"device{case['source_device']:02d}"
    target_dir = data_root / f"XMEGA-{case['target_modality']}" / 'Data' / f"device{case['target_device']:02d}"
    if args.preflight:
        inputs = (
            (source_dir / 'X_train.npy', case['source_modality'], case['source_device'], 'X_train.npy'),
            (target_dir / 'X_train.npy', case['target_modality'], case['target_device'], 'X_train.npy'),
            *((target_dir / name, case['target_modality'], case['target_device'], name)
              for name in ('X_attack.npy', 'Y_ID_attack.npy', 'plaintexts_attack.npy')),
        )
        for path, modality, device, name in inputs:
            entry = plan['inputs'][modality][str(device)][name]
            assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'], path
        print(json.dumps({'case': case['id'], 'source_model_sha256': case['source_model_sha256'],
                          'verified_input_files': len(inputs), 'status': 'ready_to_run'}, indent=2))
        return

    run_root = args.work_root.resolve() / f"{case['id']}_{os.environ['SLURM_JOB_ID']}"
    run_root.mkdir(parents=True, exist_ok=False)
    package = run_root / 'package'
    training = run_root / 'training'
    evaluation = run_root / 'evaluation'
    invoke(code / 'package.py', '--root', data_root, '--package', package, '--task', case['task_index'])
    forbidden = [
        target_dir / 'Y_ID_train.npy', target_dir / 'plaintexts_train.npy',
        target_dir / 'X_attack.npy', target_dir / 'Y_ID_attack.npy',
        target_dir / 'plaintexts_attack.npy', source_dir / 'Y_ID_train.npy',
    ]
    invoke(
        code / 'train.py', '--package', package, '--output', training,
        '--task', case['task_index'], '--forbidden', *forbidden,
    )
    invoke(
        code / 'evaluate.py', '--attack', target_dir, '--training', training,
        '--output', evaluation, '--task', case['task_index'],
    )
    result = json.loads((evaluation / 'result.json').read_text())
    final = next(item for item in result['reports'] if item['state'] == 'adapt_10000')
    score = final['summed_probability_nge']
    key = final['prefixes'][str(result['attack_rows'])]['positive_top_key']
    summary = {
        'case': case['id'],
        'method': 'UTLA',
        'selected_state': 'adapt_10000',
        'score': 'largest positive sum of candidate class probabilities',
        'n_ge': score['nge_paper_integer_ge1'],
        'true_key_rank': score['rank_full'],
        'selected_key': key,
        'attack_rows': result['attack_rows'],
        'source_model_sha256': case['source_model_sha256'],
        'final_state_sha256': final['state_sha256'],
        'training_review_sha256': result['training_review_sha256'],
    }
    (run_root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'run_root': str(run_root), **summary}, indent=2))


if __name__ == '__main__':
    main()
