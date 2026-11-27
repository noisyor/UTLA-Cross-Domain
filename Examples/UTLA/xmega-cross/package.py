"""Create an isolated per-job traces-only package using hard links."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--task', type=int, required=True)
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    plan = json.loads((code / 'plan.json').read_text())
    task = plan['tasks'][args.task]
    package = args.package
    package.mkdir(parents=True, exist_ok=False)
    for role in ('source', 'target'):
        modality = task[f'{role}_modality']
        device = task[f'{role}_device']
        raw = args.root / f'XMEGA-{modality}' / 'Data' / f'device{device:02d}' / 'X_train.npy'
        expected = plan['inputs'][modality][str(device)]['X_train.npy']
        assert raw.stat().st_size == expected['bytes'] and digest(raw) == expected['sha256']
        try:
            os.link(raw, package / f'{role}_raw.npy')
        except OSError:
            shutil.copy2(raw, package / f'{role}_raw.npy')
    state = code / 'source_models' / 'selected' / task['source_modality'] / f"device{task['source_device']:02d}.pth"
    assert digest(state) == task['source_state_sha256']
    shutil.copy2(state, package / 'source_state.pth')
    print(task['source_modality'], task['source_device'],
          task['target_modality'], task['target_device'])


if __name__ == '__main__':
    main()
