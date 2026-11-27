"""Score one completed Sakura transfer on the declared attack rows."""

import argparse
import ast
import json

import numpy as np
import torch

from common import ROOT, RUN_ROOT, MatchedNet, normalize, resolve_plan_path, sha, save_json
from metric import score_probabilities


def inverse_sbox():
    notebook = json.loads((ROOT / 'sources/SAKURA_CDPA_Demo.ipynb').read_text())
    source = ''.join(notebook['cells'][4]['source'])
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'InvSbox'
            for target in node.targets
        ):
            return np.asarray(ast.literal_eval(node.value))
    raise ValueError('InvSbox missing from pinned source notebook')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True, type=int)
    args = parser.parse_args()
    plan = json.loads((ROOT / 'plan.json').read_text())
    task = plan['tasks'][args.task]
    source, target = task['source'], task['target']
    output = RUN_ROOT / 'runs' / f'{source}_to_{target}'
    training = json.loads((output / 'training.json').read_text())
    assert training['completed'] and training['updates'] == 34000

    trace_entry = plan['inputs'][f'{target}/X_attack.npy']
    trace_path = resolve_plan_path(trace_entry['path'])
    assert sha(trace_path) == trace_entry['sha256']
    ciphertext_entry = plan['inputs'][f'{target}/ciphertexts_attack.npy']
    ciphertext_path = resolve_plan_path(ciphertext_entry['path'])
    assert sha(ciphertext_path) == ciphertext_entry['sha256']
    attack_rows = slice(*plan['assessment']['transfer_rows'])
    traces = normalize(np.load(trace_path, mmap_mode='r')[attack_rows])
    ciphertexts = np.load(ciphertext_path, mmap_mode='r')[attack_rows]
    key = {1: 0x21, 2: 0xCD, 3: 0x8F}[target]
    inv_sbox = inverse_sbox()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)

    reports = {}
    paths = {
        'no_adapt': resolve_plan_path(plan['models'][str(source)]['path']),
        'utla': output / 'target_epoch20.pth',
    }
    for name, path in paths.items():
        saved = torch.load(path, map_location='cpu')
        model = MatchedNet().to(device).eval()
        model.load_state_dict(saved['model_state_dict'], strict=True)
        parts = []
        with torch.no_grad():
            for left in range(0, len(traces), 200):
                batch = torch.from_numpy(traces[left:left + 200, None]).to(device)
                parts.append(torch.softmax(model(batch)[0], 1).cpu().numpy())
        probabilities = np.concatenate(parts)
        reports[name] = score_probabilities(
            probabilities, ciphertexts, inv_sbox, key, source, target, name, output
        )

    save_json(output / 'evaluation.json', {
        'completed': True,
        'task': task,
        'training_sha256': sha(output / 'training.json'),
        'final_model_sha256': sha(paths['utla']),
        'assessment_rows': plan['assessment']['transfer_rows'],
        'metric': '100-trial empirical zero-based rank, descending summed log probability',
        'results': reports,
    })
    print('UTLA_EVALUATION_COMPLETED', source, target, flush=True)


if __name__ == '__main__':
    main()
