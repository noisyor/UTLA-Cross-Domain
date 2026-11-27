"""Assess one saved variant after the isolated adaptation process has exited."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from common import normalize, sha, save_json
from core import feature_outputs
from model import UTLA_Net
from scoring import score_logits


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Run under SLURM on a CUDA host'
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--source-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--seed', type=int, required=True)
    opts = parser.parse_args()
    code = Path(__file__).resolve().parent
    plan = json.loads((code / 'case.json').read_text())
    assert opts.variant in plan['variants'] and opts.seed in plan['execution']['seeds']
    out = opts.output / 'evaluation'
    out.mkdir(exist_ok=False)
    paths = {}
    for role, entry in plan['inputs'].items():
        path = opts.data_root / entry['path']
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
        paths[role] = path
    assert sha(opts.source_model) == plan['source_sha256']
    source = torch.load(opts.source_model, map_location='cpu', weights_only=True)['model_state_dict']
    saved_path = opts.output / 'training' / (opts.variant + '.pth')
    saved_hash = sha(saved_path)
    saved = torch.load(saved_path, map_location='cpu', weights_only=True)
    assert all(torch.equal(saved[k], source[k]) for k in source if not k.startswith('features_'))
    model = UTLA_Net()
    model.load_state_dict(saved, strict=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lo, hi = plan['rows']
    raw = np.load(paths['traces'], mmap_mode='r', allow_pickle=False)
    assert raw.shape == (25000, 500)
    x = normalize(raw[lo:hi])
    labels = np.load(paths['labels'], allow_pickle=False)[lo:hi]
    plaintext = np.load(paths['plaintext'], allow_pickle=False)[lo:hi]
    np.savez(out / 'profiling_metadata.npz', labels=labels, plaintext=plaintext, rows=np.arange(lo, hi))
    model.cuda().eval().requires_grad_(False)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(x), 50):
            values = feature_outputs(model, torch.from_numpy(x[start:start + 50, None]).cuda())
            chunks.append([value.cpu().numpy() for value in values])
    assert all(torch.equal(value.cpu(), saved[key]) for key, value in model.state_dict().items())
    logits, encoder, penultimate = [np.concatenate([chunk[i] for chunk in chunks]) for i in range(3)]
    assert encoder.shape == (5000, 192) and penultimate.shape == (5000, 2)
    assert np.isfinite(encoder).all() and np.isfinite(penultimate).all()
    sbox = json.loads((code / 'sbox.json').read_text())
    metrics, arrays = score_logits(logits, plaintext, labels, sbox, plan['target_key'], plan['ge_tolerance'])
    hypotheses = np.asarray(sbox)[plaintext[:, None] ^ np.arange(256)[None, :]]
    totals = arrays['probabilities'][np.arange(5000)[:, None], hypotheses].sum(0)
    selected_key = int(totals.argmax())
    np.savez(out / (opts.variant + '.npz'), logits=logits, encoder=encoder, penultimate=penultimate, **arrays)
    assert sha(saved_path) == saved_hash
    save_json(out / 'result.json', {
        'variant': opts.variant, 'seed': opts.seed, 'metrics': metrics,
        'positive_selected_key': selected_key,
        'one_key_recovered': selected_key == plan['target_key'],
        'model_sha256': saved_hash, 'state_unchanged': True,
        'classifier_exactly_source': True, 'assessment_rows': plan['rows'],
        'assessment_cap': 5000, 'training_steps': 0,
        'final_arrays_opened': False, 'plan_sha256': sha(code / 'case.json'),
        'scope': plan['scientific_scope'], 'source_model_note': plan['provenance_note'],
    })
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
