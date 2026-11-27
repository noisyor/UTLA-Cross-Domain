"""Architecture operations shared by the isolated trainer and final evaluator."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n')


def normalize(x):
    x = np.array(x, dtype=np.float32, copy=True)
    std = x.std(1, keepdims=True)
    assert np.isfinite(x).all() and (std > 0).all()
    return (x - x.mean(1, keepdims=True)) / std


from core import feature_outputs as features


def state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def mmd(source, target):
    total = torch.cat([source, target])
    distance = ((total[:, None] - total[None, :]) ** 2).sum(2)
    n, b = len(total), len(source)
    bandwidth = (distance.detach().sum() / (n*n-n)).clamp_min(1e-12) / 4
    kernels = sum(torch.exp(-distance / (bandwidth * (2 ** i))) for i in range(5))
    return (kernels[:b, :b] + kernels[b:, b:] - kernels[:b, b:] - kernels[b:, :b]).mean()


def manifest(directory):
    root = Path(directory)
    (root / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(root)}\n' for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS'))
