"""Trace-isolated XMEGA heterogeneous UTLA with the homogeneous control settings."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import mmd, normalize, state
from core import adversarial_encoder_loss, frozen_parameters
from isolation import restrict
from model import UTLA_Net


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class BatchStream:
    def __init__(self, count, seed):
        assert count % 50 == 0
        self.count = count
        self.rng = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(count, generator=self.rng)
        self.offset = 0

    def next(self):
        if self.offset == self.count:
            self.order = torch.randperm(self.count, generator=self.rng)
            self.offset = 0
        ids = self.order[self.offset:self.offset + 50]
        self.offset += 50
        return ids.cuda()


def joint(features, logits):
    probs = logits.softmax(1)
    return (probs[:, :, None] * features[:, None, :]).flatten(1)


def main():
    assert os.environ.get("SLURM_JOB_ID"), "SLURM execution required"
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--forbidden", nargs="+", required=True)
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    plan = json.loads((code / "plan.json").read_text())
    task, cfg = plan["tasks"][args.task], plan["training"]
    method = task["method"]
    assert method == "utla"
    package, output = args.package.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime = output / "runtime"
    runtime.mkdir()
    for key in ("TMPDIR", "TEMP", "TMP", "CUDA_CACHE_PATH", "XDG_CACHE_HOME"):
        os.environ[key] = str(runtime)
    torch.set_num_threads(1)
    torch.manual_seed(task["seed"])
    torch.cuda.manual_seed_all(task["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    # Initialize CUDA before restricting filesystem access.
    warm = nn.Conv1d(1, 8, 1).cuda()
    warm(torch.zeros(2, 1, 500, device="cuda")).sum().backward()
    torch.cuda.synchronize()
    del warm
    src_meta = plan["inputs"][task["source_modality"]][str(task["source_device"])]
    tgt_meta = plan["inputs"][task["target_modality"]][str(task["target_device"])]
    assert sha(package / "source_raw.npy") == src_meta["X_train.npy"]["sha256"]
    assert sha(package / "target_raw.npy") == tgt_meta["X_train.npy"]["sha256"]
    assert sha(package / "source_state.pth") == task["source_state_sha256"]
    if method != "utla":
        assert sha(package / "source_labels.npy") == src_meta["Y_ID_train.npy"]["sha256"]
    else:
        assert not (package / "source_labels.npy").exists()
    isolation = restrict(package, output, sys.prefix)
    denied = []
    for name in args.forbidden:
        try:
            handle = os.open(name, os.O_RDONLY)
        except (PermissionError, FileNotFoundError):
            denied.append(name)
        else:
            os.close(handle)
            raise AssertionError(f"forbidden input readable: {name}")
    assert len(denied) == len(args.forbidden) and len(denied) >= 5
    source_raw = np.load(package / "source_raw.npy", mmap_mode="r", allow_pickle=False)
    target_raw = np.load(package / "target_raw.npy", mmap_mode="r", allow_pickle=False)
    source_width = 1500 if task["source_modality"] == "EM" else 500
    target_width = 1500 if task["target_modality"] == "EM" else 500
    assert source_raw.shape == (25000, source_width)
    assert target_raw.shape == (25000, target_width)
    source_start = cfg["source_window_start"] if source_width == 1500 else 0
    target_start = task["target_window_start"]
    assert source_start == (450 if source_width == 1500 else 0)
    assert target_start == (450 if target_width == 1500 else 0)
    # For EM, standardize all 1500 samples before selecting the 500-sample window.
    source_x = torch.from_numpy(normalize(source_raw)[:, None,
                                                source_start:source_start + 500].copy()).cuda()
    target_x = torch.from_numpy(normalize(target_raw[:task["target_budget"]])[:, None,
                                                target_start:target_start + 500].copy()).cuda()
    source_y = None
    if method != "utla":
        labels = np.load(package / "source_labels.npy", allow_pickle=False)
        assert labels.shape == (25000,) and labels.min() >= 0 and labels.max() <= 255
        source_y = torch.from_numpy(labels.astype(np.int64, copy=True)).cuda()
    source_state = torch.load(package / "source_state.pth", map_location="cpu", weights_only=True)
    model = UTLA_Net().cuda()
    model.load_state_dict(source_state, strict=True)
    initial = state(model)
    torch.save(initial, output / "no_adapt.pth")
    source_order = BatchStream(25000, task["seed"] + 100)
    target_order = BatchStream(task["target_budget"], task["seed"] + 200)
    critic = None
    if method == "utla":
        source_model = UTLA_Net().cuda().eval().requires_grad_(False)
        source_model.load_state_dict(source_state, strict=True)
        source_features, source_earlier = [], []
        with torch.inference_mode():
            for left in range(0, len(source_x), 100):
                result = source_model(source_x[left:left + 100])
                source_features.append(result[1])
                source_earlier.append(result[2])
        source_features = torch.cat(source_features)
        source_earlier = torch.cat(source_earlier)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("features_"))
        critic = nn.Sequential(nn.Linear(192, 64), nn.SELU(), nn.Linear(64, 2)).cuda()
        opt_d = torch.optim.SGD(critic.parameters(), lr=cfg["discriminator_lr"],
                                momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
        opt_m = torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                lr=cfg["encoder_lr"], momentum=cfg["momentum"],
                                weight_decay=cfg["weight_decay"])
    elif method == "alpa":
        critic = nn.Sequential(nn.Linear(192 * 256, 64), nn.SELU(), nn.Linear(64, 2)).cuda()
        opt_d = torch.optim.SGD(critic.parameters(), lr=cfg["encoder_lr"],
                                momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
        opt_m = torch.optim.SGD(model.parameters(), lr=cfg["encoder_lr"],
                                momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    else:
        opt_m = torch.optim.SGD(model.parameters(), lr=cfg["cdpa_lr"],
                                momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    domain_labels = torch.cat((torch.ones(50), torch.zeros(50))).long().cuda()
    records = []
    started = time.monotonic()
    model.train() if method != "cdpa" else model.eval()
    for step in range(1, cfg["steps"] + 1):
        si, ti = source_order.next(), target_order.next()
        sx, tx = source_x[si], target_x[ti]
        opt_m.zero_grad(set_to_none=True)
        critic_loss = None
        critic_accuracy = None
        classification = None
        discrepancy = None
        adversarial = None
        if method == "utla":
            se, sp = source_features[si], source_earlier[si]
            with torch.no_grad():
                te = model(tx)[1]
            opt_d.zero_grad(set_to_none=True)
            domain_logits = critic(torch.cat((se, te)))
            critic_accuracy = float((domain_logits.argmax(1) == domain_labels).float().mean())
            critic_loss = nn.functional.cross_entropy(domain_logits, domain_labels)
            critic_loss.backward()
            opt_d.step()
            result = model(tx)
            te, tp = result[1], result[2]
            adversarial = adversarial_encoder_loss(critic, te)
            discrepancy = (cfg["utla_mmd_encoder_weight"] * mmd(se, te) +
                           cfg["utla_mmd_earlier_weight"] * mmd(sp, tp))
            loss = (cfg["utla_adversarial_weight"] * adversarial +
                    discrepancy)
        elif method == "cdpa":
            source_result, target_result = model(sx), model(tx)
            classification = nn.functional.cross_entropy(source_result[0], source_y[si])
            discrepancy = cfg["cdpa_mmd_weight"] * (
                mmd(source_result[1], target_result[1]) +
                mmd(model.classifier_1(source_result[1]), model.classifier_1(target_result[1])))
            loss = classification + discrepancy
        else:
            with torch.no_grad():
                source_result, target_result = model(sx), model(tx)
                joined = torch.cat((joint(source_result[1], source_result[0]),
                                    joint(target_result[1], target_result[0])))
            opt_d.zero_grad(set_to_none=True)
            domain_logits = critic(joined)
            critic_accuracy = float((domain_logits.argmax(1) == domain_labels).float().mean())
            critic_loss = nn.functional.cross_entropy(domain_logits, domain_labels)
            critic_loss.backward()
            opt_d.step()
            source_result, target_result = model(sx), model(tx)
            classification = nn.functional.cross_entropy(source_result[0], source_y[si])
            with frozen_parameters(critic):
                adversarial = nn.functional.cross_entropy(
                    critic(joint(target_result[1], target_result[0])),
                    torch.ones(50, dtype=torch.long, device="cuda"))
            loss = classification + cfg["alpa_adversarial_weight"] * adversarial
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite {method} loss at step {step}: "
                               f"source_ce={classification}, discrepancy={discrepancy}, "
                               f"adversarial={adversarial}, critic={critic_loss}")
        loss.backward()
        grad_norm = None
        if method == "cdpa":
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                               cfg["cdpa_grad_clip"]))
            assert np.isfinite(grad_norm)
        opt_m.step()
        if step in cfg["save_steps"]:
            snapshot = state(model)
            if method == "utla":
                assert all(torch.equal(snapshot[k], source_state[k]) for k in source_state
                           if not k.startswith("features_"))
            path = output / f"adapt_step_{step}.pth"
            torch.save(snapshot, path)
            record = {"step": step, "elapsed_seconds": time.monotonic() - started,
                      "model_loss": float(loss.detach()),
                      "source_ce": float(classification.detach()) if classification is not None else None,
                      "weighted_mmd": float(discrepancy.detach()) if discrepancy is not None else None,
                      "adversarial_loss": float(adversarial.detach()) if adversarial is not None else None,
                      "critic_loss": float(critic_loss.detach()) if critic_loss is not None else None,
                      "critic_accuracy": critic_accuracy,
                      "preclip_grad_norm": grad_norm,
                      "state_sha256": sha(path)}
            records.append(record)
            print(json.dumps(record), flush=True)
    assert [record["step"] for record in records] == cfg["save_steps"]
    report = {"task": task, "effective_training": cfg,
              "source_model_sha256": sha(package / "source_state.pth"),
              "source_rows": len(source_x), "target_unique_rows": len(target_x),
              "target_labels_loaded": False, "target_plaintexts_loaded": False,
              "source_labels_loaded": method != "utla", "score_data_loaded": False,
              "classifier_unchanged": method == "utla", "isolation": isolation,
              "forbidden_read_probes": denied, "milestones": records}
    (output / "training_review.json").write_text(json.dumps(report, indent=2) + "\n")
    print("MATRIX_TRAIN_COMPLETE", task["index"], flush=True)


if __name__ == "__main__":
    main()
