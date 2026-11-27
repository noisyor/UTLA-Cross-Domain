"""Build per-task input packages; target labels stay outside adaptation."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    plan = json.loads((code / "plan.json").read_text())
    task = plan["tasks"][args.task]
    args.package.mkdir(parents=True, exist_ok=False)
    for role in ("source", "target"):
        device = task[f"{role}_device"]
        raw = args.root / "XMEGA-Power/Data" / f"device{device:02d}/X_train.npy"
        expected = plan["inputs"]["Power"][str(device)]["X_train.npy"]
        assert raw.stat().st_size == expected["bytes"] and sha(raw) == expected["sha256"]
        try:
            os.link(raw, args.package / f"{role}_raw.npy")
        except OSError:
            shutil.copy2(raw, args.package / f"{role}_raw.npy")
    if task["method"] in ("cdpa", "alpa"):
        device = task["source_device"]
        labels = args.root / "XMEGA-Power/Data" / f"device{device:02d}/Y_ID_train.npy"
        expected = plan["inputs"]["Power"][str(device)]["Y_ID_train.npy"]
        assert labels.stat().st_size == expected["bytes"] and sha(labels) == expected["sha256"]
        shutil.copy2(labels, args.package / "source_labels.npy")
    state = code / "source_models/selected/Power" / f"device{task['source_device']:02d}.pth"
    assert sha(state) == task["source_state_sha256"]
    shutil.copy2(state, args.package / "source_state.pth")
    print(task["method"], task["source_device"], task["target_device"])


if __name__ == "__main__":
    main()
