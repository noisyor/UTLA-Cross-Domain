# Unsupervised Transfer Learning Attack (UTLA)

This is the code repository for reproducing the experiments from "Attack from Shadows: Unsupervised Side-channel Transfer Learning across Devices and Modalities," appearing in AsiaCCS 2026.

**Project website:** [noisyor.github.io/UTLA-Cross-Domain](https://noisyor.github.io/UTLA-Cross-Domain/)

**Paper:** [ACM Digital Library](https://doi.org/10.1145/3779208.3805969)

Download the datasets from the links below and follow the placement instructions in each experiment folder.

## Setup

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

The scripts use PyTorch and will use CUDA when a GPU is available.

## Repository Organization

The repository is organized by source or benchmark dataset. Each folder contains source profiling and UTLA transfer code; some also include direct-transfer baselines.

1. `XMEGA-Power`: XMEGA power traces from the CDPA-SCA cross-device dataset.
2. `XMEGA-EM`: XMEGA EM traces from the CDPA-SCA cross-probe-position dataset.
3. `Sakura-AES`: Sakura AES traces from the CDPA-SCA cross-device dataset.
4. `ASCADv1-variable-key`: ASCAD variable-key traces.
5. `ASCADv2`: ASCADv2 traces.
6. `x86-Cache`: x86 cache-timing traces.
7. `CHES-2025`: CHES Challenge 2025 traces.

Each experiment folder has a local `Readme.md` with dataset layout notes.

The [Examples](Examples/README.md) directory contains runnable UTLA transfer examples and Slurm commands.

## Datasets

- XMEGA-Power: [CDPA-SCA XMEGA traces](https://github.com/CDPA-SCA/Cross-Device-Profiled-Attack/tree/main/Different_Devices/XMEGA/Data)
- XMEGA-EM: [CDPA-SCA probe-position traces](https://github.com/CDPA-SCA/Cross-Device-Profiled-Attack/tree/main/Different_Probe_Positions/Data)
- Sakura-AES: [CDPA-SCA Sakura traces](https://github.com/CDPA-SCA/Cross-Device-Profiled-Attack/tree/main/Different_Devices/SAKURA_AES/Data)
- ASCADv1 variable key: [HDF5 file](https://static.data.gouv.fr/resources/ascad-atmega-8515-variable-key/20190903-083349/ascad-variable.h5)
- ASCAD fixed key and desynchronized traces: [ASCAD archive](https://www.data.gouv.fr/s/resources/ascad/20180530-163000/ASCAD_data.zip)
- ASCADv2: [ASCADv2 dataset](https://www.data.gouv.fr/datasets/ascadv2)
- x86-Cache: [dataset.zip](https://github.com/Cross-Platform-Cache-Attack/x86-high-freq-cache-timing-leakage/blob/main/dataset.zip)
- CHES-2025: [public dataset](https://drive.google.com/drive/folders/1JGbphwZXQvN_tEhpBIbQ-q-pN9wkqKQ-?usp=sharing)

## Core Workflow

Run scripts from inside their experiment directory so relative paths resolve correctly.

Profile a source model:

```bash
python Source_Profiling.py 1 1
```

For ASCADv1 variable-key source profiling followed by ASCAD fixed-key UTLA:

```bash
cd ASCADv1-variable-key
python Source_Profiling.py 1 1
UTLA_SOURCE_CHECKPOINT=./models/pre-trained_device_ASCADv1_wGE1.pth \
  python ASCADV1_to_ASCAD_Transfer_UTLA.py 1 1 1
```

Run an in-domain or cross-domain UTLA transfer script, for example:

```bash
python XMEGA_UTLA.py 1 1 2
python UTLA_from_XMEGA-EM_to_XMEGA-EM.py 1 1 2
python UTLA_from_XMEGA-EM_to_XMEGA-Power.py 1 1 2
python UTLA_from_Sakura_to_XMEGA-Power.py 1 1 2
python x86_XMEGA_cross_UTLA.py 1 1 2
python ASCADV2_to_ASCADV1_Transfer_UTLA.py 1 1 1 1 0
```
