# CHES-2025

[Download CHES traces](https://pace-tl.gitbook.io/ches-challenge-2025) and prepare [XMEGA-Power data](../XMEGA-Power/Readme.md).

From the repository root:

```bash
cd CHES-2025
export CHES_RAW_PATH=/path/to/CHES_Challenge.h5
export CHES_DATA_PATH=$CHES_RAW_PATH
export CHES_PREPROCESSED_PATH=/path/to/CHES_Challenge_preprocessed.h5
python3 ches-preprocessing.py
python3 Source_profiling.py
python3 UTLA_from_CHES_to_XMEGA-Power.py --mode transfer --device 1
```

[Slurm commands](../Examples/UTLA/CROSS_DATASET_ROUTES.md)
