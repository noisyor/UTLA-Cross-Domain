# ASCADv1 variable key

[Download and data layout](Data/Readme.md). Place ascad-variable.h5 in this directory.

From the repository root:

```bash
cd ASCADv1-variable-key
python3 Source_Profiling.py 1 1
python3 ASCAD_Direct_Transfer_ASCADv1.py 1 0
python3 ASCAD_Direct_Transfer_ASCADv1_usingGE.py 1 0
python3 ASCADV1_XMEGA_EM_Transfer_UTLA.py 1 1 1
python3 ASCADV1_to_ASCAD_Transfer_UTLA.py 1 1 1
```

The last two commands read target data from ../XMEGA-EM/Data/device01/ and Data/ASCAD/, respectively.
