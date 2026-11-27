# ASCADv2

[Download ASCADv2](https://www.data.gouv.fr/fr/datasets/ascadv2/#/resources/a6cf925c-079c-4468-a723-d94bce6c31f8) and place the extracted file here as ascadv2.h5. The transfer command also reads ../ASCADv1-variable-key/ascad-variable.h5.

From the repository root:

```bash
cd ASCADv2
python3 Source_Profiling.py 1
python3 ASCADV2_Direct_Transfer.py 1 0
python3 ASCADV2_to_ASCADV1_Transfer_UTLA.py 1 1 1 0 0
```
