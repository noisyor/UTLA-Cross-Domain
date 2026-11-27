# XMEGA-Power

[Download and extract traces](Data/Readme.md) into Data/device01/ through Data/device08/.

From the repository root:

```bash
cd XMEGA-Power
bash Generate_ID_model.sh
python3 Source_Profiling.py 1 1
python3 XMEGA_Direct_Transfer.py 1 1 2 0
python3 XMEGA_UTLA.py 1 1 2
```
