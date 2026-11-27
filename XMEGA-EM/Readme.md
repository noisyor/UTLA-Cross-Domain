# XMEGA-EM

[Download and extract traces](Data/Readme.md) into Data/device01/ through Data/device08/.

From the repository root:

```bash
cd XMEGA-EM
bash Generate_ID_model.sh
python3 Source_Profiling.py 1 1
python3 Direct_Transfer_from_XMEGA-EM_to_XMEGA-EM.py 1 2
python3 Direct_Transfer_from_XMEGA-EM_to_XMEGA-Power.py 1 2
python3 UTLA_from_XMEGA-EM_to_XMEGA-EM.py 1 1 2
python3 UTLA_from_XMEGA-EM_to_XMEGA-Power.py 1 1 2
```

The Power commands also read ../XMEGA-Power/Data/device02/.
