# Sakura-AES

[Download and extract traces](Data/Readme.md) into Data/deviceN/.

From the repository root:

```bash
cd Sakura-AES
python3 Source_Profiling.py 1 1
python3 Direct_Transfer_from_Sakura_to_Sakura.py 1 1 2
python3 UTLA_from_Sakura_to_XMEGA-EM.py 1 1 2
python3 UTLA_from_Sakura_to_XMEGA-Power.py 1 1 2
```

The cross-dataset commands also read ../XMEGA-EM/Data/device02/ or ../XMEGA-Power/Data/device02/.
