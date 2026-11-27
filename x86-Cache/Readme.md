# x86-Cache

[Download the cache dataset](https://github.com/Cross-Platform-Cache-Attack/x86-high-freq-cache-timing-leakage) and place dataset.h5 in this directory.

From the repository root:

```bash
cd x86-Cache
python3 Source_Profiling.py 1
python3 x86_Direct_Transfer.py 1 1 2 0
python3 x86_Direct_Transfer_GELoss.py 1 1 2 0
python3 x86_XMEGA_cross_UTLA.py 1 1 2
python3 x86_XMEGA_cross_UTLA_autoenc_initial.py 1 1 2 0
```

The cross-dataset commands also read ../XMEGA-Power/Data/device02/.
