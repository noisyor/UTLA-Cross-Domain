# Fixed-protocol UTLA examples

This catalog contains one archived final-state example for each of 159 listed pairs. Each XMEGA example has a finite analytic `N_GE` under the fixed positive score. Sakura reports its separate empirical stable-zero trace count. The table reports the listed examples; the four XMEGA transfer families can also be run with [run_try_case.py](run_try_case.py) and source and target device parameters. Seven other transfer routes are documented in [CROSS_DATASET_ROUTES.md](CROSS_DATASET_ROUTES.md).

Run [reproduce_nge.py](reproduce_nge.py) with a case ID and the public dataset root to recompute the listed trace count from its archived final state. The source model, final state, training review, result, and their hashes are mapped in [cases.json](cases.json).

## Sakura device to device (6 examples)

| Case ID | Source → target | Final selected key | Trace count |
|---|---:|---:|---:|
| `sakura-1-to-2` | 1 → 2 | trial-wise | 3446 |
| `sakura-1-to-3` | 1 → 3 | trial-wise | 1166 |
| `sakura-2-to-1` | 2 → 1 | trial-wise | 4116 |
| `sakura-2-to-3` | 2 → 3 | trial-wise | 1411 |
| `sakura-3-to-1` | 3 → 1 | trial-wise | 916 |
| `sakura-3-to-2` | 3 → 2 | trial-wise | 1521 |

## XMEGA EM to EM (56 examples)

| Case ID | Source → target | Final selected key | Trace count |
|---|---:|---:|---:|
| `xmega-em-1-to-2` | 1 → 2 | 2 | 62 |
| `xmega-em-1-to-3` | 1 → 3 | 3 | 30 |
| `xmega-em-1-to-4` | 1 → 4 | 4 | 78 |
| `xmega-em-1-to-5` | 1 → 5 | 5 | 22 |
| `xmega-em-1-to-6` | 1 → 6 | 6 | 30 |
| `xmega-em-1-to-7` | 1 → 7 | 7 | 22 |
| `xmega-em-1-to-8` | 1 → 8 | 8 | 25 |
| `xmega-em-2-to-1` | 2 → 1 | 1 | 22 |
| `xmega-em-2-to-3` | 2 → 3 | 3 | 20 |
| `xmega-em-2-to-4` | 2 → 4 | 4 | 34 |
| `xmega-em-2-to-5` | 2 → 5 | 5 | 28 |
| `xmega-em-2-to-6` | 2 → 6 | 6 | 24 |
| `xmega-em-2-to-7` | 2 → 7 | 7 | 20 |
| `xmega-em-2-to-8` | 2 → 8 | 8 | 27 |
| `xmega-em-3-to-1` | 3 → 1 | 1 | 45 |
| `xmega-em-3-to-2` | 3 → 2 | 2 | 48 |
| `xmega-em-3-to-4` | 3 → 4 | 4 | 97 |
| `xmega-em-3-to-5` | 3 → 5 | 5 | 59 |
| `xmega-em-3-to-6` | 3 → 6 | 6 | 47 |
| `xmega-em-3-to-7` | 3 → 7 | 7 | 34 |
| `xmega-em-3-to-8` | 3 → 8 | 8 | 42 |
| `xmega-em-4-to-1` | 4 → 1 | 1 | 85 |
| `xmega-em-4-to-2` | 4 → 2 | 2 | 157 |
| `xmega-em-4-to-3` | 4 → 3 | 3 | 29 |
| `xmega-em-4-to-5` | 4 → 5 | 5 | 27 |
| `xmega-em-4-to-6` | 4 → 6 | 6 | 124 |
| `xmega-em-4-to-7` | 4 → 7 | 7 | 94 |
| `xmega-em-4-to-8` | 4 → 8 | 8 | 37 |
| `xmega-em-5-to-1` | 5 → 1 | 1 | 24 |
| `xmega-em-5-to-2` | 5 → 2 | 2 | 64 |
| `xmega-em-5-to-3` | 5 → 3 | 3 | 45 |
| `xmega-em-5-to-4` | 5 → 4 | 4 | 39 |
| `xmega-em-5-to-6` | 5 → 6 | 6 | 56 |
| `xmega-em-5-to-7` | 5 → 7 | 7 | 45 |
| `xmega-em-5-to-8` | 5 → 8 | 8 | 32 |
| `xmega-em-6-to-1` | 6 → 1 | 1 | 24 |
| `xmega-em-6-to-2` | 6 → 2 | 2 | 28 |
| `xmega-em-6-to-3` | 6 → 3 | 3 | 26 |
| `xmega-em-6-to-4` | 6 → 4 | 4 | 47 |
| `xmega-em-6-to-5` | 6 → 5 | 5 | 24 |
| `xmega-em-6-to-7` | 6 → 7 | 7 | 18 |
| `xmega-em-6-to-8` | 6 → 8 | 8 | 29 |
| `xmega-em-7-to-1` | 7 → 1 | 1 | 20 |
| `xmega-em-7-to-2` | 7 → 2 | 2 | 31 |
| `xmega-em-7-to-3` | 7 → 3 | 3 | 28 |
| `xmega-em-7-to-4` | 7 → 4 | 4 | 35 |
| `xmega-em-7-to-5` | 7 → 5 | 5 | 27 |
| `xmega-em-7-to-6` | 7 → 6 | 6 | 23 |
| `xmega-em-7-to-8` | 7 → 8 | 8 | 31 |
| `xmega-em-8-to-1` | 8 → 1 | 1 | 27 |
| `xmega-em-8-to-2` | 8 → 2 | 2 | 31 |
| `xmega-em-8-to-3` | 8 → 3 | 3 | 31 |
| `xmega-em-8-to-4` | 8 → 4 | 4 | 31 |
| `xmega-em-8-to-5` | 8 → 5 | 5 | 24 |
| `xmega-em-8-to-6` | 8 → 6 | 6 | 32 |
| `xmega-em-8-to-7` | 8 → 7 | 7 | 29 |

## XMEGA Power to Power (51 examples)

| Case ID | Source → target | Final selected key | Trace count |
|---|---:|---:|---:|
| `xmega-power-1-to-2` | 1 → 2 | 2 | 456 |
| `xmega-power-1-to-3` | 1 → 3 | 3 | 148 |
| `xmega-power-1-to-4` | 1 → 4 | 4 | 27 |
| `xmega-power-1-to-5` | 1 → 5 | 5 | 40 |
| `xmega-power-1-to-6` | 1 → 6 | 6 | 22 |
| `xmega-power-1-to-7` | 1 → 7 | 7 | 190 |
| `xmega-power-1-to-8` | 1 → 8 | 8 | 30 |
| `xmega-power-2-to-3` | 2 → 3 | 3 | 23 |
| `xmega-power-2-to-4` | 2 → 4 | 4 | 88 |
| `xmega-power-2-to-5` | 2 → 5 | 5 | 110 |
| `xmega-power-2-to-6` | 2 → 6 | 6 | 146 |
| `xmega-power-2-to-7` | 2 → 7 | 7 | 32 |
| `xmega-power-2-to-8` | 2 → 8 | 8 | 287 |
| `xmega-power-3-to-1` | 3 → 1 | 1 | 41 |
| `xmega-power-3-to-2` | 3 → 2 | 2 | 48 |
| `xmega-power-3-to-4` | 3 → 4 | 4 | 43 |
| `xmega-power-3-to-5` | 3 → 5 | 5 | 53 |
| `xmega-power-3-to-6` | 3 → 6 | 6 | 238 |
| `xmega-power-3-to-7` | 3 → 7 | 7 | 23 |
| `xmega-power-3-to-8` | 3 → 8 | 8 | 77 |
| `xmega-power-4-to-1` | 4 → 1 | 1 | 242 |
| `xmega-power-4-to-2` | 4 → 2 | 2 | 59 |
| `xmega-power-4-to-3` | 4 → 3 | 3 | 68 |
| `xmega-power-4-to-5` | 4 → 5 | 5 | 43 |
| `xmega-power-4-to-6` | 4 → 6 | 6 | 57 |
| `xmega-power-4-to-7` | 4 → 7 | 7 | 97 |
| `xmega-power-4-to-8` | 4 → 8 | 8 | 127 |
| `xmega-power-5-to-2` | 5 → 2 | 2 | 76 |
| `xmega-power-5-to-3` | 5 → 3 | 3 | 1609 |
| `xmega-power-5-to-4` | 5 → 4 | 4 | 21 |
| `xmega-power-5-to-7` | 5 → 7 | 7 | 60 |
| `xmega-power-6-to-1` | 6 → 1 | 1 | 66 |
| `xmega-power-6-to-2` | 6 → 2 | 2 | 24 |
| `xmega-power-6-to-3` | 6 → 3 | 3 | 29 |
| `xmega-power-6-to-4` | 6 → 4 | 4 | 43 |
| `xmega-power-6-to-5` | 6 → 5 | 5 | 43 |
| `xmega-power-6-to-7` | 6 → 7 | 7 | 46 |
| `xmega-power-6-to-8` | 6 → 8 | 8 | 46 |
| `xmega-power-7-to-1` | 7 → 1 | 1 | 79 |
| `xmega-power-7-to-2` | 7 → 2 | 2 | 35 |
| `xmega-power-7-to-3` | 7 → 3 | 3 | 52 |
| `xmega-power-7-to-4` | 7 → 4 | 4 | 40 |
| `xmega-power-7-to-5` | 7 → 5 | 5 | 150 |
| `xmega-power-7-to-6` | 7 → 6 | 6 | 26 |
| `xmega-power-7-to-8` | 7 → 8 | 8 | 41 |
| `xmega-power-8-to-1` | 8 → 1 | 1 | 23 |
| `xmega-power-8-to-2` | 8 → 2 | 2 | 21 |
| `xmega-power-8-to-3` | 8 → 3 | 3 | 39 |
| `xmega-power-8-to-4` | 8 → 4 | 4 | 36 |
| `xmega-power-8-to-5` | 8 → 5 | 5 | 85 |
| `xmega-power-8-to-6` | 8 → 6 | 6 | 28 |

## XMEGA EM to Power (20 examples)

| Case ID | Source → target | Final selected key | Trace count |
|---|---:|---:|---:|
| `xmega-em-to-power-2-to-1` | 2 → 1 | 1 | 75 |
| `xmega-em-to-power-2-to-2` | 2 → 2 | 2 | 345 |
| `xmega-em-to-power-2-to-5` | 2 → 5 | 5 | 286 |
| `xmega-em-to-power-2-to-6` | 2 → 6 | 6 | 76 |
| `xmega-em-to-power-2-to-7` | 2 → 7 | 7 | 1031 |
| `xmega-em-to-power-2-to-8` | 2 → 8 | 8 | 1365 |
| `xmega-em-to-power-3-to-1` | 3 → 1 | 1 | 217 |
| `xmega-em-to-power-3-to-6` | 3 → 6 | 6 | 215 |
| `xmega-em-to-power-4-to-2` | 4 → 2 | 2 | 734 |
| `xmega-em-to-power-4-to-6` | 4 → 6 | 6 | 125 |
| `xmega-em-to-power-6-to-1` | 6 → 1 | 1 | 480 |
| `xmega-em-to-power-6-to-6` | 6 → 6 | 6 | 442 |
| `xmega-em-to-power-7-to-2` | 7 → 2 | 2 | 1891 |
| `xmega-em-to-power-7-to-3` | 7 → 3 | 3 | 144 |
| `xmega-em-to-power-7-to-5` | 7 → 5 | 5 | 2651 |
| `xmega-em-to-power-8-to-1` | 8 → 1 | 1 | 231 |
| `xmega-em-to-power-8-to-4` | 8 → 4 | 4 | 1006 |
| `xmega-em-to-power-8-to-6` | 8 → 6 | 6 | 100 |
| `xmega-em-to-power-8-to-7` | 8 → 7 | 7 | 1067 |
| `xmega-em-to-power-8-to-8` | 8 → 8 | 8 | 689 |

## XMEGA Power to EM (26 examples)

| Case ID | Source → target | Final selected key | Trace count |
|---|---:|---:|---:|
| `xmega-power-to-em-2-to-1` | 2 → 1 | 1 | 2863 |
| `xmega-power-to-em-2-to-4` | 2 → 4 | 4 | 4962 |
| `xmega-power-to-em-2-to-6` | 2 → 6 | 6 | 1860 |
| `xmega-power-to-em-2-to-8` | 2 → 8 | 8 | 2288 |
| `xmega-power-to-em-3-to-1` | 3 → 1 | 1 | 1875 |
| `xmega-power-to-em-3-to-4` | 3 → 4 | 4 | 6961 |
| `xmega-power-to-em-3-to-5` | 3 → 5 | 5 | 2087 |
| `xmega-power-to-em-3-to-6` | 3 → 6 | 6 | 2414 |
| `xmega-power-to-em-3-to-8` | 3 → 8 | 8 | 4277 |
| `xmega-power-to-em-4-to-2` | 4 → 2 | 2 | 7273 |
| `xmega-power-to-em-4-to-3` | 4 → 3 | 3 | 805 |
| `xmega-power-to-em-4-to-4` | 4 → 4 | 4 | 1212 |
| `xmega-power-to-em-4-to-5` | 4 → 5 | 5 | 7175 |
| `xmega-power-to-em-4-to-7` | 4 → 7 | 7 | 1539 |
| `xmega-power-to-em-4-to-8` | 4 → 8 | 8 | 8009 |
| `xmega-power-to-em-5-to-4` | 5 → 4 | 4 | 4866 |
| `xmega-power-to-em-5-to-5` | 5 → 5 | 5 | 1681 |
| `xmega-power-to-em-6-to-1` | 6 → 1 | 1 | 1473 |
| `xmega-power-to-em-6-to-4` | 6 → 4 | 4 | 9980 |
| `xmega-power-to-em-6-to-5` | 6 → 5 | 5 | 1185 |
| `xmega-power-to-em-6-to-6` | 6 → 6 | 6 | 1716 |
| `xmega-power-to-em-7-to-1` | 7 → 1 | 1 | 9004 |
| `xmega-power-to-em-7-to-4` | 7 → 4 | 4 | 2303 |
| `xmega-power-to-em-7-to-5` | 7 → 5 | 5 | 823 |
| `xmega-power-to-em-7-to-6` | 7 → 6 | 6 | 1093 |
| `xmega-power-to-em-7-to-7` | 7 → 7 | 7 | 6328 |

The XMEGA trace count is the first analytic integer GE=1 crossing. The Sakura count is the first evaluated trace prefix where mean empirical rank reaches zero and remains there across 100 fixed shuffles. These two metrics should be named separately when reporting a result.
