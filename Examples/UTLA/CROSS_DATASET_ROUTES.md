# Cross-dataset UTLA transfer commands

Each transfer family uses **one parameterized public attack script**. Choose a route, source device, and target device; the script and its arguments are defined in [cross_dataset_routes.json](cross_dataset_routes.json). `SOURCE` and `TARGET` below are device IDs from the indicated ranges. [show_route_command.py](show_route_command.py) prints the source preparation and attack commands for the selected route.

| Route ID | Source → target | Attack script | Arguments |
|---|---|---|---|
| `sakura-to-xmega-em` | Sakura 1–3 → XMEGA EM 1–8 | [Sakura to XMEGA EM](../../Sakura-AES/UTLA_from_Sakura_to_XMEGA-EM.py) | `1 SOURCE TARGET` |
| `sakura-to-xmega-power` | Sakura 1–3 → XMEGA Power 1–8 | [Sakura to XMEGA Power](../../Sakura-AES/UTLA_from_Sakura_to_XMEGA-Power.py) | `1 SOURCE TARGET` |
| `ascadv1-to-xmega-em` | ASCADv1 variable 1 → XMEGA EM 1–8 | [ASCADv1 to XMEGA EM](../../ASCADv1-variable-key/ASCADV1_XMEGA_EM_Transfer_UTLA.py) | `1 SOURCE TARGET` |
| `ascadv1-to-ascad-fixed` | ASCADv1 variable 1 → ASCAD fixed/desync 1–3 | [ASCADv1 to ASCAD](../../ASCADv1-variable-key/ASCADV1_to_ASCAD_Transfer_UTLA.py) | `1 SOURCE TARGET` |
| `ascadv2-to-ascadv1` | ASCADv2 1 → ASCADv1 variable 1 | [ASCADv2 to ASCADv1](../../ASCADv2/ASCADV2_to_ASCADV1_Transfer_UTLA.py) | `1 SOURCE TARGET 0 0` |
| `x86-to-xmega-power` | x86 cache 1 → XMEGA Power 1–8 | [x86 to XMEGA Power](../../x86-Cache/x86_XMEGA_cross_UTLA.py) | `1 SOURCE TARGET` |
| `ches-to-xmega-power` | CHES 1 → XMEGA Power 1–8 | [CHES to XMEGA Power](../../CHES-2025/UTLA_from_CHES_to_XMEGA-Power.py) | `--mode transfer --device TARGET` |

For `ascadv1-to-ascad-fixed`, target 1 is fixed, target 2 is desync50, and target 3 is desync100.

## Prepare the source and choose devices

Download and arrange the source and target data as described in the [Sakura](../../Sakura-AES/Readme.md), [ASCADv1](../../ASCADv1-variable-key/Readme.md), [ASCADv2](../../ASCADv2/Readme.md), [x86](../../x86-Cache/Readme.md), or [CHES](../../CHES-2025/Readme.md) instructions. Place large data on storage accessible to compute nodes and link it into the paths expected by the scripts. CHES also requires `ches-preprocessing.py` before source profiling. The ASCADv2 attack reads ASCADv1 data as its target; its target encoder starts from the declared random seed with the ASCADv2 source classifier. CHES uses the same source-classifier and random-encoder setup by default.

From this directory, list routes and print one concrete command pair:

```bash
python3 show_route_command.py --list
python3 show_route_command.py --route sakura-to-xmega-em \
  --source-device 1 --target-device 2
```

The printer shows the required working directory. For this Sakura route, it gives `python3 Source_Profiling.py 1 1` for source preparation and `python3 UTLA_from_Sakura_to_XMEGA-EM.py 1 1 2` for the attack. Set a different route and device IDs to generate the corresponding commands for any other transfer family.

## Run with Slurm

Adjust the partition, GPU, time, CPU, and memory directives in the supplied Slurm scripts to match your cluster. Set the variables below on a host where you can submit jobs. Submit source preparation once, then submit the attack after that job completes. For CHES, set `CHES_RAW_PATH` and `CHES_PREPROCESSED_PATH` and run [preprocess_ches.sbatch](preprocess_ches.sbatch) before source preparation.

```bash
cd Examples/UTLA
export UTLA_ROUTE=sakura-to-xmega-em
export UTLA_SOURCE_DEVICE=1
export UTLA_TARGET_DEVICE=2
export UTLA_PYTHON=/path/to/environment/bin/python
export UTLA_LOG_DIR=/path/to/logs
mkdir -p "$UTLA_LOG_DIR"

export UTLA_PHASE=source
sbatch --export=ALL --output="$UTLA_LOG_DIR/%j.out" run_cross_route.sbatch

# After the source job completes:
export UTLA_PHASE=attack
sbatch --export=ALL --output="$UTLA_LOG_DIR/%j.out" run_cross_route.sbatch
```

The dispatcher runs the linked public script from its family directory. The scripts print their final `NTGE` and `GE` values and save model and result files in that directory; CHES uses `models_utla/`, `results_utla/`, and `figures_utla/`. The [numeric examples](CASES.md) use their separate `N_GE` calculation and [protocol](PROTOCOL.md).
