# UTLA examples

Install the [dependencies](../../requirements.txt) and arrange the [public datasets](../../README.md) before running these commands from the repository root.

```bash
cd Examples/UTLA
export UTLA_DATA_ROOT=/path/to/data
export UTLA_WORK_ROOT=/path/to/work
export UTLA_PYTHON=/path/to/environment/bin/python
mkdir -p "$UTLA_WORK_ROOT/logs"
```

## Listed case

```bash
"$UTLA_PYTHON" reproduce_nge.py --list
"$UTLA_PYTHON" reproduce_nge.py --case xmega-em-1-to-2 --data-root "$UTLA_DATA_ROOT" --output "$UTLA_WORK_ROOT/result.json"
```

For Slurm, edit the resource lines in the `.sbatch` files for your cluster:

```bash
export UTLA_CASE=xmega-em-1-to-2
sbatch --export=ALL --output="$UTLA_WORK_ROOT/logs/%j.out" reproduce_nge.sbatch
```

To run adaptation and evaluation for the same case:

```bash
sbatch --export=ALL --output="$UTLA_WORK_ROOT/logs/%j.out" run_case.sbatch
```

For the random-initialization example, set `UTLA_CASE=random-start-42` through `random-start-49` before submitting `run_case.sbatch`.

## XMEGA device pair

```bash
"$UTLA_PYTHON" run_try_case.py --list
"$UTLA_PYTHON" run_try_case.py --family xmega-em-to-power --source-device 1 --target-device 1 --data-root "$UTLA_DATA_ROOT" --preflight
export UTLA_FAMILY=xmega-em-to-power
export UTLA_SOURCE_DEVICE=1
export UTLA_TARGET_DEVICE=1
sbatch --export=ALL --output="$UTLA_WORK_ROOT/logs/%j.out" run_try_case.sbatch
```

## Cross-dataset routes

```bash
"$UTLA_PYTHON" show_route_command.py --list
"$UTLA_PYTHON" show_route_command.py --route sakura-to-xmega-em --source-device 1 --target-device 2
```

Slurm commands for these routes and CHES preprocessing: [CROSS_DATASET_ROUTES.md](CROSS_DATASET_ROUTES.md).

## Package checks

```bash
"$UTLA_PYTHON" verify_cases.py --weights
"$UTLA_PYTHON" generate_cases_md.py --check
```
