# PARL-USV Simulation

Reproducible Python simulation and evaluation for the related
`PARL-USV-Obstacle-Avoidance` project. The repository covers fixed-obstacle
and unknown-obstacle USV navigation with geometric RRT*, PARL-RRT* and
uncertainty-aware PARL-RRT*.

The original research workspace is intentionally separate. This repository is
the editable, GitHub-ready simulation codebase; generated results, private boat
logs and model checkpoints are not committed.

## Included scenarios

- `single`: one fixed obstacle;
- `staggered`: two fixed obstacles;
- `narrow`: multiple fixed obstacles forming a narrow channel;
- `lidar` map mode: obstacles are discovered online instead of supplied as a
  complete prior map.

The supplementary `gated` scenario is retained for additional stress testing.

## Repository layout

```text
configs/                         Frozen plant and uncertainty configuration
avoidance_benchmark.py           Lightweight controller comparison
chapter3_pipeline.py             Main fixed/unknown obstacle experiment
uncertainty_mp_rrt.py            U-PARL motion-primitive validation
prediction_evidence.py           PARL uncertainty calibration
plant_identification.py          Grey-box plant identification
data_driven_plant.py             Identified simulation plant
test_identified_plant.py         Regression tests
project_paths.py                 Portable external-path configuration
```

## Installation

Python 3.8 or newer is recommended.

```bash
git clone <repository-url> PARL-USV-Simulation
cd PARL-USV-Simulation
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Quick simulation

The physics, DWA, MPC and APF comparison does not require PARL checkpoints:

```bash
python3 avoidance_benchmark.py \
  --seeds 1 --scenario staggered --skip-parl --skip-mpc
```

Results are written to `results/avoidance/`. The complete results directory is
ignored by Git so repeated experiments do not modify the repository.
Omit `--skip-mpc` when the slower MPC baseline is required.

## PARL configuration

Full PARL experiments use the already completed PARL repository and the
related ROS obstacle-avoidance repository. Set these variables before running:

```bash
export PARL_PROJECT_ROOT=/path/to/PARL
export PARL_USV_ROS_PACKAGE=/path/to/bz/src/usv_control
export USV_DATA_ROOT=/path/to/real_boat_csv
```

`PARL_PROJECT_ROOT` must contain:

```text
models1/best_concat_model_10_60_seed*.pth
data1/baseline_normalizer_10_60.pkl
motion_predictor.py
train_residual_model.py
```

The default `PARL_USV_ROS_PACKAGE` is the sibling path
`../bz/src/usv_control`, so cloning the two related repositories next to one
another requires no override. See `.env.example` for all optional paths.

Model checkpoints and real-boat logs are excluded because they are external
research assets. The frozen 90% uncertainty profile needed by U-PARL is
included under `configs/`.

## Main experiments

Run the three fixed-map scenarios with one paired seed:

```bash
python3 chapter3_pipeline.py \
  --seeds 1 --scenario all --map-mode known \
  --run-name fixed_smoke_v1
```

Run unknown-obstacle simulation using online LiDAR-style mapping:

```bash
python3 chapter3_pipeline.py \
  --seeds 1 --scenario all --map-mode lidar \
  --run-name unknown_smoke_v1
```

Formal experiments normally use `--seeds 10`. Every run receives an immutable
output directory; reuse of the same `--run-name` is rejected.

## Identification and calibration

Re-identify the hidden plant from real-boat logs:

```bash
python3 plant_identification.py --data-root "$USV_DATA_ROOT"
```

Regenerate PARL prediction evidence and uncertainty calibration:

```bash
python3 prediction_evidence.py
```

Regenerated calibration output is written under `results/`. Review it before
replacing the frozen CSV files in `configs/`.

## Modification points

- Scenario layouts: `avoidance_benchmark.py`, function `scenarios()`.
- Dynamics and actuator limits: constants near the top of
  `avoidance_benchmark.py`.
- Planner, safety and perception parameters: constants near the top of
  `chapter3_pipeline.py`.
- External paths: `project_paths.py` or the variables in `.env.example`.
- Identified plant parameters: `configs/identified_plant.json`.

Use a new run name after changing parameters so old and new results cannot be
mixed accidentally.

## Verification

```bash
python3 -m unittest -v test_identified_plant.py
python3 -m py_compile *.py
```

ROS Noetic users can optionally check the local turtlesim installation:

```bash
./validate_turtlesim_linux.sh
```
