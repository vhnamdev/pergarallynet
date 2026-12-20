# perga64 package

The `perga64` package holds the reunion simulator, the neural policies, the baselines and every training and evaluation script used for PargaRallyNet. Everything runs on CPU. Run all commands from the repository root.

## Quick checks

```bash
python -B -m perga64 splits                                   # print the fixed seed splits
python -B -m perga64 run --split train --index 0              # one episode with the reference controller
python -B -m perga64 run --split train --index 0 --trace /tmp/trace.json
python -B -m unittest discover -s perga64 -p "test_*.py" -t .
```

A trace stores observations, executed commands and poses. The true pose (`debug_pose`) is never part of the controller input. A beacon angle of `null` means no new packet; `0` is a valid packet from straight ahead.

## Seeds

| Split | Seeds | Use |
|---|---|---|
| Train | 0–127 | training data for policies and forecasters |
| Validation | 1000–1023 | model selection and development studies |
| Development test | 2000–2099 (plus sets defined in individual scripts) | intermediate held-out comparisons |
| Locked final test | 6000–6029 | final PargaRallyNet results only |

Each seed fixes the start pose, the beacon loss schedule and the noise sequence. An episode lasts at most 75 s at 0.1 s steps, and the rover counts as reunited inside a 0.45 m radius of the group.

## Final model (PargaRallyNet)

| Step | Module | Output |
|---|---|---|
| Policies: imitation of the KF-CV teacher + 2 DAgger rounds, 20 inputs per branch | `train_kf.py` | `runs/final-10init/policy-seed-N/{bridge,control}.pt` |
| Learned residual forecaster | `learned_forecast.py --residual` | `runs/final-10init/forecaster-seed-N/forecaster.pt` |
| NIS-gated forecast, selector, closed-loop evaluation | `baselines.py`, `evaluate_gate.py`, `evaluate_realism.py` | per-episode CSV files |
| MuJoCo evaluation | `mujoco_world.py`, `evaluate_mujoco.py` | per-episode CSV files |
| Statistics | `analyze_final.py`, `analyze_mujoco.py` | `summary.txt`, `summary.json` |
| Architecture ablations (4/16 layers, no GRU, no Kalman inputs) | `model_variants.py`, `ablate.py` | |

The gated forecaster is selected with environment variables read by `baselines.py` and `evaluate_realism.py`:

| Variable | Final value | Meaning |
|---|---|---|
| `PERGA_FORECASTER` | path to `forecaster.pt` | learned residual forecaster |
| `PERGA_RKF_LEAD` | `gated` | intercept forecast: KF-CV, switched to the learned forecaster on a NIS alarm |
| `PERGA_RKF_FEAT` | `kf_cv` | estimator behind the 6 Kalman input features |
| `PERGA_GATE_NIS` | `9.21` | χ² threshold (99 %, 2 degrees of freedom) |
| `PERGA_GATE_GAP_S` | `1000` | beacon-gap trigger, disabled |
| `PERGA_VARIANT` | `d64` | architecture variant for ablations (`d4`, `d16`, `mlp64`, `nokf`) |

See the top-level README for the full command sequence.

## Development history

The final model was reached through a series of controlled experiments. Their scripts are kept so that each step can be reproduced:

- **Stationary group, two 64-layer policies** (`simulation.py`, `model.py`, `train_cpu.py`, `evaluate_validation.py`): bridge vs control routing with identical initialization, batch order and seeds.
- **Moving group and beacon cache** (`footprint.py`, `train_footprint.py`): a group on a circle at 0.23 m/s, a beacon every 5 s, a cache of up to 6 marks that expire after 30 s.
- **Intercept forecasts** (`evaluate_intercept.py`, `evaluate_s_curve.py`, `evaluate_stress.py`): latest mark, two-point velocity, three-point line fit, learned linear fit; S-curve and sharp-turn stress matrices.
- **Imitation of the constant-acceleration pursuer** (`train_stress.py`), **geometric command selector** (`evaluate_gate.py`), **DAgger** (`train_dagger.py`, `summarize_dagger.py`) and a **geometry-aware loss** (`train_geometry_loss.py`).
- **Footprint smoothing** (`footprint_filter.py`, `adaptive_footprint_filter.py`, `compare_smoothed_teacher.py`) and restart rules for stop-and-go groups (`evaluate_restart_phase.py`, `evaluate_two_footprint_gate.py`).
- **Expanded coverage and classical baselines** (`coverage_scenarios.py`, `baselines.py`, `evaluate_kf_gate.py`): 16 group paths, 4 delivery regimes, 3 noise levels; KF-CV, IMM, proportional navigation and oracle.
- **Model mismatch** (`realism.py`, `evaluate_realism.py`): delay, outliers, Gilbert–Elliott burst loss and odometry drift, which led to the Kalman inputs, the KF-CV teacher and the gated learned forecaster of the final model.

Only the locked final run (`runs/final-10init/`) and the MuJoCo summary (`runs/mujoco-test/`) are stored in the repository. Other run folders are created locally by these scripts and ignored by git.
