# PergaRallyNet

**Learning to rejoin a moving group from intermittent beacons.**

PergaRallyNet is a controller for an unmanned ground vehicle (UGV) that has been separated from a moving group and must drive back to it. The only information about the group is a position beacon sent by the group leader every 5 s, and that beacon stream is unreliable: packets arrive late, are lost in bursts, or carry wrong positions (outliers). The rover knows its own motion only from wheel odometry and a gyro.

The problem framing is inspired by larvae of the sawfly *Perga affinis*: a larva separated from its colony taps on the substrate and the group responds, so it keeps moving toward the group from intermittent cues. The beacon protocol and the bilateral (left/right) network are engineering abstractions; they make no claim about the anatomy or neural mechanisms of the sawfly.

<p align="center">
  <img src="docs/media/separation-rejoin.gif" width="720" alt="A UGV formation drives, robot R5 separates, then rejoins with PergaRallyNet">
  <br><em>A formation drives, robot R5 is cut off and loses its radio link, then rejoins using only beacons (MuJoCo physics).
  Full-quality video: <a href="docs/media/separation-rejoin.mp4">separation-rejoin.mp4</a></em>
</p>

## Network architecture

<p align="center">
  <img src="docs/figures/pergarallynet-architecture-en.png" width="900" alt="PergaRallyNet architecture">
</p>

PergaRallyNet has three stages:

1. **Beacons and Kalman filter (A).** Received beacons go into a cache of at most 6 time-stamped marks (marks older than 30 s are dropped). A constant-velocity Kalman filter (KF-CV) runs over the cache. Each branch gets 14 beacon features (the newest marks relative to the rover, their ages, the yaw rate) plus 6 Kalman features (estimated group position, its motion over 1 s, and the intercept point), i.e. **20 inputs per branch**.
2. **Two 64-layer bilateral policies (B).** Each policy has a left and a right branch with shared weights: an input layer (20 → 16, tanh), 30 residual layers (16 units, SiLU), a 16-unit GRU at layer 32, 31 more residual layers and an output layer (16 → 1, tanh) that commands one wheel. In the **bridge** policy each GRU reads 12 channels from its own branch and 4 from the opposite branch; the **control** policy takes all 16 from its own branch. Both are trained by imitation of a KF-CV pursuit teacher followed by DAgger, under delay, outlier and burst-loss conditions.
3. **Forecast and selection (C).** The intercept point comes from the KF-CV forecast, unless a NIS test (χ² 99 % over the last 3 beacons) raises an alarm; then a small **learned residual forecaster** (MLP 3×96) corrects the Kalman forecast. A selector projects each candidate command (bridge, control, geometric pursuit) 0.5 s ahead and scores it by distance to the intercept plus heading error. A learned command is executed only when its score is within 0.01 of the geometric command; a stale-beacon rule falls back to geometry when the newest beacon is old and the intercept is close.

## Results

Locked test on new episode seeds 6000–6029 that were never used for training, tuning or diagnostics: 15 group paths × 4 delivery regimes × 3 noise levels, start offsets of 3 m and 9 m, 10 independent training initializations. Reunion rate (%) at +3 m / +9 m start offset:

| Condition | KF-CV | IMM | **PergaRallyNet** | Gain vs KF-CV (pp) |
|---|---|---|---|---|
| Ideal | 98.69 / 97.89 | 98.63 / 97.65 | **98.95 / 98.62** | +0.27 / +0.74 |
| Beacon delay | 96.98 / 95.78 | 97.28 / 95.41 | **97.47 / 96.78** | +0.49 / +1.01 |
| Outliers | 92.67 / 93.33 | 89.70 / 90.74 | **95.30 / 96.36** | +2.64 / +3.03 |
| Burst loss (Gilbert–Elliott) | 93.85 / 84.30 | 92.22 / 83.11 | **94.30 / 86.30** | +0.45 / +2.01 |
| Odometry drift 50 % | 94.80 / 91.28 | 95.15 / 90.87 | **95.54 / 92.69** | +0.75 / +1.41 |
| All factors combined | 64.59 / 55.85 | 59.70 / 55.56 | **67.77 / 61.54** | +3.18 / +5.69 |

- PergaRallyNet beats KF-CV, IMM, proportional navigation and the geometric baseline in all 12 cells. Against KF-CV the gain is significant in 11 of 12 cells after Holm correction (paired two-level bootstrap, 10k draws), and the rover rejoins **0.7–2.1 s faster** in every cell.
- Removing the NIS gate (learned forecaster always on) is worse in all 12 cells, so the gate is needed.
- Depth matters when the network has to estimate the group state itself. With the Kalman-state inputs, 4- or 16-layer versions reach similar reunion rates (the 4-layer one is about 0.4 s slower). Without the Kalman inputs, the 4-layer version falls behind the 64-layer one in every cell (up to −1.4 pp, 0.5–0.6 s slower). The GRU at layer 32 is optional: a 64-layer network without it performs the same.
- **Other neural networks.** Two learned baselines were trained on the same data and mismatch factors (3 initializations each): an end-to-end 2-layer LSTM policy (hidden 64) on the same 20 features, and KalmanNet (a GRU-learned Kalman gain on the constant-velocity model) driving the same intercept + pure-pursuit tracker. PergaRallyNet beats the LSTM in 12/12 cells (11 significant, 1.5–2.6 s faster) and KalmanNet in 12/12 cells (all significant, 0.9–3.2 s faster). Neither baseline beats KF-CV: KalmanNet forecasts about 38 % better than KF-CV but still rejoins less often, because a better forecast alone does not fix the command.
- In **MuJoCo physics** (wheel friction, torque-limited servos, caster wheel, encoder and gyro only; no retraining) the model still beats KF-CV in 9 of 10 cells and IMM in 10 of 10.

- **Kalman filter that rejects suspicious beacons.** A stronger classical baseline discards any beacon whose NIS exceeds the same 9.21 threshold and restarts the filter after two rejections in a row (restart mode and measurement noise chosen on validation seeds). PergaRallyNet is better in 11 of 12 cells (8 significant) and ties in the hardest cell (all factors, +9 m: −0.24 pp, 95 % CI [−3.36, +2.55]). A post-hoc check without the circle path shows that the two are close under ideal, delay and burst-loss conditions; PergaRallyNet keeps a clear lead under outliers and odometry drift.

### Servo-steered (Ackermann) car

The target robot steers its two front wheels with a servo instead of turning in place. The same trained weights (no retraining) were run on a kinematic bicycle model with a 0.30 m wheelbase, a 30° steering limit and a 200 °/s servo. The policies still output two wheel speeds; they are read as a (speed, turn-rate) request, projected onto what the car can do, and the geometric command plans forward, reverse or reverse-then-forward manoeuvres. The low-level controller turns (v, ω) into a steering angle.

- On the locked test (3 initializations, 5,400 episodes per cell) PergaRallyNet has a higher reunion rate than all six baselines (two-mark geometry, PN, KF-CV, IMM, LSTM, KalmanNet, all on the same car) in 12 of 12 cells. Significant after Holm correction: 12/12 against geometry, PN, LSTM and KalmanNet, 8/12 against KF-CV and 6/12 against IMM.
- Its reunion rate stays within −0.14 to +0.81 pp of the differential-drive robot.
- Four other car sizes (wheelbase 0.25/0.35 m, steering limit 25/35°) give nearly the same results. The one unstable cell is all factors at +3 m against KF-CV, where the difference is close to zero.
- Against the beacon-rejecting Kalman filter on the car: better in 11 of 12 cells (6 significant), tie at all factors +9 m (0.00 pp).

<p align="center">
  <img src="docs/figures/pergarallynet-gains-en.png" width="820" alt="Reunion-rate gain over KF-CV">
</p>

Full numbers: [`perga64/runs/final-10init/summary.txt`](perga64/runs/final-10init/summary.txt) (locked test), [`perga64/runs/nn-baselines/summary.txt`](perga64/runs/nn-baselines/summary.txt) (LSTM and KalmanNet), [`perga64/runs/ablation-arch/`](perga64/runs/ablation-arch/) (depth and GRU ablations) [`perga64/runs/mujoco-test/summary.txt`](perga64/runs/mujoco-test/summary.txt) (MuJoCo), [`perga64/runs/kf-reject/summary.txt`](perga64/runs/kf-reject/summary.txt) (beacon-rejecting Kalman filter, both vehicles) and [`perga64/runs/ackermann-test/L30-S30/summary.txt`](perga64/runs/ackermann-test/L30-S30/summary.txt) (servo car; other car sizes in sibling folders). The locked protocol, including code hashes, is in [`protocol.json`](perga64/runs/final-10init/protocol.json).

## Simulation videos: 16 group-motion cases

Each case is one MuJoCo physics episode of PergaRallyNet with burst beacon loss, 0.25 m beacon noise and outliers, starting 9 m behind the group. The left side of each clip is the 3D scene, the right side shows the data flowing through the network: inputs, layer activations, selector scores, the intercept forecast and the beacon stream.

<p align="center">
  <img src="docs/media/16-cases-grid.gif" width="900" alt="All 16 MuJoCo cases">
  <br><em>All 16 cases side by side (3× speed). Grid video: <a href="docs/media/16-cases-grid.mp4">16-cases-grid.mp4</a></em>
</p>

| # | Case | Video | # | Case | Video |
|---|---|---|---|---|---|
| 1 | Straight | [mp4](docs/media/cases/01-straight.mp4) | 9 | U-turn | [mp4](docs/media/cases/09-u_turn.mp4) |
| 2 | Circle | [mp4](docs/media/cases/02-circle.mp4) | 10 | Zigzag | [mp4](docs/media/cases/10-zigzag.mp4) |
| 3 | S-curve | [mp4](docs/media/cases/03-s_curve.mp4) | 11 | Stop and go | [mp4](docs/media/cases/11-stop_go.mp4) |
| 4 | 45° turn | [mp4](docs/media/cases/04-turn_45.mp4) | 12 | Speed burst | [mp4](docs/media/cases/12-speed_burst.mp4) |
| 5 | 90° turn, early | [mp4](docs/media/cases/05-turn_90_early.mp4) | 13 | Figure eight | [mp4](docs/media/cases/13-figure_eight.mp4) |
| 6 | 90° turn, middle | [mp4](docs/media/cases/06-turn_90_mid.mp4) | 14 | Double turn | [mp4](docs/media/cases/14-double_turn.mp4) |
| 7 | 90° turn, late | [mp4](docs/media/cases/07-turn_90_late.mp4) | 15 | Repeated stop and go | [mp4](docs/media/cases/15-repeated_stop_go.mp4) |
| 8 | 135° turn | [mp4](docs/media/cases/08-turn_135.mp4) | 16 | Fast straight\* | [mp4](docs/media/cases/16-fast_straight.mp4) |

\* *Fast straight* is infeasible by design: the group moves at 0.43 m/s while the rover's pursuit speed is 0.47 m/s, so no controller closes a 9 m gap within the 75 s limit. It is shown for completeness and excluded from the quantitative results (15 paths). In these single episodes the rover rejoins in 14 of 16 cases; *stop and go* and *fast straight* time out.

## Repository layout

```
perga64/                      simulator, models, training, baselines and evaluation (Python package)
  simulation.py, footprint.py   differential-drive rover and moving group with intermittent beacons
  realism.py                    mismatch factors: delay, outliers, burst loss, odometry drift
  mujoco_world.py               MuJoCo physics version of the task
  model.py                      the two 64-layer bilateral policies (bridge and control)
  train_kf.py                   imitation + DAgger training against the KF-CV teacher (final policies)
  learned_forecast.py           learned residual forecaster and the NIS-gated predictor
  baselines.py                  velocity, KF-CV, IMM, proportional navigation and oracle baselines
  evaluate_gate.py              0.5 s projected command selector
  evaluate_realism.py           closed-loop evaluation under mismatch factors
  evaluate_mujoco.py            the same evaluation in MuJoCo
  nn_baselines.py               LSTM end-to-end policy and KalmanNet baselines (train + test)
  model_variants.py             depth / GRU / no-Kalman-input variants for the ablations
  kf_reject.py                  Kalman baseline that discards beacons failing the NIS test
  ackermann.py                  servo-steered car: bicycle model, car-aware geometric command and selector
  ackermann_classic.py, ackermann_nn.py   the other baselines on the servo car
  analyze_final.py, analyze_mujoco.py   paired bootstrap analysis
  analyze_nn_baselines.py, analyze_depth_nokf.py   analysis of the network baselines and depth ablation
  analyze_kf_reject.py, analyze_ackermann.py         analysis of the Kalman-rejection and servo-car tests
  test_*.py                     unit tests
  runs/final-10init/            trained weights (10 initializations) and locked-test summary
  runs/mujoco-test/             MuJoCo test summary
  runs/nn-baselines/            LSTM / KalmanNet test summary
  runs/ablation-arch/           architecture ablation summaries
  runs/kf-reject/               beacon-rejecting Kalman filter: protocol, validation choice, summaries
  runs/ackermann-test/          servo-car test: protocol and summaries for five car sizes
video/mujoco-src/             scripts that trace MuJoCo episodes and render the videos
video/topdown-src/            top-down 2D episode renderer
tools/figures/                script for the architecture and gains figures
docs/                         figures and videos used in this README
```

Several modules in `perga64/` (footprint filters, DAgger and geometry-loss studies, stress tests) belong to the development history that led to the final model. They are kept so that each step can be reproduced. Every module starts with a docstring that explains what it does.

## Installation

Python 3.11+ on CPU is enough; no GPU is used anywhere.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest perga64.test_simulation perga64.test_model perga64.test_gate
```

## Reproducing the final model

All commands are run from the repository root. Example for initialization 1 (the paper uses seeds 1–10):

```bash
# 1. Train the bridge and control policies (KF-CV teacher, imitation + DAgger)
python -B -m perga64.train_kf --out runs-new/policy-seed-1 --seed 1 \
    --train-factors ideal delay outliers ge_loss

# 2. Train the learned residual forecaster
python -B -m perga64.learned_forecast --out runs-new/forecaster-seed-1 --seed 1 --residual

# 3. Evaluate on the locked test seeds with the NIS-gated forecaster
export PERGA_FORECASTER=perga64/runs/final-10init/forecaster-seed-1/forecaster.pt
export PERGA_RKF_LEAD=gated PERGA_RKF_FEAT=kf_cv PERGA_GATE_NIS=9.21 PERGA_GATE_GAP_S=1000
python -B -m perga64.evaluate_realism --out runs-new/test --seeds 6000 6030 \
    --factors ideal delay outliers ge_loss drift_50 all --offsets 3 9 \
    --policies velocity_2 kf_cv imm pn oracle --hybrid-seeds \
    --new-models final_1=perga64/runs/final-10init/policy-seed-1

# 4. Paired bootstrap analysis (expects all 10 initializations in --dir)
python -B -m perga64.analyze_final --dir runs-new/test
```

Neural-network baselines (example for initialization 1; the summary uses 1–3):

```bash
python -B -m perga64.nn_baselines train-lstm --seed 1 --out perga64/runs/nn-baselines/lstm-seed-1
python -B -m perga64.nn_baselines train-kalmannet --seed 1 --out perga64/runs/nn-baselines/kalmannet-seed-1
python -B -m perga64.nn_baselines test --root perga64/runs/nn-baselines --inits 1 2 3
python -B -m perga64.analyze_nn_baselines   # expects the final-model test CSVs in perga64/runs/final-10init/test
```

Beacon-rejecting Kalman filter and servo car (the test CSVs are written to `--out`):

```bash
# Kalman filter that rejects beacons with NIS > 9.21 and restarts after 2 rejections
python -B -m perga64.kf_reject tune --out kfrej-validation.json
python -B -m perga64.kf_reject run --out perga64/runs/kf-reject/test/diff --vehicle diff \
    --seeds 6000 6030 --policies kfrej=rej:2:replay:0.002:9.21:0.5
python -B -m perga64.analyze_kf_reject

# Servo car (assumed size: 0.30 m wheelbase, 30 deg steering, 200 deg/s servo), weights unchanged
python -B -m perga64.ackermann --out runs-new/car --seeds 6000 6030
python -B -m perga64.ackermann_classic --out runs-new/car
python -B -m perga64.ackermann_nn --out runs-new/car       # needs LSTM / KalmanNet weights from nn_baselines
python -B -m perga64.analyze_ackermann --dir runs-new/car
```

The exact policy strings and settings used for the reported numbers are in each `protocol.json`.

Replace `evaluate_realism` with `evaluate_mujoco` to run the same test in MuJoCo (set `MUJOCO_GL=egl` on a headless machine). The raw per-episode CSV files of the locked test (about 200 MB) are not stored in the repository; step 3 regenerates them.

## Rendering the videos

```bash
export MUJOCO_GL=egl
python video/mujoco-src/make_all.py           # trace and render the 16 cases (data-flow view)
bash video/mujoco-src/make_all_real.sh        # re-render the traces with the realistic 3D scene
python video/mujoco-src/separation_video.py TRACE.pkl OUT.mp4   # formation / separation / rejoin story
```

The pre-rendered videos in `docs/media/` were made with these scripts and compressed for the repository.
