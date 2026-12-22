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

<p align="center">
  <img src="docs/figures/pergarallynet-gains-en.png" width="820" alt="Reunion-rate gain over KF-CV">
</p>

Full numbers: [`perga64/runs/final-10init/summary.txt`](perga64/runs/final-10init/summary.txt) (locked test), [`perga64/runs/nn-baselines/summary.txt`](perga64/runs/nn-baselines/summary.txt) (LSTM and KalmanNet), [`perga64/runs/ablation-arch/`](perga64/runs/ablation-arch/) (depth and GRU ablations) and [`perga64/runs/mujoco-test/summary.txt`](perga64/runs/mujoco-test/summary.txt) (MuJoCo). The locked protocol, including code hashes, is in [`protocol.json`](perga64/runs/final-10init/protocol.json).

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
  analyze_final.py, analyze_mujoco.py   paired bootstrap analysis
  analyze_nn_baselines.py, analyze_depth_nokf.py   analysis of the network baselines and depth ablation
  test_*.py                     unit tests
  runs/final-10init/            trained weights (10 initializations) and locked-test summary
  runs/mujoco-test/             MuJoCo test summary
  runs/nn-baselines/            LSTM / KalmanNet test summary
  runs/ablation-arch/           architecture ablation summaries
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

Replace `evaluate_realism` with `evaluate_mujoco` to run the same test in MuJoCo (set `MUJOCO_GL=egl` on a headless machine). The raw per-episode CSV files of the locked test (about 200 MB) are not stored in the repository; step 3 regenerates them.

## Two-rover handshake simulation

```bash
python -m perga64.simulate_rejoin_handshake --trace /tmp/perga-handshake.json
```

The simulation runs a moving beacon source and a separated rover on a shared
0.1 s clock. The receiver retries the same request every second for up to five
seconds. The source sends position beacons every five seconds and replies to a
retry with an ACK and its latest sample. The follower starts its controller after
receiving a valid ACK and a fresh beacon, once the simulated operator has enabled
motion.

The command runs clean, first-ACK loss, delayed beacon, duplicate beacon, combined
faults, and total ACK loss cases with the final initialization-1 checkpoints. Use
`--case combined` for the combined case alone. The link is simulated in memory.
The JSON trace records send and receive events, measurement ticks, cache contents,
and applied wheel commands. It uses a straight path and measures catch-up with the
existing simulation reunion radius.

### Four mission rovers and one separated rover

```bash
python -m perga64.simulate_fleet_rejoin --udp-loopback --seed 7 --crash-at 68 \
  --trace /tmp/perga-fleet-failover.json
```

The terminal command starts the simulation. R1--R4 follow the same mission
destination while R5 probes for replies. R5 draws one source from the current
responders using the specified seed. Once selected, that source sends position
updates every 5 s. The other rovers keep following the mission. In this example,
the current source stops responding at tick 68 (6.8 s). After 15 s without a new
measurement, R5 pauses pursuit, repeats discovery, and starts a fresh footprint
cache and policy state for the new source. The trace includes the late packet
from the old session and its rejection. Omit `--crash-at` to run the clean case
or use `--offline ugv-2` to exclude a rover from discovery before the start.

`--udp-loopback` sends each protocol packet through UDP sockets on the host.
Poses and the clock are simulated. Field runs need a shared position frame,
a common time basis, and the hardware pose and control adapters.

### Measure the peer link from the Pi terminals

Put the same `mesh-roster.json` on all five Pis. Replace these example
addresses with the verified IPv4 endpoints on your mesh:

```json
{
  "ugv-1": ["10.42.0.11", 51050],
  "ugv-2": ["10.42.0.12", 51050],
  "ugv-3": ["10.42.0.13", 51050],
  "ugv-4": ["10.42.0.14", 51050],
  "ugv-5": ["10.42.0.15", 51050]
}
```

On each mission rover, run `respond` with its own ID. Run `probe` on R5:

```bash
python -m perga64.mesh_preflight --roster mesh-roster.json respond ugv-1
python -m perga64.mesh_preflight --roster mesh-roster.json probe --rounds 20 \
  --interval 0.5 --max-clock-error-ms "$CLOCK_LIMIT_MS" > mesh-preflight.json
```

The preflight exchanges only probe and offer packets. The output records
reply counts, round-trip delay, and a four-timestamp estimate of each peer's
clock offset relative to R5. The reported clock bound includes uncertainty
from unknown path asymmetry. An optional budget check exits with code 1
when a peer's clock is unmeasured, inconclusive or outside the budget. The
probe measures clocks and leaves their settings alone.
[Four-timestamp equations](https://www.rfc-editor.org/rfc/rfc5905.html#section-8)

### Run the reunion protocol and preview commands between terminals

Stop the preflight listeners before starting the reunion processes because they
use the same UDP ports. Run the source command on each mission rover with its
own ID and pose file. Use the same roster and frame ID on all five hosts:

```bash
python -m perga64.mesh_rejoin --roster mesh-roster.json --frame-id bench-enu \
  --pose /tmp/pose.json --log ugv-1-rejoin.jsonl source ugv-1

python -m perga64.mesh_rejoin --roster mesh-roster.json --frame-id bench-enu \
  --pose /tmp/pose.json --log ugv-5-rejoin.jsonl --duration 75 preview
```

The R5 terminal starts discovery immediately. Mission-rover processes read pose
and exchange packets independently of the mission controller. They reply to
discovery when they have a current pose, and a chosen source streams updates
only while R5 refreshes its selection. The R5 process records wheel-command
previews without sending commands to the autopilot.
If a beacon from the acknowledged source arrives one tick ahead of R5's
control clock, R5 waits until its measurement tick before using it.

The local pose producer should atomically replace the JSON file with a record
containing `frame_id`, `tick`, `x_m`, `y_m`, `heading_rad`, and `yaw_rate_rad_s`.
The tick is the sample's Unix time in tenths of a second
(`time.time_ns() // 100_000_000` in Python). Positions must share the same origin
and axes. Heading and yaw rate are counterclockwise, in radians and radians
per second. Use synchronized clocks. A pose older than 0.5 s, stamped in the
future, or in another frame is not used. The on-board pose producer and the
actuator interface run separately from the reunion protocol.

### Feed the terminal from Pixhawk telemetry

On each Pi, point the pose bridge at a dedicated UDP output of the existing
MAVLink route. Use that rover's autopilot system ID. Use the same surveyed
latitude and longitude origin on all five Pis. The coordinates below are an
example origin.

```bash
python -m pip install pymavlink==2.4.50
python -m perga64.mavlink_pose --mavlink udpin:127.0.0.1:14610 --system-id 5 \
  --latitude 35.0 --longitude 128.0 --output /tmp/pose.json
```

The command prints the generated frame ID. Pass that ID and the same pose
file to `mesh_rejoin` on that Pi. The bridge receives `GLOBAL_POSITION_INT`,
`ATTITUDE`, `GPS_RAW_INT`, and `SYSTEM_TIME`. It uses the fused horizontal
position, converts yaw to the shared east-north frame, and derives the
measurement tick from the autopilot's UTC and boot timestamps. It clears
the usable pose when the fix or clock becomes invalid. A transient mismatch
in position and attitude leaves the last valid pose available only within
the existing freshness limit. It sends
no MAVLink packets and needs an incoming stream already configured.
Verify message availability, pose age, and frame directions on the actual
vehicle before using the output for an experiment.

```bash
python -m perga64.mavlink_pose --mavlink udpin:127.0.0.1:14610 --system-id 5 \
  --latitude 35.0 --longitude 128.0 --check --duration 10
```

Run this check before starting the pose publisher on that UDP endpoint. It
reports the four message counts for the chosen autopilot, samples from
other IDs, and whether the stream produced a fresh pose. A stream can
deliver position and attitude while missing `SYSTEM_TIME`. PX4 v1.17
includes `SYSTEM_TIME` in its Onboard stream profile.
[PX4 MAVLink profiles](https://docs.px4.io/v1.17/en/peripherals/mavlink_peripherals) ·
[PX4 v1.17.0 stream defaults](https://github.com/PX4/PX4-Autopilot/blob/v1.17.0/src/modules/mavlink/mavlink_main.cpp#L1474)

### R5 preview and PX4 SITL

Use a local R5 JSON configuration with `roster`, `pose` and `frame_id`.
Paths are relative to that file. Start one trial from the R5 terminal.
R1--R4 run their source terminals with the same run ID.

```bash
python -m perga64.run_field_r5 --config r5.json --output "$TRIAL_FOLDER" \
  --run-id "$EXPERIMENT_RUN_ID" --method pergarallynet --seed 7
```

Preview is the default and records the run manifest and the R5 terminal
log. Actuation is currently enabled only for simulation. For stock PX4
v1.17.0 SITL, use the registered Speed + Rate rover mode under
[ros2/perga_px4_sitl](ros2/perga_px4_sitl). The built-in differential rover
Offboard velocity path computes its own rover setpoints from a trajectory
setpoint and overwrote the direct wheel-derived commands in Gazebo.
The old adapter is preserved for reproducing that behavior with explicit
`px4.legacy_offboard: true`.
[PX4 v1.17.0 differential Offboard implementation](https://github.com/PX4/PX4-Autopilot/blob/v1.17.0/src/modules/rover_differential/DifferentialDriveModes/DifferentialOffboardMode/DifferentialOffboardMode.cpp#L72)

For the registered mode, build with ROS 2 Jazzy, PX4 `px4_msgs`
(`release/1.17`, verified at `86d8239e962f6939e05c3737784f60c02fa884db`)
and `px4-ros2-interface-lib`
(`release/1.17`, verified at `b6d52ad120f68fbe82c9039f85e52c2a8d868083`).
Source the dependencies' install scripts, then run from the repository:

```bash
colcon build --base-paths ros2 --packages-select perga_px4_sitl
source install/setup.bash
```

Run Gazebo PX4 v1.17.0 `gz_r1_rover` and the uXRCE-DDS Agent in an
isolated ROS domain. Use the simulated R5 namespace and PX4 system ID.
In the R5 JSON, set `px4.sitl_only` to `true` and
`px4.registered_executable` to the absolute path of the built
`registered_rover` binary under `install/perga_px4_sitl/lib/perga_px4_sitl/`.
Add the following values to `px4` using the simulated rover's limits.

| Field | Meaning |
| --- | --- |
| `namespace`, `system_id` | Simulator DDS namespace and PX4 vehicle ID |
| `wheelbase_m` | Virtual differential track width |
| `wheel_limit_mps`, `yaw_limit_rad_s` | Wheel and yaw-rate limits |
| `standoff_m`, `location_margin_m` | Minimum spacing and combined position error margin |
| `source_speed_mps` | Upper bound on beacon source speed |

Arm the simulated rover in Hold, then add `--drive` to the same launcher
command. The adapter requests the registered mode when it has a fresh
nonzero command for the armed rover. Temporary beacon loss gives zero
setpoints while R5 searches for another source. Closing or expiring the
local command feed causes the mode to latch at zero and request Hold once
the measured horizontal speed stays below 0.07 m/s for 0.4 s. The adapter
logs mode requests, actual activation, setpoints, and stream stop in
`ugv-5-px4-setpoints.jsonl`.
[PX4 ROS 2 Control Interface](https://docs.px4.io/v1.17/en/ros2/px4_ros2_control_interface)

On stock PX4 v1.17.0, a hard crash of the registered mode can send the
rover into Return. The [R5 SITL Hold patch and fault tests](ros2/px4_sitl/README.md)
exercise an opt-in Commander fallback for companion process loss and
interruption of the DDS control link.

### Basic four-wheel rover controls with a steering servo

The basic controller assumes a front-steered rover. The Pi sends forward
or reverse speed and a steering angle through PX4's Speed + Steering
interface. Turns command forward motion with a steering angle. PX4
controls the traction motor output and the steering servo separately.
Configure the Ackermann airframe, motor and servo outputs, wheelbase, and
steering limits for the actual vehicle.
[PX4 v1.17 rover setup](https://docs.px4.io/v1.17/en/config_rover/basic_setup)

```bash
python -m perga64.basic_rover left --max-steer-deg 30 --turn-deg 15
```

Use `forward`, `reverse`, `left`, `right`, or `stop` to preview a command.
`--max-steer-deg` must match the active PX4 `RA_MAX_STR_ANG`. For an
isolated SITL pulse use PX4's `gz_rover_ackermann` model. With the simulated
rover armed in Hold:

```bash
python -m perga64.basic_rover forward --max-steer-deg 30 --duration 2.5 \
  --sitl-only --namespace "$R5_DDS_NAMESPACE" --system-id "$R5_SYSTEM_ID" \
  --registered-executable "$R5_REGISTERED_ROVER" --log r5-forward.jsonl
```

Pulses are bounded to five seconds from activation. Ctrl+C closes an active
pulse and the adapter yields to Hold after slowdown. The basic controller
does not arm PX4.

### Run Ackermann rejoining in SITL

Use `gz_rover_ackermann` with the registered PX4 executable and add the
following parameters under `px4` in the R5 launcher JSON.

| Field | Meaning |
| --- | --- |
| `ackermann_wheelbase_m` | Physical distance between the front and rear axles |
| `ackermann_max_steer_deg` | Steering limit that matches the PX4 configuration |
| `ackermann_crawl_mps` | Speed used to turn a differential pivot request into a moving arc |

The existing `wheelbase_m` remains the virtual track width of the trained
differential policy (0.32 m for the current checkpoints). After the existing
pose, beacon and separation checks, the adapter converts the bounded wheel
speeds into forward speed and yaw rate. It then applies
`yaw_rate = speed * tan(steering_angle) / physical_wheelbase`, capping
steering at the configured limit. The minimum radius is
`physical_wheelbase / tan(max_steering_angle)`. An infeasible pivot uses a
bounded crawl. A stop command remains zero. PX4 receives Speed + Steering.
The same launcher still supports the original differential SITL configuration.


### Resume a preloaded waypoint mission after rejoining

Load the same waypoint mission on all five PX4 instances before the
trial. From the R5 Perga terminal, pause its local simulated Pixhawk
while the group continues. Use the same MAVLink endpoint for the two
commands sequentially.

```bash
python -m perga64.mission_handoff hold --sitl-only \
  --link udpin:127.0.0.1:14544 --system-id 5
```

The Hold command waits for the R5 PX4 heartbeat to confirm the mode. It
keeps the mission and connections available. Automatic handoff is opt-in for registered Ackermann SITL. Add
this object to the R5 launcher JSON and use `--drive`:

```json
"mission_handoff": {
  "link": "udpin:127.0.0.1:14544",
  "radius_m": 1.5,
  "dwell_s": 0.5
}
```

Each source terminal also needs `--mission-link` for its own dedicated
onboard MAVLink 2 connection and `--mission-system-id` for its PX4 ID.
For the default five PX4 SITL instances, the onboard UDP receive ports
are 14540–14544. Keep the GCS on its own connection. Install `pymavlink`
for these Python processes. Use the same shared local pose frame for the
five vehicles.

Only the selected source sends mission progress during its beacon lease.
These position samples are used to confirm handoff proximity. The
controller still receives its ordinary position beacons. R5 requires a
fresh matching nonzero PX4 mission ID, the same waypoint count, a
non-backward waypoint and sustained proximity to that source. It closes
the wheel feed, waits for the adapter to release and PX4 to report armed
Hold, sets the active waypoint and verifies it through `MISSION_CURRENT`
before requesting Mission. The handoff ends after the terminal verifies
Mission mode and reads back the current item of the same plan. It reports
`MISSION_RESUMED` with the source, R5's previous item, the active item and
the remaining item count. The count includes the active item. With five
waypoints already stored on R5, resuming at WP4 leaves WP4 and WP5.
Resuming at WP5 leaves one waypoint. The background source only reports
position and mission progress.

The R5 terminal writes `waypoints.json` in the run directory. The
dictionary keys are one-based mission item numbers. Positions come from
R5's stored PX4 mission. The snapshot includes the plan ID, active item
and remaining count. Items bypassed during rejoining are marked
`skipped_on_rejoin`. A waypoint is marked `reached` when the terminal
receives a PX4 arrival report. After handoff, the terminal continues
reading mission telemetry and updating the file. It prints
`MISSION_COMPLETE` when PX4 confirms completion. The final snapshot
shows zero remaining items and stays available after the terminal exits.

The beacon session ends at handoff. Without keepalives, the source lease expires
and beacon transmission stops. Other configurations keep the manual
handoff behavior.
[PX4 v1.17.0 mission selection implementation](https://github.com/PX4/PX4-Autopilot/blob/v1.17.0/src/modules/mavlink/mavlink_mission.cpp#L692)

### Compare the controllers and score one field trial

Give each trial a new run ID and pass it to all five terminal processes
and the PX4 adapter. Choose `preview --method pergarallynet` or
`preview --method kf_cv` on R5. Both use the same source discovery, packet
validation, footprint cache lifetime and command adapter. For a paired
comparison, repeat the route and starting pose, fix the same `--seed`, and
keep the thresholds and command limits equal. Record any change in the
available source rovers. The seed reproduces selection from the same replies.

Copy the R5 log, R1--R4 logs and PX4 adapter log to the analysis machine.
Use the distance and dwell time defined before the trials:

```bash
python -m perga64.score_field_trial \
  --follower-log ugv-5-rejoin.jsonl \
  --mission-logs ugv-{1,2,3,4}-rejoin.jsonl \
  --px4-log ugv-5-px4-setpoints.jsonl \
  --radius-m "$REUNION_RADIUS_M" --dwell-s "$REUNION_DWELL_S" > trial-score.json
```

The score reports discovery and failover times, time to the first nonzero
setpoint in the active PX4 mode, and time to sustained reunion. It estimates separation
using contemporaneous local pose samples from R5 and the active source,
with interpolation only across short gaps. A source change restarts the
dwell timer. The default horizon is 75 s from the terminal trigger.
Runs with missing pose observations or an early stop can be indeterminate.
Without a PX4 adapter log the scorer reports communication and preview
timings only. The reported separation inherits the accuracy of the
logged localization on the two vehicles.

## Rendering the videos

```bash
export MUJOCO_GL=egl
python video/mujoco-src/make_all.py           # trace and render the 16 cases (data-flow view)
bash video/mujoco-src/make_all_real.sh        # re-render the traces with the realistic 3D scene
python video/mujoco-src/separation_video.py TRACE.pkl OUT.mp4   # formation / separation / rejoin story
```

The pre-rendered videos in `docs/media/` were made with these scripts and compressed for the repository.
