"""Trace and render one MuJoCo video per path (16), then a combined montage.

Case per path: bursts channel, 0.25 m noise, +9 m, outlier factor, init 1; the seed is the first
test seed (6000-6029) whose beacon stream contains at least one outlier and one lost beacon in the
first 40 s, so every video shows both events.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from perga64 import baselines, coverage_scenarios as cs
from perga64.realism import FACTORS, RealisticWorld

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "mujoco")
TR = os.path.join(OUT, "traces"); os.makedirs(TR, exist_ok=True)
env = {**os.environ, "PYTHONPATH": os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "1"}
made = []
for k, path in enumerate(cs.PATHS):
    for seed in range(6000, 6030):
        row = {"course": path.name, "channel": "bursts", "noise_std_m": 0.25, "seed": seed}
        w = RealisticWorld(baselines.scenario(row, 9), FACTORS["outliers"], seed * 31 + 9)
        got = {s: f for a, l in w.arrivals.items() for s, f in l}
        sends = range(0, 401, 50)
        if any(got.get(s, 1) > 1 for s in sends) and any(s not in got for s in sends):
            break
    tr = os.path.join(TR, f"{k + 1:02d}-{path.name}.pkl")
    mp4 = os.path.join(OUT, f"{k + 1:02d}-{path.name}.mp4")
    if not os.path.exists(tr):
        subprocess.run(["python3", os.path.join(HERE, "trace_mujoco.py"), path.name, "bursts", "0.25", str(seed), "9",
                        "outliers", "1", tr], env=env, check=True)
    if not os.path.exists(mp4):
        subprocess.run(["python3", os.path.join(HERE, "render_mujoco.py"), tr, mp4, "--fps", "10", "--stride", "2"],
                       env=env, check=True)
    made.append(mp4); print(path.name, seed, flush=True)
lst = os.path.join(OUT, "list.txt")
open(lst, "w").write("".join(f"file '{os.path.abspath(m)}'\n" for m in made))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                os.path.join(OUT, "all-16-cases.mp4")], check=True)
print("MONTAGE_DONE")
