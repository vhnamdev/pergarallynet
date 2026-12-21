"""Trace one PergaRallyNet episode in the MuJoCo world, recording everything the video shows.

Usage (PYTHONPATH=<swarm_neurons>):
  python3 trace_mujoco.py COURSE CHANNEL NOISE SEED OFFSET FACTOR INIT OUT.pkl
Records per tick: true/estimated rover pose, group position, MuJoCo body poses, beacon events,
footprint cache (world frame), intercept target, gate alarm, the three candidate commands, their
scores, the chosen source, the 20 input features per branch, and per-layer activations of the
bridge policy (64 layers x 2 branches x 16 channels) plus the control policy's GRU state.
"""

import os
import pickle
import sys
from math import cos, sin
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

B = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
R = B / "perga64/runs/final-10init"
course, channel, noise, seed, offset, factor, init, out = sys.argv[1:9]
noise, seed, offset, init = float(noise), int(seed), int(offset), int(init)
os.environ.update(PERGA_FORECASTER=str(R / f"forecaster-seed-{init}/forecaster.pt"), PERGA_RKF_LEAD="gated",
                  PERGA_RKF_FEAT="kf_cv", PERGA_GATE_NIS="9.21", PERGA_GATE_GAP_S="1000")

from perga64 import evaluate_gate as gate, evaluate_realism as er, mujoco_world as mw  # noqa: E402
from perga64.simulation import DT  # noqa: E402

torch.set_num_threads(1)
log = {"t": [], "true": [], "est": [], "group": [], "group_heading": [], "cache": [], "target": [],
       "alarm": [], "cands": [], "scores": [], "source": [], "allow": [], "x": [], "act": [], "gru_c": [],
       "distance": []}
W = []


class RecWorld(mw.MujocoWorld):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        W.append(self)


def make_world(row, off, fac):
    from perga64 import baselines
    from perga64.realism import FACTORS
    return RecWorld(baselines.scenario(row, off), FACTORS[fac], row["seed"] * 31 + off)


def to_world(w, x, y):
    o = w.scenario.initial_pose
    c, s = cos(o.heading_rad), sin(o.heading_rad)
    return o.x_m + c * x - s * y, o.y_m + s * x + c * y


ACT = {}


def traced_forward(model, name):
    def fwd(features, state=None):
        enc = torch.tanh(model.input_layer(features)); acts = [enc]
        for layer in model.before_memory:
            enc = enc + 0.15 * torch.nn.functional.silu(layer(enc)); acts.append(enc)
        b, st, sides, width = enc.shape
        mi = model.memory_input(enc).transpose(1, 2).reshape(b * sides, st, width)
        rem, nxt = model.memory(mi, state)
        dec = rem.reshape(b, sides, st, width).transpose(1, 2); acts.append(dec)
        for layer in model.after_memory:
            dec = dec + 0.15 * torch.nn.functional.silu(layer(dec)); acts.append(dec)
        outp = torch.tanh(model.readout(dec)).squeeze(-1)
        ACT[name] = (torch.stack([a[0, 0] for a in acts]).numpy(), outp[0, 0].numpy(), nxt.reshape(2, -1).numpy(),
                     features[0, 0].numpy())
        return outp, nxt
    return fwd


orig_load = gate.load_models


def load(d):
    ms = orig_load(d)
    for n, m in ms.items():
        m.forward = traced_forward(m, n)
    return ms


orig_select = gate.select_commands


def select(commands, targets, allow, **kw):
    chosen, choice = orig_select(commands, targets, allow, **kw)
    w = W[0]
    log["t"].append(w.tick * DT)
    P = lambda q: (float(q.x_m), float(q.y_m), float(q.heading_rad)); log["true"].append(P(w.true_pose)); log["est"].append(P(w.est_pose))
    log["group"].append(w.scenario.group_position(w.tick)); log["group_heading"].append(getattr(w, "_group_heading", 0.0))
    log["cache"].append([(m.tick, *to_world(w, m.x_m, m.y_m)) for m in w.cache])
    f, l = targets[0]; p = w.est_pose
    log["target"].append((p.x_m + f * cos(p.heading_rad) - l * sin(p.heading_rad),
                          p.y_m + f * sin(p.heading_rad) + l * cos(p.heading_rad)) if allow[0] or (f or l) else None)
    trk = getattr(w, "_trk_gated", None)
    log["alarm"].append(bool(trk and trk.filter is not None and trk.filter.alarm()))
    log["cands"].append(np.asarray(commands[0]).copy()); log["scores"].append(gate.score_commands(commands[:1], targets[:1])[0])
    log["source"].append(int(choice[0])); log["allow"].append(bool(allow[0]))
    log["x"].append(ACT["bridge"][3]); log["act"].append(ACT["bridge"][0]); log["gru_c"].append(ACT["control"][2])
    log["distance"].append(w.distance_m)
    return chosen, choice


row = {"course": course, "channel": channel, "noise_std_m": noise, "seed": seed}
with (patch.object(er, "world", make_world), patch.object(gate, "load_models", load),
      patch.object(gate, "select_commands", select)):
    res = er.hybrid_new([row], offset, factor, R / f"policy-seed-{init}", f"final_{init}")
w = W[0]
slots = []
delivered = {s: (a, fac) for a, lst in w.arrivals.items() for s, fac in lst}
for k in range(0, w.tick + 1, 50):
    slots.append({"send": k, "arrive": delivered.get(k, (None,))[0], "outlier": delivered.get(k, (None, 1.0))[1] > 1,
                  "true": w.scenario.group_position(k)})
log["slots"] = slots
log["result"] = res[0]
log["meta"] = dict(course=course, channel=channel, noise=noise, seed=seed, offset=offset, factor=factor, init=init)
pickle.dump(log, open(out, "wb"))
print(res[0]["reunited"], res[0]["seconds"])
