import os, sys, json
# Usage (from swarm_neurons/): python3 output/video/topdown-src/trace_episode.py imm 9 404 straight clean 0.25 3505 episode.json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from unittest.mock import patch
import numpy as np, torch
from perga64 import evaluate_kf_gate as kg, evaluate_gate as gate, baselines
from perga64.footprint import FootprintWorld
from perga64.simulation import DT

est, offset, mseed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
row = {"course": sys.argv[4], "channel": sys.argv[5], "noise_std_m": float(sys.argv[6]), "seed": int(sys.argv[7])}
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
log = {"rover": [], "group": [], "source": [], "beacons": [], "target": []}
worlds = []
def mk(r):
    w = FootprintWorld(baselines.scenario(r, offset)); worlds.append(w); return w
orig_select = gate.select_commands
def sel(commands, targets, allow, **kw):
    chosen, choice = orig_select(commands, targets, allow, **kw)
    w = worlds[0]
    sc = w.scenario
    log["rover"].append([w.pose.x_m, w.pose.y_m, w.pose.heading_rad])
    log["group"].append(list(sc.group_position(w.tick)))
    log["source"].append(int(choice[0]))
    if w.last_received_tick == w.tick:
        log["beacons"].append([w.tick, *sc.beacon_position(w.tick)])
    # target in world frame
    t = targets[0]; h = w.pose.heading_rad
    log["target"].append([w.pose.x_m + t[0]*np.cos(h) - t[1]*np.sin(h), w.pose.y_m + t[0]*np.sin(h) + t[1]*np.cos(h), bool(allow[0])])
    return chosen, choice
OUT_JSON = os.path.abspath(sys.argv[8])
import os; os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
class LW(FootprintWorld):
    def __init__(self,*a,**k):
        super().__init__(*a,**k); worlds.append(self)
with patch.object(gate, "select_commands", sel), patch.object(kg, "FootprintWorld", LW):
    res = kg.run(None, offset, mseed, est, rows=[row])
w = worlds[0]
log["rover"].append([w.pose.x_m, w.pose.y_m, w.pose.heading_rad]); log["group"].append(list(w.scenario.group_position(w.tick)))
log["result"] = {k: (v if not isinstance(v, (np.generic,)) else v.item()) for k, v in res[0].items()}
log["outages"] = [[o.start_tick, o.end_tick] for o in w.scenario.channel.outages]
log["row"] = row; log["offset"] = offset; log["model_seed"] = mseed; log["estimator"] = est
json.dump(log, open(OUT_JSON, "w"))
print(log["result"])
