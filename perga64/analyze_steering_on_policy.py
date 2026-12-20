"""Read saved checkpoints and score the teacher's action on each policy's own state."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

import torch
from .analyze_steering import COURSES, HARD_TURN_MPS, POLICIES, audit as audit_demonstrations
from .evaluate_intercept import forecast, lead_target
from .footprint import reference
from .model import BilateralPolicy
from .simulation import MAX_WHEEL_SPEED_MPS, WheelCommand, advance_pose
from .splits import SPLITS
from .train_stress import dataset_plan, encode_history, record, world_from_row

@torch.inference_mode()
def audit(model, rows, totals):
    worlds = [world_from_row(row) for row in rows]
    active = list(range(len(worlds)))
    state = None
    prior = {i: () for i in active}
    predictions = {}
    while active:
        observations = [worlds[i].observe() for i in active]
        features = torch.tensor([[encode_history(worlds[i], obs.fresh)] for i, obs in zip(active, observations)])
        outputs, state = model(features, state)
        retained = []
        for slot, (i, obs, command) in enumerate(zip(active, observations, outputs[:, 0].tolist())):
            world = worlds[i]
            predicted = WheelCommand(*(v * MAX_WHEEL_SPEED_MPS for v in command))
            if world.tick % 5 == 0:
                history = tuple(world.cache)[-3:]
                if history != prior[i]:
                    prior[i] = history
                    predictions[i] = forecast(history, "constant_acceleration") if history else None
                if predictions.get(i) is not None:
                    target = world.relative_target(lead_target(world, predictions[i]))
                    obs = replace(obs, target=target)
                teacher = advance_pose(world.pose, reference(obs))[1]
                teacher_f, teacher_s = (teacher.left_mps + teacher.right_mps) / 2, (teacher.right_mps - teacher.left_mps) / 2
                model_f, model_s = (predicted.left_mps + predicted.right_mps) / 2, (predicted.right_mps - predicted.left_mps) / 2
                groups = ["all"]
                if world.tick < 100:
                    groups.append("first_10s")
                if 2 * abs(teacher_s) >= HARD_TURN_MPS:
                    groups.append("strong_turn")
                if world.distance_m <= 1.25:
                    groups.append("within_1_25m")
                for group in groups:
                    values = totals[group]
                    values[0] += 1
                    values[1] += (model_f-teacher_f)**2
                    values[2] += (model_s-teacher_s)**2
                    values[3] += int(model_s * teacher_s <= 0)
                    values[4] += model_f-teacher_f
            world.step(predicted)
            if not world.done:
                retained.append(slot)
        if len(retained) < len(active):
            state = state.reshape(1, len(active), 2, -1)[:, retained].flatten(1, 2)
            active = [active[slot] for slot in retained]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    torch.set_num_threads(2)
    config = json.loads((args.runs / "summary.json").read_text(encoding="utf-8"))
    if config["validation_seeds"] != list(SPLITS["val"]):
        parser.error("requires the locked validation split")

    rows = [row for row in dataset_plan("val", len(SPLITS["val"]), config["setup"]["data_seed"])
            if row["course"] in COURSES and row["channel"] == "bursts"]
    demonstrations = [record(row) for row in rows]
    totals = {name: defaultdict(lambda: [0, 0.0, 0.0, 0, 0.0]) for name in POLICIES}
    offline = {name: defaultdict(list) for name in POLICIES}
    for entry in config["per_initialization"]:
        for policy in POLICIES:
            path = args.runs / f"seed-{entry['seed']}" / f"{policy}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = BilateralPolicy(bridge=checkpoint["bridge"], feature_count=checkpoint["feature_count"])
            model.load_state_dict(checkpoint["model_state"])
            model.eval()
            audit(model, rows, totals[policy])
            for group, values in audit_demonstrations(model, demonstrations, stride=5).items():
                offline[policy][group].append(values["turn_mse_m2_s2"])
        print("Audited", entry["seed"], flush=True)

    online = {
        name: {key: {"samples": a, "forward_mse_m2_s2": b/a, "turn_mse_m2_s2": c/a,
                     "forward_bias_mps": e/a,
                     "opposite_or_zero_fraction": d/a if key == "strong_turn" else None}
               for key, (a,b,c,d,e) in items.items()} for name, items in totals.items()
    }
    result = {
        "courses": COURSES, "channel": "bursts", "episodes_per_initialization": len(rows),
        "evaluation_seeds": list(SPLITS["val"]), "sample_interval_seconds": 0.5,
        "teacher_trajectory_turn_mse_m2_s2": {
            name: {group: mean(values) for group, values in groups.items()}
            for name, groups in offline.items()
        },
        "on_policy": online,
    }
    rendered = json.dumps(result, indent=2)
    args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
