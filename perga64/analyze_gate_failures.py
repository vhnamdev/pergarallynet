"""Replay validation episodes on which the frozen gate and teacher disagree."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import torch

from .evaluate_gate import LEGACY_TEACHER_MARGIN_M, load_models, rollout
from .splits import SPLITS
from .summarize_stress_runs import load_episodes
from .train_footprint import write_csv

VARIANTS = {
    "original": {},
    "zero_teacher_margin": {"teacher_margin_m": 0.0},
    "teacher_near_waypoint": {"near_target_teacher_m": 1.0},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    metadata = json.loads((args.gate / "summary.json").read_text(encoding="utf-8"))
    if metadata["evaluation_seeds"] != list(SPLITS["val"]):
        parser.error("expected locked validation seeds")
    gate_settings = {
        "teacher_margin_m": metadata.get("teacher_margin_m", LEGACY_TEACHER_MARGIN_M),
        "filter_footprints": metadata.get("smooth_footprints", False),
        "filter_network_inputs": metadata.get("smooth_network_inputs", False),
        "stale_close_teacher": metadata.get("stale_close_teacher", False),
    }
    teacher = load_episodes(args.teacher, ("constant_acceleration",))["constant_acceleration"]
    if {key[-1] for key in teacher} != set(SPLITS["val"]):
        parser.error("teacher rows must use only validation")
    results = []
    for seed in metadata["model_seeds"]:
        models = load_models(args.runs / f"seed-{seed}")
        gated = load_episodes(args.gate / f"seed-{seed}" / "validation.csv", ("gate",))["gate"]
        if set(gated) != set(teacher):
            raise ValueError("teacher and gate scenarios differ")
        disagreement = [key for key, outcome in gated.items() if outcome[0] != teacher[key][0]]
        manifest = [{"course": course, "channel": channel, "noise_std_m": noise, "seed": episode_seed}
                    for course, channel, noise, episode_seed in disagreement]
        for name, options in VARIANTS.items():
            rows = rollout(models, manifest, batch_size=144, **(gate_settings | options))
            for key, row in zip(disagreement, rows, strict=True):
                if name == "original" and (row["reunited"], row["seconds"]) != gated[key]:
                    raise RuntimeError(f"original rollout differed at checkpoint {seed}, case {key}")
                results.append({"variant": name, "model_seed": seed, "teacher_success": teacher[key][0],
                                **row})
        print(f"Diagnosed checkpoint pair {seed}: {len(disagreement)} paired disagreements", flush=True)

    variants = {}
    for name in VARIANTS:
        rows = [row for row in results if row["variant"] == name]
        teacher_wins = [row for row in rows if row["teacher_success"]]
        gate_wins = [row for row in rows if not row["teacher_success"]]
        variants[name] = {
            "original_teacher_only_total": len(teacher_wins),
            "original_teacher_only_now_caught": sum(row["reunited"] for row in teacher_wins),
            "original_gate_only_total": len(gate_wins),
            "original_gate_only_still_caught": sum(row["reunited"] for row in gate_wins),
            "mean_capped_seconds": mean(row["seconds"] for row in rows),
            "teacher_command_share": sum(row["teacher_steps"] for row in rows) / sum(row["steps"] for row in rows),
        }
    misses = [row for row in results if row["variant"] == "original" and not row["reunited"]]
    summary = {
        "scope": "selected validation disagreements only",
        "evaluation_seeds": list(SPLITS["val"]),
        "variants": variants,
        "original_misses": {
            "episodes": len(misses),
            "median_closest_m": median(row["closest_m"] for row in misses),
            "within_0_6_m": sum(row["closest_m"] <= 0.6 for row in misses),
            "within_0_75_m": sum(row["closest_m"] <= 0.75 for row in misses),
            "within_1_m": sum(row["closest_m"] <= 1.0 for row in misses),
        },
    }
    args.out.mkdir(parents=True)
    write_csv(args.out / "episodes.csv", results)
    rendered = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
