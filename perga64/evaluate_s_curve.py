"""Compare frozen circle-trained regression against fixed acceleration on a locked split."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from .evaluate_intercept import (
    CONSTANT_ACCELERATION_WEIGHTS,
    forecast_benchmark,
    rollout,
    summarize,
)
from .footprint import BEACON_TICKS, GROUP_SPEED_MPS, S_CURVE_ARC_SECONDS, FootprintScenario
from .simulation import DT, EPISODE_TICKS, REUNION_RADIUS_M
from .splits import SPLITS

MODES = ("constant_acceleration", "learned_linear_3")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-fit", required=True, type=Path)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--path", default="s_curve", choices=("s_curve", "circle"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")

    started = perf_counter()
    artifact = json.loads(args.frozen_fit.read_text(encoding="utf-8"))
    if artifact["fit_seeds"] != list(SPLITS["train"]):
        parser.error("frozen regression must have been fit on the established train split")
    coefficients = artifact["coefficients"]
    weights = tuple(coefficients[name] for name in ("velocity", "midpoint_correction", "curvature"))
    seeds = list(SPLITS[args.split])
    scenarios = [FootprintScenario.from_seed(seed, path=args.path) for seed in seeds]
    results = {mode: [rollout(scenario, mode, weights) for scenario in scenarios] for mode in MODES}
    metrics = {}
    for mode, rows in results.items():
        metrics[mode] = summarize(rows)
        if args.path == "s_curve":
            metrics[mode]["reunited_after_first_turn"] = sum(
                row["reunited"] and row["seconds"] >= S_CURVE_ARC_SECONDS for row in rows
            )

    pairs = list(zip(*(results[mode] for mode in MODES), strict=True))
    summary = {
        "device": "cpu",
        "split": args.split,
        "evaluation_seeds": seeds,
        "frozen_fit": str(args.frozen_fit),
        "baseline_coefficients": CONSTANT_ACCELERATION_WEIGHTS,
        "learned_coefficients": coefficients,
        "path": {"family": args.path, "group_speed_mps": GROUP_SPEED_MPS},
        "beacon_period_seconds": BEACON_TICKS * DT,
        "episode_seconds": EPISODE_TICKS * DT,
        "reunion_radius_m": REUNION_RADIUS_M,
        "rollouts": metrics,
        "forecast_benchmark": forecast_benchmark(scenarios, MODES, weights),
        "paired": {
            "both": sum(a["reunited"] and b["reunited"] for a, b in pairs),
            "baseline_only": sum(a["reunited"] and not b["reunited"] for a, b in pairs),
            "learned_only": sum(b["reunited"] and not a["reunited"] for a, b in pairs),
            "neither": sum(not a["reunited"] and not b["reunited"] for a, b in pairs),
            "mean_capped_seconds_learned_minus_baseline": mean(b["seconds"] - a["seconds"] for a, b in pairs),
        },
        "wall_seconds": round(perf_counter() - started, 3),
    }

    if args.path == "s_curve":
        summary["path"].update(
            first_reversal_seconds=S_CURVE_ARC_SECONDS,
            straight_segment_start_seconds=2 * S_CURVE_ARC_SECONDS,
        )

    args.out.mkdir(parents=True)
    rows = [row for mode in MODES for row in results[mode]]
    with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rendered = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
