"""Render validation results from the multi-initialization summary."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

COURSES = {
    "straight": "Straight",
    "circle": "Circle",
    "s_curve": "S curve",
    "turn_45": "45° turn",
    "turn_90_early": "90° at 5.5 s",
    "turn_90_mid": "90° at 7.5 s",
    "turn_90_late": "90° at 9.5 s",
    "turn_135": "135° turn",
    "u_turn": "U-turn",
    "zigzag": "Zigzag",
    "stop_go": "Stop and go",
    "speed_burst": "Speed change",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text(encoding="utf-8"))

    fig, (seeds, courses) = plt.subplots(1, 2, figsize=(9.6, 4.1), layout="constrained")
    for index, item in enumerate(data["per_initialization"]):
        x = index + 1
        bridge = 100 * item["bridge"]["rate"]
        control = 100 * item["control"]["rate"]
        seeds.plot([x, x], [bridge, control], color="#aeb9c6", zorder=1)
        for label, value, color, marker in (
            ("Bridge", bridge, "#176e87", "o"),
            ("Control", control, "#aa512f", "s"),
        ):
            seeds.scatter(x, value, color=color, marker=marker, label=label if index == 0 else None,
                          zorder=2)
    seeds.axhline(100 * data["overall"]["teacher"]["rate"], color="#5c6775",
                  linestyle="--", label="Teacher")
    positions = range(1, len(data["per_initialization"]) + 1)
    seeds.set(xticks=list(positions), xticklabels=[item["seed"] for item in data["per_initialization"]],
              xlabel="Initialization seed", ylabel="Reunion within 75 s (%)",
              title="A. Paired validation runs")
    seeds.legend(loc="lower left", fontsize=8)
    seeds.grid(axis="y", alpha=0.25)

    rates = data["by_course"]
    deltas = [100 * (rates[key]["bridge"]["rate"] - rates[key]["control"]["rate"]) for key in COURSES]
    courses.barh(list(COURSES.values()), deltas,
                 color=["#176e87" if delta >= 0 else "#aa512f" for delta in deltas])
    courses.axvline(0, color="#5c6775", linewidth=0.8)
    courses.invert_yaxis()
    courses.set_xlim(right=max(0.4, max(deltas) + 0.25))
    courses.set(xlabel="Bridge minus control (percentage points)", title="B. Effect by maneuver")
    courses.grid(axis="x", alpha=0.25)
    fig.savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
