"""Draw the shared-forecast controller comparison from the saved coverage summary."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

LABELS = {
    "straight": "Straight",
    "circle": "Circle",
    "s_curve": "S-curve",
    "turn_45": "45° turn",
    "turn_90_early": "90° turn, early",
    "turn_90_mid": "90° turn, middle",
    "turn_90_late": "90° turn, late",
    "turn_135": "135° turn",
    "u_turn": "U-turn",
    "zigzag": "Zigzag",
    "stop_go": "Stop-and-go",
    "speed_burst": "Speed change",
    "figure_eight": "Figure eight",
    "double_turn": "Two turns in quick succession",
    "repeated_stop_go": "Repeated stops and restarts",
    "fast_straight": "Fast straight motion †",
}
OFFSET_STYLES = (("3", -0.14, "#0369a1", "o"), ("9", 0.14, "#b8400d", "s"))


def draw(directory: Path) -> None:
    results = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    courses = results["courses"]
    y = range(len(courses))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 8.5), sharey=True)
    fig.subplots_adjust(left=0.26, right=0.965, top=0.83, bottom=0.155, wspace=0.25)

    panels = (
        ("gate_minus_geometry_s", -1, "Time saved by the gate",
         "Seconds saved (geometry − gate)", "Geometry faster", "Gate faster"),
        ("gate_minus_geometry_pp", 1, "Extra reunions with the gate",
         "Change in reunion rate (percentage points)", "Geometry catches more", "Gate catches more"),
    )
    for axis, (field, sign, title, label, left_label, right_label) in zip(axes, panels, strict=True):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e2e8f0", lw=0.65)
        axis.axvline(0, color="#64748b", lw=1)
        axis.set_title(title, loc="left", pad=29, weight="bold", fontsize=12)
        axis.set_xlabel(label, fontsize=10)
        axis.text(0, 1.012, left_label, transform=axis.transAxes,
                  color="#475569", fontsize=9, va="bottom")
        axis.text(1, 1.012, right_label, transform=axis.transAxes,
                  color="#0f5c48", fontsize=9, va="bottom", ha="right")
        for offset, shift, color, marker in OFFSET_STYLES:
            data = results["by_offset"][offset]
            effects = [sign * data["groups"][f"course/{course}"][field] for course in courses]
            median_range = data["initial_range_m"]["median"]
            axis.scatter(effects, [index + shift for index in y], color=color, marker=marker,
                         s=28, zorder=3, label=f"{median_range:.2f} m median start distance (+{offset} m)")
        lower, upper = axis.get_xlim()
        axis.axvspan(0, upper, color="#e8f5ef", zorder=0)
        axis.set_xlim(lower, upper)
        axis.spines[["right", "top"]].set_visible(False)
        axis.tick_params(labelsize=9)
        axis.set_ylim(len(courses) - 0.45, -0.55)
    axes[0].set_yticks(list(y), [LABELS[course] for course in courses])

    fig.text(0.03, 0.968, "When does the neural gate help a robot rejoin its group?",
             fontsize=16, weight="bold", va="top")
    fig.text(0.03, 0.925, "Both controllers use the same two-footprint forecast. "
             "Points to the right favor the gate in both panels.", fontsize=10, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.022, 0.054),
               ncol=2, frameon=False, fontsize=9)
    fig.text(0.03, 0.045, "Time includes timeouts at 75 seconds. Points show subgroup estimates.",
             fontsize=9, color="#475569")
    fig.text(0.03, 0.024, "† Fast straight motion: both controllers timed out in every rollout.",
             fontsize=9, color="#475569")

    fig.savefig(directory / "effects-by-course.png", dpi=220)
    fig.savefig(directory / "effects-by-course.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    draw(parser.parse_args().run)
