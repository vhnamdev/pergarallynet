"""Pair DAgger validation rollouts with the frozen pre-training comparisons."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from .evaluate_gate import HEADING_WEIGHT_M, LEGACY_TEACHER_MARGIN_M, LOOKAHEAD_SECONDS
from .splits import SPLITS
from .summarize_stress_runs import band, load_episodes, summarize

POLICIES = ("bridge", "control", "gate")
SOURCES = ("bridge", "control", "teacher")


def command_counts(path: Path) -> dict[str, int]:
    counts = dict.fromkeys(SOURCES, 0)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["policy"] != "gate":
                continue
            used = [int(row[f"{name}_steps"]) for name in SOURCES]
            if sum(used) != int(row["steps"]):
                raise ValueError(f"{path}: command counts do not match trajectory length")
            for name, steps in zip(SOURCES, used, strict=True):
                counts[name] += steps
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--gate-before", required=True, type=Path)
    parser.add_argument("--teacher", required=True, type=Path)
    args = parser.parse_args()

    frozen = json.loads((args.before / "summary.json").read_text(encoding="utf-8"))
    seeds = [row["seed"] for row in frozen["per_initialization"]]
    val = list(SPLITS["val"])
    gate_config = json.loads((args.gate_before / "summary.json").read_text(encoding="utf-8"))
    gate_settings = {"lookahead_seconds": LOOKAHEAD_SECONDS, "heading_weight_m": HEADING_WEIGHT_M}
    if any(gate_config[key] != value for key, value in gate_settings.items()):
        parser.error("the geometric gate must have the same settings before and after")
    gate_settings["teacher_margin_m"] = gate_config["teacher_margin_m"]
    if gate_config["evaluation_seeds"] != val or gate_config["model_seeds"] != seeds:
        parser.error("geometric gate runs must match the frozen seed sets")
    teacher = load_episodes(args.teacher, ("constant_acceleration",))["constant_acceleration"]
    keys = sorted(teacher)
    if {key[-1] for key in keys} != set(val) or len(keys) != 1728:
        parser.error("expected the locked validation teacher rollout matrix")

    data = {policy: {phase: [] for phase in ("before", "after")} for policy in POLICIES}
    deltas = {policy: [] for policy in POLICIES}
    by_course = defaultdict(lambda: {policy: {"before": [], "after": []} for policy in POLICIES})
    sources = {phase: defaultdict(int) for phase in ("before", "after")}
    per_seed = []
    for seed in seeds:
        run = args.runs / f"seed-{seed}"
        after_path = run / "validation.csv"
        gate_before_path = args.gate_before / f"seed-{seed}" / "validation.csv"
        metadata = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        if metadata["model_seed"] != seed or metadata["validation_seeds"] != val or metadata["device"] != "cpu":
            raise ValueError(f"invalid metadata for seed {seed}")
        if metadata.get("teacher_margin_m", LEGACY_TEACHER_MARGIN_M) != gate_settings["teacher_margin_m"]:
            raise ValueError(f"mismatched gate margin for seed {seed}")
        before = load_episodes(args.before / f"seed-{seed}" / "validation.csv", POLICIES[:2])
        before.update(load_episodes(gate_before_path, ("gate",)))
        after = load_episodes(after_path, POLICIES)
        counts = {}
        for policy in POLICIES:
            if set(before[policy]) != set(keys) or set(after[policy]) != set(keys):
                raise ValueError(f"unpaired validation scenarios in {policy}, seed {seed}")
            effects = defaultdict(list)
            for key in keys:
                old, new = before[policy][key], after[policy][key]
                data[policy]["before"].append(old)
                data[policy]["after"].append(new)
                by_course[key[0]][policy]["before"].append(old)
                by_course[key[0]][policy]["after"].append(new)
                effects[key[-1]].append(100 * (int(new[0]) - int(old[0])))
            deltas[policy].append([mean(effects[episode_seed]) for episode_seed in val])
            counts[policy] = {"before": summarize(list(before[policy].values())),
                              "after": summarize(list(after[policy].values()))}
        for phase, path in (("before", gate_before_path), ("after", after_path)):
            for name, count in command_counts(path).items():
                sources[phase][name] += count
        per_seed.append({"model_seed": seed, "wall_seconds": metadata["wall_seconds"], **counts})

    overall = {
        policy: {"before": summarize(phases["before"]), "after": summarize(phases["after"]),
                 "paired_after_minus_before_pp": mean(map(mean, deltas[policy])),
                 "descriptive_95_interval_pp": band(deltas[policy])}
        for policy, phases in data.items()
    }
    output = {
        "split": "val", "model_seeds": seeds, "validation_seeds": val,
        "gate_settings": gate_settings,
        "teacher": summarize(list(teacher.values())), "overall": overall,
        "gate_source_shares": {phase: {name: n / sum(counts.values()) for name, n in counts.items()}
                               for phase, counts in sources.items()},
        "per_seed": per_seed,
        "by_course": {course: {policy: {phase: summarize(rows) for phase, rows in phases.items()}
                               for policy, phases in group.items()}
                      for course, group in by_course.items()},
    }
    (args.runs / "summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("teacher", "overall", "gate_source_shares")}, indent=2))


if __name__ == "__main__":
    main()
