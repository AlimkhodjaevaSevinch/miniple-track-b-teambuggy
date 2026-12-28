"""Draw the reference and short training plans from the trainer's own functions.

This is a design figure computed from formulas, not a training result.

    python experiments/track_b/plot_schedule.py --out results/design
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runlog import (REFERENCE_TOKENS, SHORT_DECAY_START_TOKENS,  # noqa: E402
                    SHORT_TRAIN_TOKENS)
from sampled_softmax import schedule_transitions  # noqa: E402
from train import wsd_lr  # noqa: E402

TOKENS_PER_STEP = 163_840
VOCAB = 32_768
STAGE1_STEPS = 2_100_000_000 // TOKENS_PER_STEP
MIX_STEPS = 1_500_000_000 // TOKENS_PER_STEP
WARMUP_STEPS = math.ceil(10_000_000 / TOKENS_PER_STEP)
PLANS = {
    "reference": (REFERENCE_TOKENS // TOKENS_PER_STEP, STAGE1_STEPS, "#2a78d6"),
    "short": (SHORT_TRAIN_TOKENS // TOKENS_PER_STEP,
              SHORT_DECAY_START_TOKENS // TOKENS_PER_STEP, "#eb6834"),
}


def describe() -> dict:
    report = {}
    for name, (steps, decay_start, _) in PLANS.items():
        report[name] = {
            "updates": steps, "tokens": steps * TOKENS_PER_STEP,
            "warmup_updates": WARMUP_STEPS, "cooldown_start_update": decay_start,
            "cooldown_start_tokens": decay_start * TOKENS_PER_STEP,
            "cooldown_updates": steps - decay_start,
            "cooldown_fraction": (steps - decay_start) / steps,
            "data_mix_start_update": MIX_STEPS, "data_50_25_25_start_update": STAGE1_STEPS,
            "tokens_in_50_25_25_mixture": max(0, steps - STAGE1_STEPS) * TOKENS_PER_STEP,
            "sampled_softmax": [{"from_update": start, "candidates": p or VOCAB}
                                for start, p in schedule_transitions(
                                    steps, VOCAB, full_start_step=decay_start)],
            "scheduled_evaluations": steps // 250 + (1 if steps % 250 else 0),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results/design")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = describe()
    (args.out / "schedules.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 4.2), layout="constrained")
    figure.set_facecolor("#fcfcfb")
    axis.set_facecolor("#fcfcfb")
    curves = {}
    for name, (steps, decay_start, color) in PLANS.items():
        x = [(step + 1) * TOKENS_PER_STEP / 1e9 for step in range(steps)]
        y = [wsd_lr(step, steps, decay_start, 1.0, WARMUP_STEPS) for step in range(steps)]
        curves[name] = y
        axis.plot(x, y, color=color, linewidth=2,
                  label=f"{name} plan: {steps * TOKENS_PER_STEP / 1e9:.3f}B tokens, cooldown from "
                        f"{decay_start * TOKENS_PER_STEP / 1e9:.3f}B")
    for step, label in ((MIX_STEPS, "data 75/12.5/12.5"), (STAGE1_STEPS, "data 50/25/25")):
        axis.axvline(step * TOKENS_PER_STEP / 1e9, color="#c3c2b7", linewidth=1, linestyle=":")
        axis.text(step * TOKENS_PER_STEP / 1e9, 0.03, f" {label} (all plans)", rotation=90,
                  va="bottom", fontsize=7, color="#898781", transform=axis.get_xaxis_transform())
    axis.set_title("Learning-rate plans (design, computed from wsd_lr) — data boundaries are shared",
                   loc="left", fontsize=10, color="#0b0b0b")
    axis.set_xlabel("Predicted training tokens (billions)", fontsize=9, color="#898781")
    axis.set_ylabel("Fraction of peak learning rate", fontsize=9, color="#898781")
    axis.grid(color="#e1e0d9", linewidth=0.8)
    axis.tick_params(colors="#898781", labelsize=8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#c3c2b7")
    axis.set_ylim(0, 1.18)
    axis.legend(fontsize=8, frameon=False, loc="upper left", labelcolor="#0b0b0b")
    figure.savefig(args.out / "schedules.png", dpi=160)
    plt.close(figure)

    with (args.out / "schedules.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["update", "tokens", "reference_lr_fraction", "short_lr_fraction"])
        for step in range(PLANS["reference"][0]):
            short = curves["short"][step] if step < len(curves["short"]) else ""
            writer.writerow([step + 1, (step + 1) * TOKENS_PER_STEP, curves["reference"][step], short])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
