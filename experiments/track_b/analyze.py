"""Apply the pre-registered Track B comparison: tokens to the target loss.

    python experiments/track_b/analyze.py \
        --control runs/track_b/control_seed1337 \
        --candidate runs/track_b/candidate_seed1337 \
        --ablation runs/track_b/ablation_seed1337 --out results/track_b

Optionally add ``--ablation-unigram``. Pass several directories per arm for
several seeds. A run's score is the number of predicted tokens consumed (replays
included) at its first scheduled validation with CE <= 3.0081611946225166. The
script refuses to compare runs that differ in data, data schedule, optimizer
settings or evaluation grid, and never interpolates between evaluations.

``--pilot`` is for scaled-down runs: the target becomes the same-seed control's
final CE, the 3B protocol checks are waived, and every output is labelled a pilot.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from runlog import (ARMS, REFERENCE_TOKENS, SHORT_DECAY_START_TOKENS,  # noqa: E402
                    SHORT_TRAIN_TOKENS, TARGET_CE, Run)

REQUIRED_ARMS = ("control", "candidate", "ablation")
PARAMETER_BAND = (131_846_415, 161_145_617)
DATA_KEYS = ("data_fingerprint", "micro_batch", "grad_accum", "seq_len", "tokens_per_step",
             "stage1_steps", "decay_steps", "mix_start_steps", "total_steps", "warmup_steps",
             "lr", "sampled_softmax", "full_softmax_at_decay", "data_mix_patterns", "dtype")
ARGUMENT_KEYS = ("lr", "muon_lr", "muon_momentum", "muon_ns_steps", "weight_decay", "beta1",
                 "beta2", "grad_clip", "eval_interval", "eval_sequences", "attn",
                 "loss_backend", "compile", "compile_mode")
COLORS = {"control": "#2a78d6", "candidate": "#eb6834", "ablation": "#1baf7a",
          "ablation_unigram": "#eda100"}
LABELS = {"control": "control (no feature, 3B plan)", "candidate": "candidate (bigram, short plan)",
          "ablation": "ablation (no feature, short plan)",
          "ablation_unigram": "extra ablation (unigram, short plan)"}
INK, MUTED, GRID, SURFACE, AXIS = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb", "#c3c2b7"


def check_comparable(runs: dict[str, list[Run]], pilot: bool) -> list[str]:
    problems = []
    reference = runs["control"][0]
    seeds = {arm: sorted(run.seed for run in group) for arm, group in runs.items()}
    if len({tuple(value) for value in seeds.values()}) != 1:
        problems.append(f"arms use different seeds: {seeds}")
    short_plans = set()
    for arm, group in runs.items():
        mode, short = ARMS[arm]
        if len(set(seeds[arm])) != len(seeds[arm]):
            problems.append(f"{arm}: the same seed appears twice")
        for run in group:
            name = f"{arm} ({run.path.name})"
            if arm == "candidate":
                valid_vr = run.value_residual and run.mode == "off"
                valid_bi = (not run.value_residual) and run.mode == "bigram"
                if not (valid_vr or valid_bi):
                    problems.append(
                        f"{name}: candidate must use value_residual (ngram_mode=off) "
                        f"or bigram (value_residual=False), got value_residual={run.value_residual}, "
                        f"ngram_mode={run.mode}"
                    )
            else:
                if run.mode != mode:
                    problems.append(f"{name}: ngram_mode={run.mode}, expected {mode}")
                if run.value_residual:
                    problems.append(f"{name}: value_residual must be False for {arm}")
            for key in DATA_KEYS:
                if run.schedule.get(key) != reference.schedule.get(key):
                    problems.append(f"{name}: data schedule differs in {key}")
            for key in ARGUMENT_KEYS:
                if run.args.get(key) != reference.args.get(key):
                    problems.append(f"{name}: argument differs: {key}")
            if not pilot and run.args.get("target_loss") != TARGET_CE:
                problems.append(f"{name}: target save policy differs (target_loss="
                                f"{run.args.get('target_loss')})")
            if short:
                short_plans.add((run.train_steps, run.decay_start_step))
                if run.train_steps >= run.schedule["total_steps"]:
                    problems.append(f"{name}: expected a plan shorter than the data schedule")
            elif (run.train_steps, run.decay_start_step) != (
                    run.schedule["total_steps"], run.schedule["stage1_steps"]):
                problems.append(f"{name}: the control must follow the reference LR plan")
            target = target_for(runs, run, pilot)
            if not run.observations:
                problems.append(f"{name}: no validation yet")
            elif not run.complete and (target is None or run.crossing(target) is None):
                problems.append(f"{name}: unfinished (step {run.step}/{run.train_steps}) and "
                                "the target is not crossed, so 'not reached' cannot be claimed")
            if pilot:
                continue
            if run.args.get("eval_sequences") != 128 or run.schedule.get("seq_len") != 2048 \
                    or run.args.get("eval_interval") != 250:
                problems.append(f"{name}: validation protocol is not 128 x 2048 every 250 updates")
            tps = run.tokens_per_step
            expected = ((SHORT_TRAIN_TOKENS, SHORT_DECAY_START_TOKENS) if short
                        else (REFERENCE_TOKENS, None))
            if run.train_steps * tps != expected[0]:
                problems.append(f"{name}: planned tokens {run.train_steps * tps:,} differ from the "
                                f"pre-registered {expected[0]:,}")
            if expected[1] is not None and run.decay_start_step * tps != expected[1]:
                problems.append(f"{name}: cooldown start differs from the pre-registered plan")
            if not PARAMETER_BAND[0] <= (run.parameters or 0) <= PARAMETER_BAND[1]:
                problems.append(f"{name}: parameters {run.parameters} outside the band")
    if len(short_plans) > 1:
        problems.append(f"short-plan arms use different plans: {sorted(short_plans)}")
    if len({(r.value_residual, r.mode) for r in runs["candidate"]}) > 1:
        problems.append("candidate seeds use different mechanisms")
    if {r.parameters for r in runs["ablation"]} != {r.parameters for r in runs["control"]}:
        problems.append("the ablation must have the control's parameter count")
    if "ablation_unigram" in runs and (
            {r.parameters for r in runs["ablation_unigram"]}
            != {r.parameters for r in runs["candidate"]}):
        problems.append("the unigram ablation must have the candidate's parameter count")
    return problems


def target_for(runs: dict[str, list[Run]], run: Run, pilot: bool) -> float | None:
    """The fixed course target, or the same-seed control's final CE in a pilot."""
    if not pilot:
        return TARGET_CE
    control = next((r for r in runs["control"] if r.seed == run.seed), None)
    final = control.final() if control else None
    return None if final is None else final["loss"]


def decide(candidate: int | None, control: int | None, ablation: int | None,
           cap: int) -> tuple[str, str]:
    """The decision table fixed before any result. Arguments are tokens to target."""
    if candidate is None:
        return ("not_reached", "The candidate never met the target at a scheduled validation: "
                "the hypothesis is not supported.")
    if candidate >= cap or (control is not None and candidate >= control):
        return ("reached_not_earlier", "The candidate met the target, but not with fewer tokens "
                "than the control and the 3B cap: the hypothesis is not supported.")
    if ablation is not None and ablation <= candidate:
        return ("earlier_without_the_feature", "The candidate is earlier than the control, but the "
                "same short plan without the feature met the target at least as early: the "
                "gain is not shown to come from the feature.")
    return ("supported", "The candidate met the target with fewer tokens than the control, and "
            "the same short plan without the feature did not get there as early.")


def style(axis, title: str, ylabel: str) -> None:
    axis.set_facecolor(SURFACE)
    axis.set_title(title, color=INK, fontsize=10, loc="left")
    axis.set_ylabel(ylabel, color=MUTED, fontsize=9)
    axis.grid(color=GRID, linewidth=0.8)
    axis.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)


def plot(runs: dict[str, list[Run]], out: Path, pilot: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reference = runs["control"][0]
    scale, unit = (1e6, "millions") if pilot else (1e9, "billions")
    tag = "PILOT (scaled-down model, not a Track B result)" if pilot else "Track B"
    tps = reference.tokens_per_step
    total = reference.train_steps * tps / scale

    labels = dict(LABELS)
    if runs["candidate"][0].value_residual:
        labels["candidate"] = "candidate (value_residual, short plan)"
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), layout="constrained")
    figure.set_facecolor(SURFACE)
    for axis, title, start in ((axes[0], "All evaluations", 0.0),
                               (axes[1], "Late training and the target", 0.6 * total)):
        visible = []
        for arm, group in runs.items():
            for position, run in enumerate(group):
                points = sorted(run.validation.values(), key=lambda r: r["step"])
                x = [(r["step"] * tps) / scale for r in points]
                y = [r["loss"] for r in points]
                axis.plot(x, y, color=COLORS[arm], linewidth=2,
                          label=labels[arm] if position == 0 else None)
                visible += [value for token, value in zip(x, y) if token >= start]
                target = target_for(runs, run, pilot)
                crossing = None if target is None else run.crossing(target)
                if crossing:
                    axis.plot(crossing["schedule_tokens"] / scale, crossing["loss"], "o",
                              markersize=8, color=COLORS[arm], markeredgecolor=SURFACE,
                              markeredgewidth=2, zorder=5)
        targets = {target_for(runs, run, pilot) for run in runs["control"]} - {None}
        for target in targets:
            axis.axhline(target, color=INK, linewidth=1, linestyle="--",
                         label="target (control's final CE)" if pilot else f"target {TARGET_CE:.6f}")
            visible.append(target)
        style(axis, title, "Full-vocabulary next-token CE (nats)")
        axis.set_xlabel(f"Scheduled training tokens ({unit})", color=MUTED, fontsize=9)
        if start:
            axis.set_xlim(start, total * 1.01)
            pad = 0.05 * (max(visible) - min(visible) or 1)
            axis.set_ylim(min(visible) - pad, max(visible) + pad)
        marks = [(reference.decay_start_step, "control cooldown"),
                 (runs["candidate"][0].decay_start_step, "short-plan cooldown")]
        if not pilot:
            marks += [(reference.schedule["mix_start_steps"], "data mix"),
                      (reference.schedule["stage1_steps"] + 1e-9, "data 50/25/25")]
        for step, label in marks:
            position = step * tps / scale
            axis.axvline(position, color=AXIS, linewidth=1, linestyle=":")
            if position >= start:
                axis.text(position, 0.98, f" {label}", rotation=90, va="top", fontsize=7,
                          color=MUTED, transform=axis.get_xaxis_transform())
    axes[0].legend(fontsize=8, frameon=False, labelcolor=INK)
    figure.suptitle(f"{tag}: validation loss versus tokens (dots = first target crossing)",
                    color=INK, fontsize=11)
    figure.savefig(out / "validation_ce.png", dpi=160)
    plt.close(figure)

    # Candidate and ablation share one LR plan, so equal-token differences are fair.
    figure, axis = plt.subplots(figsize=(9, 4.2), layout="constrained")
    figure.set_facecolor(SURFACE)
    by_seed = {run.seed: run for run in runs["ablation"]}
    axis.axhline(0, color=COLORS["ablation"], linewidth=1.5, label=LABELS["ablation"])
    for arm in ("candidate", "ablation_unigram"):
        for position, run in enumerate(runs.get(arm, [])):
            base = by_seed[run.seed]
            steps = sorted(set(run.validation) & set(base.validation))
            x = [s * tps / scale for s in steps]
            y = [run.validation[s]["loss"] - base.validation[s]["loss"] for s in steps]
            axis.plot(x, y, color=COLORS[arm], linewidth=2,
                      label=f"{arm.replace('_', ' ')} − ablation" if position == 0 else None)
            axis.annotate(f"{y[-1]:+.4f}", (x[-1], y[-1]), xytext=(5, 0),
                          textcoords="offset points", va="center", fontsize=8, color=INK)
    style(axis, f"{tag}: CE difference at equal tokens, same LR plan (below zero is better)",
          "Δ CE (nats)")
    axis.set_xlabel(f"Scheduled training tokens ({unit})", color=MUTED, fontsize=9)
    axis.margins(x=0.1)
    axis.legend(fontsize=8, frameon=False, labelcolor=INK)
    figure.savefig(out / "ce_difference.png", dpi=160)
    plt.close(figure)


def row_for(arm: str, run: Run, target: float) -> dict:
    crossing = run.crossing(target)
    best, final = run.best(), run.final()
    preceding = crossing["preceding"] if crossing else None
    return {
        "arm": arm, "seed": run.seed, "parameters": run.parameters,
        "planned_tokens": run.planned_tokens,
        "cooldown_start_tokens": run.decay_start_step * run.tokens_per_step,
        "target": target, "target_reached": crossing is not None,
        "tokens_to_target": crossing["consumed_tokens"] if crossing else None,
        "step_at_target": crossing["step"] if crossing else None,
        "ce_at_target": crossing["loss"] if crossing else None,
        "hours_to_target": crossing["seconds"] / 3600 if crossing else None,
        "preceding_tokens": preceding["consumed_tokens"] if preceding else None,
        "preceding_ce": preceding["loss"] if preceding else None,
        "best_ce": best["loss"], "best_ce_tokens": best["consumed_tokens"],
        "final_ce": final["loss"] if final else None,
        "consumed_tokens": run.consumed_tokens, "replayed_tokens": run.replayed_tokens,
        "complete": run.complete, "wall_hours": run.seconds / 3600,
        "median_tokens_per_second": run.tokens_per_second(),
        "peak_allocated_gib": run.peak_gib(),
        "peak_reserved_gib": run.peak_gib("peak_reserved_gib"),
        "run_directory": run.path.name,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for arm in ARMS:
        parser.add_argument(f"--{arm.replace('_', '-')}", type=Path, nargs="+",
                            required=arm in REQUIRED_ARMS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args(argv)
    runs = {arm: sorted((Run(path) for path in getattr(args, arm)), key=lambda run: run.seed)
            for arm in ARMS if getattr(args, arm)}
    problems = check_comparable(runs, args.pilot)
    if problems:
        print("The runs are not comparable:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        sys.exit(1)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = [row_for(arm, run, target_for(runs, run, args.pilot))
            for arm, group in runs.items() for run in group]
    by_key = {(row["arm"], row["seed"]): row for row in rows}
    verdicts = []
    for run in runs["control"]:
        control, candidate, ablation = (by_key[(arm, run.seed)] for arm in REQUIRED_ARMS)
        # A scaled-down control defines the pilot cap; the course cap is 3B.
        cap = control["planned_tokens"] if args.pilot else REFERENCE_TOKENS
        control_tokens = control["tokens_to_target"]
        verdict, explanation = decide(candidate["tokens_to_target"], control_tokens,
                                      ablation["tokens_to_target"], cap)
        grid = int(run.args.get("eval_interval", 250)) * run.tokens_per_step
        saved = None
        if candidate["tokens_to_target"] is not None:
            saved = (control_tokens if control_tokens is not None else cap) \
                - candidate["tokens_to_target"]
        verdicts.append({"seed": run.seed, "verdict": verdict, "explanation": explanation,
                         "tokens_saved_vs_control_or_cap": saved,
                         "evaluation_grid_tokens": grid})
    names = {v["verdict"] for v in verdicts}
    overall = verdicts[0]["verdict"] if len(names) == 1 else "mixed_across_seeds"
    strength = ("preliminary: a single seed" if len(verdicts) == 1
                else f"{len(verdicts)} seeds; see each seed")
    summary = {"kind": "pilot" if args.pilot else "track_b", "overall_verdict": overall,
               "strength": strength, "verdicts": verdicts, "runs": rows}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with (args.out / "validation_curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "seed", "step", "scheduled_tokens", "consumed_tokens",
                         "validation_ce"])
        for arm, group in runs.items():
            for run in group:
                for point in run.observations:
                    writer.writerow([arm, run.seed, point["step"], point["schedule_tokens"],
                                     point["consumed_tokens"], point["loss"]])

    def number(value, pattern="{:,}"):
        return "—" if value is None else pattern.format(value)

    title = ("PILOT results — scaled-down model on CPU, NOT a Track B result"
             if args.pilot else "Track B results")
    target_text = ("the same-seed control's final CE (pilot analogue)" if args.pilot
                   else f"CE ≤ {TARGET_CE}")
    lines = [f"# {title}", "", f"Target: {target_text}.", "", "## Tokens to target", "",
             "| Arm | Seed | Parameters | Planned tokens | Reached? | Tokens to target | "
             "CE there | Preceding evaluation (tokens / CE) | Best CE | Final CE |",
             "|---|---:|---:|---:|---|---:|---:|---|---:|---:|"]
    for r in rows:
        previous = ("—" if r["preceding_ce"] is None
                    else f"{r['preceding_tokens']:,} / {r['preceding_ce']:.6f}")
        lines.append(
            f"| {r['arm']} | {r['seed']} | {r['parameters']:,} | {r['planned_tokens']:,} | "
            f"{'yes' if r['target_reached'] else 'NOT REACHED'} | "
            f"{number(r['tokens_to_target'])} | {number(r['ce_at_target'], '{:.6f}')} | "
            f"{previous} | {r['best_ce']:.6f} | {number(r['final_ce'], '{:.6f}')} |")
    lines += ["", "## Cost", "",
              "| Arm | Seed | Consumed tokens | Replayed | Hours to target | Total training hours | "
              "tok/s (median) | Peak GiB |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['arm']} | {r['seed']} | {r['consumed_tokens']:,} | {r['replayed_tokens']:,} | "
            f"{number(r['hours_to_target'], '{:.2f}')} | {r['wall_hours']:.2f} | "
            f"{number(r['median_tokens_per_second'], '{:,.0f}')} | "
            f"{number(r['peak_allocated_gib'], '{:.2f}')} |")
    lines += ["", "## Verdict", ""]
    for v in verdicts:
        saved = ("" if v["tokens_saved_vs_control_or_cap"] is None else
                 f" Tokens saved against the control (or the cap if the control did not reach "
                 f"it): {v['tokens_saved_vs_control_or_cap']:,}; one evaluation interval is "
                 f"{v['evaluation_grid_tokens']:,}.")
        lines.append(f"- seed {v['seed']}: **{v['verdict']}**. {v['explanation']}{saved}")
    lines += [f"- overall: **{overall}** ({strength}).", "",
              "Scores use only scheduled evaluations (no interpolation) and count replayed "
              "tokens. A saving of one evaluation interval is at the resolution limit of the "
              "measurement."]
    if not args.pilot:
        lines.append("The historical target was set on different training slices; the fresh "
                     "control is the matched comparison.")
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(runs, args.out, args.pilot)
    sys.path.insert(0, str(ROOT))
    from loss_plots import save_loss_plots  # per-run training objective by candidate count
    for group in runs.values():
        for run in group:
            save_loss_plots(run.path)
    print("\n".join(lines))
    return summary


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
