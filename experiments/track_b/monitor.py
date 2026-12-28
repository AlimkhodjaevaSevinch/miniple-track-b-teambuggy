"""Watch training runs and keep a human-readable progress document up to date.

    python experiments/track_b/monitor.py runs/track_b/control_seed1337 \
        runs/track_b/candidate_seed1337 runs/track_b/ablation_seed1337 \
        --out runs/track_b/PROGRESS.md --watch --interval 600

``PROGRESS.md`` is rewritten with the current state; ``PROGRESS_history.md`` gains
one line for every new validation point and for a target crossing. Read-only with
respect to the runs.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runlog import TARGET_CE, Run  # noqa: E402

STALE_SECONDS = 30 * 60


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def describe(run: Run, ablation: Run | None, target: float) -> tuple[list, list[str]]:
    """Return one table row and the warnings for one run."""
    warnings = []
    status_file = run.path / "status"
    status = status_file.read_text(encoding="utf-8").strip() if status_file.is_file() else "-"
    if run.complete:
        status = "complete"
    elif status.startswith("failed"):
        warnings.append(f"{run.path.name}: launcher reports `{status}`; read train.log")
    elif time.time() - run.last_time > STALE_SECONDS:
        minutes = (time.time() - run.last_time) / 60
        warnings.append(f"{run.path.name}: no new record for {minutes:.0f} minutes")
    ce = tokens = gap = versus = "-"
    if run.validation:
        step = max(run.validation)
        latest = run.validation[step]
        ce, tokens = f"{latest['loss']:.4f}", f"{latest['tokens'] / 1e9:.3f}B"
        gap = f"{latest['loss'] - target:+.4f}"
        # Only runs with the same LR plan are comparable at equal tokens.
        if (ablation is not None and ablation.path != run.path and step in ablation.validation
                and ablation.train_steps == run.train_steps):
            if ablation.schedule.get("data_fingerprint") == run.schedule.get("data_fingerprint"):
                versus = f"{latest['loss'] - ablation.validation[step]['loss']:+.4f}"
            else:
                warnings.append(f"{run.path.name}: data differs from the ablation")
    crossing = run.crossing(target)
    reached = "-"
    if crossing:
        reached = f"YES at {crossing['consumed_tokens']:,}"
        checkpoint = run.path / "target_reached.pt"
        if run.args.get("target_loss") is not None and not checkpoint.exists():
            warnings.append(f"{run.path.name}: target crossed but {checkpoint.name} is missing here")
    elif run.complete:
        reached = "NOT REACHED"
    if any(not math.isfinite(r["loss"]) for r in run.train.values()):
        warnings.append(f"{run.path.name}: non-finite training loss")
    speed = run.tokens_per_second(last=20)
    remaining = (run.train_steps - run.step) * run.tokens_per_step
    eta = "-" if run.complete or not speed else f"{remaining / speed / 3600:.1f} h"
    train_loss = "-"
    if run.train:
        last = run.train[max(run.train)]
        train_loss = f"{last['loss']:.4f} (P={last.get('candidate_max', 0):,})"
    row = [run.path.name, run.mode, f"{run.planned_tokens / 1e9:.3f}B", status,
           f"{run.step:,}/{run.train_steps:,} ({100 * run.step / run.train_steps:.1f}%)",
           train_loss, ce, tokens, gap, reached, versus,
           "-" if not speed else f"{speed:,.0f}", eta]
    return row, warnings


def snapshot(directories: list[Path], out: Path, seen: set[str], target: float) -> bool:
    """Write the document once; return True when every run is complete."""
    runs, waiting = [], []
    for directory in directories:
        try:
            runs.append(Run(directory))
        except (FileNotFoundError, ValueError) as exc:
            waiting.append(f"{directory.name}: not started ({exc})")
    # The ablation is the run without the feature that stops before the data schedule does.
    ablations = {run.seed: run for run in runs
                 if run.mode == "off" and run.train_steps < run.schedule["total_steps"]}
    header = ["Run", "n-gram", "Plan", "Status", "Step", "Train loss", "Val CE", "At tokens",
              "CE − target", "Target reached", "Δ ablation", "tok/s", "Training ETA"]
    lines = ["# Training progress (Track B)", "", f"Updated: {now()}",
             f"Target: validation CE ≤ {target}", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    warnings, new_lines = [], []
    for run in runs:
        row, found = describe(run, ablations.get(run.seed), target)
        lines.append("| " + " | ".join(row) + " |")
        warnings += found
        for step in sorted(run.validation):
            key = f"{run.path.name} step {step}"
            if key not in seen:
                seen.add(key)
                record = run.validation[step]
                new_lines.append(f"- {now()} — {key}: tokens {record['tokens']:,}, "
                                 f"validation CE {record['loss']:.6f}")
        crossing = run.crossing(target)
        key = f"{run.path.name} TARGET"
        if crossing and key not in seen:
            seen.add(key)
            new_lines.append(f"- {now()} — {key}: first reached at step {crossing['step']}, "
                             f"consumed tokens {crossing['consumed_tokens']:,}, "
                             f"CE {crossing['loss']:.6f}")
    lines += ["", "\"CE − target\" ≤ 0 at a scheduled evaluation means the target is met. "
              "Δ ablation compares runs with the same LR plan (negative is better). The score is "
              "the first crossing, not the final value. The ETA excludes validation and "
              "checkpoint time."]
    if waiting:
        lines += ["", "## Waiting"] + [f"- {item}" for item in waiting]
    lines += ["", "## Warnings"] + ([f"- {item}" for item in warnings] or ["- none"])
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, out)
    if new_lines:
        journal = out.with_name(out.stem + "_history.md")
        if not journal.exists():
            journal.write_text("# Validation history (one line per new point)\n\n", encoding="utf-8")
        with journal.open("a", encoding="utf-8") as stream:
            stream.write("\n".join(new_lines) + "\n")
    return bool(runs) and not waiting and all(run.complete for run in runs)


def previously_seen(out: Path) -> set[str]:
    journal = out.with_name(out.stem + "_history.md")
    if not journal.is_file():
        return set()
    seen = set()
    for line in journal.read_text(encoding="utf-8").splitlines():
        if " — " in line:
            seen.add(line.split(" — ", 1)[1].split(": ", 1)[0])
    return seen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs/PROGRESS.md"))
    parser.add_argument("--target", type=float, default=TARGET_CE)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=600)
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be positive")
    seen = previously_seen(args.out)
    while True:
        finished = snapshot(args.runs, args.out, seen, args.target)
        print(f"{now()} wrote {args.out}", flush=True)
        if not args.watch or finished:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
