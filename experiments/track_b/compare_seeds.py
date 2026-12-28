"""Candidate vs ablation, seed by seed: does Value Residual help at every seed?

    python experiments/track_b/compare_seeds.py runs/track_b --seeds 1337 1338

For each seed it reads runs/track_b/{candidate,ablation,control}_seed<SEED>/metrics.jsonl
and reports, at equal scheduled tokens:
  * how many scheduled validations the candidate won (lower CE than the ablation),
  * the final, mean, min and max CE difference (candidate minus ablation; negative = better),
  * if the same-seed control exists: the cost of the shorter plan (ablation - control)
    and the share of it recovered by Value Residual.
Needs only the Python standard library. Writes seed_comparison.md and .json next to --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def validations(run_dir: Path) -> dict[int, float]:
    """Scheduled validation CE by step, last record wins (safe after a resume)."""
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"No metrics.jsonl in {run_dir}")
    points: dict[int, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("event") == "validation":
            points[int(record["step"])] = float(record["loss"])
    return points


def first_train_loss(run_dir: Path) -> float | None:
    for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        if '"event": "train"' in line:
            record = json.loads(line)
            if int(record["step"]) == 1:
                return float(record["loss"])
    return None


def compare(root: Path, seed: int) -> dict:
    cand_dir, abl_dir, ctrl_dir = (root / f"{arm}_seed{seed}"
                                   for arm in ("candidate", "ablation", "control"))
    cand, abl = validations(cand_dir), validations(abl_dir)
    steps = sorted(set(cand) & set(abl))
    if not steps:
        raise ValueError(f"seed {seed}: no common validation steps")
    diffs = [cand[s] - abl[s] for s in steps]
    final_step = steps[-1]
    result = {
        "seed": seed,
        "evaluations": len(steps),
        "candidate_wins": sum(d < 0 for d in diffs),
        "final_step": final_step,
        "candidate_final": cand[final_step],
        "ablation_final": abl[final_step],
        "final_diff": diffs[-1],
        "mean_diff": sum(diffs) / len(diffs),
        "min_diff": min(diffs),
        "max_diff": max(diffs),
        "step1_loss_candidate": first_train_loss(cand_dir),
        "step1_loss_ablation": first_train_loss(abl_dir),
        "control_final": None, "plan_cost": None, "recovered_share": None,
    }
    if (ctrl_dir / "metrics.jsonl").is_file():
        ctrl = validations(ctrl_dir)
        control_final = ctrl[max(ctrl)]
        cost = abl[final_step] - control_final
        result.update(control_final=control_final, plan_cost=cost,
                      recovered_share=(-diffs[-1] / cost) if cost > 0 else None)
    return result


def fmt(value, pattern="{:+.6f}"):
    return "—" if value is None else pattern.format(value)


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="folder that holds the *_seed<SEED> runs")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("results/track_b"))
    args = parser.parse_args(argv)
    rows = [compare(args.root, seed) for seed in args.seeds]

    lines = ["# Value Residual across seeds (candidate minus ablation, equal tokens)", "",
             "| Seed | Wins | Final CE cand / abl | Final diff | Mean diff | Range | "
             "Control final | Plan cost | Recovered |",
             "|---:|---:|---|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {r['candidate_wins']}/{r['evaluations']} | "
            f"{r['candidate_final']:.6f} / {r['ablation_final']:.6f} | {fmt(r['final_diff'])} | "
            f"{fmt(r['mean_diff'])} | {r['min_diff']:+.4f} to {r['max_diff']:+.4f} | "
            f"{fmt(r['control_final'], '{:.6f}')} | {fmt(r['plan_cost'])} | "
            f"{fmt(r['recovered_share'], '{:.1%}')} |")
    lines += ["", "Negative difference = candidate (Value Residual) has the lower loss.",
              "Sanity check: within one seed the step-1 training loss of candidate and "
              "ablation must be identical (lambda = 0 at start)."]
    for r in rows:
        same = r["step1_loss_candidate"] == r["step1_loss_ablation"]
        lines.append(f"- seed {r['seed']}: step-1 loss candidate {r['step1_loss_candidate']}, "
                     f"ablation {r['step1_loss_ablation']} -> {'OK' if same else 'DIFFERENT!'}")
    text = "\n".join(lines) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "seed_comparison.md").write_text(text, encoding="utf-8")
    (args.out / "seed_comparison.json").write_text(json.dumps(rows, indent=2) + "\n",
                                                   encoding="utf-8")
    print(text)
    return rows


if __name__ == "__main__":
    main()
