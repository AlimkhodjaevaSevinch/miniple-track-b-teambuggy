"""Track B scaled tournament runner comparing 7+ mechanisms on a shared corpus.

Runs the 8.3M scaled MiniPLE via the real ``train.py`` (same data stream,
MuonAdamW, WSD cooldown, frozen validation) and outputs a ranked leaderboard,
CSV validation curves, JSON summary, and PNG plot. NOT a final 3B Track B score.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import make_subset  # noqa: E402
from runlog import Run  # noqa: E402

MICRO_BATCH, SEQ_LEN, GRAD_ACCUM = 32, 256, 1
STEP = MICRO_BATCH * SEQ_LEN * GRAD_ACCUM  # 8,192 tokens per update
MIX_STEPS, STAGE1_STEPS, DECAY_STEPS = 300, 420, 180
SHORT_TRAIN_STEPS, SHORT_DECAY_START = 540, 378
EVAL_INTERVAL, EVAL_SEQUENCES, WARMUP_STEPS = 30, 128, 12
NGRAM_BUCKETS, NGRAM_DIM = 32_768, 16


@dataclass(frozen=True)
class ContenderSpec:
    name: str
    description: str
    short: bool = True
    ngram_mode: str = "off"
    sampled_softmax: str = "pr360"
    lr_decay_shape: str = "linear"
    global_nope: bool = True
    value_residual: bool = False
    mtp_weight: float = 0.0
    lr: str = "2.4e-3"
    muon_lr: str = "3.2e-3"


CONTENDERS: dict[str, ContenderSpec] = {
    "control": ContenderSpec(
        name="control",
        description="Reference 100% plan, stock model (defines pilot target)",
        short=False,
    ),
    "ablation": ContenderSpec(
        name="ablation",
        description="90% short plan, stock model (equal-token baseline)",
    ),
    "danik_bigram": ContenderSpec(
        name="danik_bigram",
        description="Danik causal hashed bigram table",
        ngram_mode="bigram",
    ),
    "ablation_unigram": ContenderSpec(
        name="ablation_unigram",
        description="Capacity control: same table, previous token masked",
        ngram_mode="unigram",
    ),
    "full_softmax": ContenderSpec(
        name="full_softmax",
        description="Disable sampled softmax (--sampled-softmax off), +0 params",
        sampled_softmax="off",
    ),
    "sqrt_cooldown": ContenderSpec(
        name="sqrt_cooldown",
        description="1 - sqrt(t) WSD cooldown + 1.5x muon_lr (4.8e-3), +0 params",
        lr_decay_shape="sqrt",
        muon_lr="4.8e-3",
    ),
    "global_rope": ContenderSpec(
        name="global_rope",
        description="Enable RoPE on global layers 1-2 (--no-global-nope), +0 params",
        global_nope=False,
    ),
    "value_residual": ContenderSpec(
        name="value_residual",
        description="Value residual skip from layer 0 (+5 scalars)",
        value_residual=True,
    ),
    "bigram_trigram": ContenderSpec(
        name="bigram_trigram",
        description="Half bigram + half trigram hash in same table budget",
        ngram_mode="bigram_trigram",
    ),
    "mtp2": ContenderSpec(
        name="mtp2",
        description="Auxiliary t+2 prediction head during training (mtp_weight=0.3)",
        mtp_weight=0.3,
    ),
    "combo_best": ContenderSpec(
        name="combo_best",
        description="Bigram + full_softmax + sqrt_cooldown (1.5x muon) + value_residual",
        ngram_mode="bigram",
        sampled_softmax="off",
        lr_decay_shape="sqrt",
        value_residual=True,
        muon_lr="4.8e-3",
    ),
}

DEFAULT_ORDER = list(CONTENDERS.keys())


def _resolve_device_dtype(device_spec: str, dtype_spec: str) -> tuple[str, str]:
    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if device_spec == "auto" else device_spec
    if device == "cpu":
        dtype = "fp32"
    elif dtype_spec == "auto":
        if device == "cuda":
            dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        elif device == "mps":
            dtype = "fp16"
        else:
            dtype = "fp32"
    else:
        dtype = dtype_spec
    return device, dtype


def run_contender(
    name: str,
    data: Path,
    out: Path,
    seed: int,
    target: float | None,
    threads: int,
    device_spec: str,
    dtype_spec: str,
    attn: str,
    loss_backend: str,
    steps_mult: int,
) -> None:
    import torch
    import train
    from model import MiniPLEConfig

    @dataclass
    class PilotConfig(MiniPLEConfig):
        n_layers: int = 6
        d_model: int = 128
        d_ff: int = 384
        n_heads: int = 4
        n_kv_heads: int = 2
        head_dim: int = 32
        local_window: int = 64
        attention_pattern: str = "GGLLLG"
        ple_dim: int = 16

    spec = CONTENDERS[name]
    train.MiniPLEConfig = PilotConfig
    train.check_parameter_band = lambda parameters: None
    torch.set_num_threads(threads)
    device, dtype = _resolve_device_dtype(device_spec, dtype_spec)

    mix_steps = MIX_STEPS * steps_mult
    stage1_steps = STAGE1_STEPS * steps_mult
    decay_steps = DECAY_STEPS * steps_mult
    short_train = SHORT_TRAIN_STEPS * steps_mult
    short_decay = SHORT_DECAY_START * steps_mult
    eval_interval = EVAL_INTERVAL * steps_mult
    warmup_steps = WARMUP_STEPS * steps_mult

    arguments = [
        "train.py",
        "--data-dir", str(data),
        "--out-dir", str(out),
        "--device", device,
        "--dtype", dtype,
        "--attn", attn,
        "--loss-backend", loss_backend,
        "--micro-batch", str(MICRO_BATCH),
        "--seq-len", str(SEQ_LEN),
        "--grad-accum", str(GRAD_ACCUM),
        "--mix-start-tokens", str(mix_steps * STEP),
        "--stage1-tokens", str(stage1_steps * STEP),
        "--decay-tokens", str(decay_steps * STEP),
        "--warmup-tokens", str(warmup_steps * STEP),
        "--lr", spec.lr,
        "--muon-lr", spec.muon_lr,
        "--lr-decay-shape", spec.lr_decay_shape,
        "--sampled-softmax", spec.sampled_softmax,
        "--global-nope" if spec.global_nope else "--no-global-nope",
        "--mtp-weight", repr(spec.mtp_weight),
        "--eval-interval", str(eval_interval),
        "--eval-sequences", str(EVAL_SEQUENCES),
        "--log-interval", "10",
        "--save-interval", "0",
        "--seed", str(seed),
        "--ngram-mode", spec.ngram_mode,
        "--ngram-buckets", str(NGRAM_BUCKETS),
        "--ngram-dim", str(NGRAM_DIM),
    ]
    if spec.value_residual:
        arguments.append("--value-residual")
    if spec.short:
        arguments += [
            "--train-tokens", str(short_train * STEP),
            "--lr-decay-start-tokens", str(short_decay * STEP),
        ]
    if target is not None:
        arguments += ["--target-loss", repr(target)]
    sys.argv = arguments
    train.main()


def _set_aside(out: Path) -> Path:
    idx = 1
    while (backup := out.with_name(f"{out.name}_interrupted{idx}")).exists():
        idx += 1
    out.rename(backup)
    return backup


def _write_leaderboard(
    contenders: list[str],
    runs_dir: Path,
    results_dir: Path,
    seed: int,
    steps_mult: int,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, Run] = {}
    for name in contenders:
        run_path = runs_dir / f"{name}_seed{seed}"
        if (run_path / "metrics.jsonl").is_file():
            loaded[name] = Run(run_path)

    target_ce = loaded["control"].final()["loss"] if "control" in loaded and loaded["control"].final() else None
    ablation_final = (
        loaded["ablation"].final()["loss"]
        if "ablation" in loaded and loaded["ablation"].final() else None
    )
    danik_final = (
        loaded["danik_bigram"].final()["loss"]
        if "danik_bigram" in loaded and loaded["danik_bigram"].final() else None
    )

    rows = []
    for name, run in loaded.items():
        final = run.final()
        final_ce = final["loss"] if final else None
        crossing = run.crossing(target_ce) if target_ce is not None else None
        delta_abl = (final_ce - ablation_final) if (final_ce is not None and ablation_final is not None) else None
        delta_danik = (final_ce - danik_final) if (final_ce is not None and danik_final is not None) else None
        rows.append({
            "name": name,
            "parameters": run.parameters,
            "planned_tokens": run.planned_tokens,
            "target_ce": target_ce,
            "target_reached": crossing is not None,
            "tokens_to_target": crossing["consumed_tokens"] if crossing else None,
            "best_ce": run.best()["loss"] if run.best() else None,
            "final_ce": final_ce,
            "delta_vs_ablation": delta_abl,
            "delta_vs_danik_bigram": delta_danik,
            "median_tok_s": run.tokens_per_second(),
            "peak_allocated_gib": run.peak_gib("peak_allocated_gib"),
            "wall_minutes": run.seconds / 60.0,
            "description": CONTENDERS[name].description,
        })

    rows.sort(
        key=lambda r: (
            0 if r["target_reached"] else 1,
            r["tokens_to_target"] if r["tokens_to_target"] is not None else float("inf"),
            r["final_ce"] if r["final_ce"] is not None else float("inf"),
        )
    )

    (results_dir / "leaderboard.json").write_text(
        json.dumps({"seed": seed, "steps_mult": steps_mult, "target_ce": target_ce, "rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    with (results_dir / "validation_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["contender", "seed", "step", "scheduled_tokens", "consumed_tokens", "validation_ce"])
        for name, run in loaded.items():
            for pt in run.observations:
                writer.writerow([name, run.seed, pt["step"], pt["schedule_tokens"], pt["consumed_tokens"], pt["loss"]])

    def fmt(val, pattern="{:,}"):
        return "—" if val is None else pattern.format(val)

    lines = [
        f"# Track B Tournament Leaderboard (8.3M scaled, steps_mult={steps_mult}, seed={seed})",
        "",
        f"Target CE (control final): **{fmt(target_ce, '{:.6f}')}**. Negative Δ CE is better.",
        "",
        "| Rank | Contender | Params | Reached? | Tokens to target | Final CE | Δ vs ablation | Δ vs danik_bigram | tok/s | Peak GiB | Idea |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, r in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | `{r['name']}` | {fmt(r['parameters'])} | "
            f"{'yes' if r['target_reached'] else 'no'} | {fmt(r['tokens_to_target'])} | "
            f"{fmt(r['final_ce'], '{:.5f}')} | {fmt(r['delta_vs_ablation'], '{:+.5f}')} | "
            f"{fmt(r['delta_vs_danik_bigram'], '{:+.5f}')} | {fmt(r['median_tok_s'], '{:,.0f}')} | "
            f"{fmt(r['peak_allocated_gib'], '{:.2f}')} | {r['description']} |"
        )
    md_text = "\n".join(lines) + "\n"
    (results_dir / "leaderboard.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10.5, 5.5), layout="constrained")
        for r in rows:
            run = loaded[r["name"]]
            if not run.observations:
                continue
            xs = [pt["consumed_tokens"] / 1e6 for pt in run.observations]
            ys = [pt["loss"] for pt in run.observations]
            lw = 2.4 if r["name"] in {"control", "ablation", "danik_bigram", "combo_best"} else 1.5
            ls = "--" if r["name"] in {"control", "ablation"} else "-"
            ax.plot(xs, ys, linewidth=lw, linestyle=ls, label=f"{r['name']} ({ys[-1]:.4f})")
        if target_ce is not None:
            ax.axhline(target_ce, color="#222222", linestyle=":", linewidth=1.2, label=f"target={target_ce:.4f}")
        ax.set_xlabel("Consumed training tokens (M)")
        ax.set_ylabel("Frozen validation CE (nats)")
        ax.set_title(f"Track B Tournament (8.3M scaled, steps_mult={steps_mult}, seed={seed})")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, ncol=2, frameon=False)
        fig.savefig(results_dir / "tournament_curves.png", dpi=160)
        plt.close(fig)
    except Exception as exc:
        print(f"Warning: could not render tournament_curves.png: {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/tournament")
    parser.add_argument("--results-out", type=Path, default=ROOT / "results/tournament")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps-mult", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--attn", choices=["sdpa", "auto", "flash"], default="sdpa")
    parser.add_argument("--loss-backend", choices=["chunked", "auto", "torch", "liger"], default="chunked")
    parser.add_argument("--contenders", nargs="+", choices=DEFAULT_ORDER, default=DEFAULT_ORDER)
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--contender", choices=DEFAULT_ORDER, help=argparse.SUPPRESS)
    parser.add_argument("--target", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.steps_mult < 1:
        parser.error("--steps-mult must be >= 1")
    if args.contender:
        run_contender(
            args.contender, args.data_dir, args.out, args.seed, args.target,
            args.threads, args.device, args.dtype, args.attn, args.loss_backend,
            args.steps_mult,
        )
        return

    contenders = list(dict.fromkeys(args.contenders))
    if "control" in contenders:
        contenders = ["control"] + [c for c in contenders if c != "control"]

    subset_dir = args.out / f"data_m{args.steps_mult}"
    if not (subset_dir / "metadata.json").exists():
        make_subset.main([
            "--source", str(args.data_dir), "--out", str(subset_dir),
            "--mix-steps", str(MIX_STEPS * args.steps_mult),
            "--stage1-steps", str(STAGE1_STEPS * args.steps_mult),
            "--decay-steps", str(DECAY_STEPS * args.steps_mult),
            "--micro-batch", str(MICRO_BATCH), "--seq-len", str(SEQ_LEN),
            "--grad-accum", str(GRAD_ACCUM),
        ])

    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": str(args.threads),
    }
    target = None
    for name in contenders:
        out = args.out / f"{name}_seed{args.seed}"
        if (out / "metrics.jsonl").exists() and not Run(out).complete:
            kept = _set_aside(out)
            print(f"{out.name}: unfinished attempt kept as {kept.name}", flush=True)
        if (out / "metrics.jsonl").exists():
            print(f"{out.name}: already complete, skipping.", flush=True)
        else:
            out.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--contender", name,
                "--data-dir", str(subset_dir),
                "--out", str(out),
                "--seed", str(args.seed),
                "--threads", str(args.threads),
                "--steps-mult", str(args.steps_mult),
                "--device", args.device,
                "--dtype", args.dtype,
                "--attn", args.attn,
                "--loss-backend", args.loss_backend,
            ]
            if target is not None:
                cmd += ["--target", repr(target)]
            t0 = time.perf_counter()
            print(f"[{name}] started at {time.strftime('%H:%M:%S')} ({CONTENDERS[name].description})", flush=True)
            with (out / "train.log").open("w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode:
                sys.exit((out / "train.log").read_text(encoding="utf-8")[-4000:])
            print(f"[{name}] finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

        if name == "control":
            target = Run(out).final()["loss"]
            print(f"Tournament target (control final CE): {target:.6f}", flush=True)
        if not args.keep_checkpoints:
            for ckpt in out.glob("*.pt"):
                ckpt.unlink()

    _write_leaderboard(contenders, args.out, args.results_out, args.seed, args.steps_mult)


if __name__ == "__main__":
    main()
