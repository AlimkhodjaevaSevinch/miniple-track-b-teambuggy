"""Scaled-down pilot of the Track B comparison (CPU or GPU). NOT a Track B result.

It runs the real ``train.py`` (data mixture, warmup/cooldown, sampled softmax,
Muon, frozen validation, target saving) with a 6-layer, width-128 MiniPLE on a
small prefix of a genuinely prepared corpus. Only the model size and the token
budgets are scaled down. The pilot target is the same-seed control's final CE.

    python experiments/track_b/pilot.py --data-dir data/local_smoke_36m --out runs/pilot

Its purpose is to exercise the whole pipeline and to look for gross failures; the
plan registered in submission/PROPOSAL.md is not tuned to its numbers.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import make_subset  # noqa: E402
from runlog import ARMS, Run  # noqa: E402

MICRO_BATCH, SEQ_LEN, GRAD_ACCUM = 32, 256, 1
STEP = MICRO_BATCH * SEQ_LEN * GRAD_ACCUM  # 8,192 tokens per update
# Data schedule: the reference proportions (mixture at 50%, 50/25/25 at 70%).
MIX_STEPS, STAGE1_STEPS, DECAY_STEPS = 300, 420, 180
# Short plan: 90% of the updates with the same 70/30 split, as in the 3B design.
SHORT_TRAIN_STEPS, SHORT_DECAY_START = 540, 378
EVAL_INTERVAL, EVAL_SEQUENCES, WARMUP_STEPS = 30, 128, 12
# About 8.3M parameters; the bigram table adds ~6% (the full model gains 5.8%).
NGRAM_BUCKETS, NGRAM_DIM = 32_768, 16


def _resolve_device_dtype(device_spec: str, dtype_spec: str) -> tuple[str, str]:
    import torch

    if device_spec == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_spec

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


def run_arm(arm: str, data: Path, out: Path, seed: int, target: float | None,
            threads: int, device_spec: str = "auto", dtype_spec: str = "auto",
            attn: str = "sdpa", loss_backend: str = "chunked",
            steps_mult: int = 1) -> None:
    """Child process: shrink the model, then hand over to the unmodified main()."""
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

    train.MiniPLEConfig = PilotConfig
    train.check_parameter_band = lambda parameters: None  # scaled-down model
    torch.set_num_threads(threads)
    device, dtype = _resolve_device_dtype(device_spec, dtype_spec)
    mix_steps = MIX_STEPS * steps_mult
    stage1_steps = STAGE1_STEPS * steps_mult
    decay_steps = DECAY_STEPS * steps_mult
    short_train_steps = SHORT_TRAIN_STEPS * steps_mult
    short_decay_start = SHORT_DECAY_START * steps_mult
    eval_interval = EVAL_INTERVAL * steps_mult
    warmup_steps = WARMUP_STEPS * steps_mult
    mode, short = ARMS[arm]
    arguments = [
        "train.py", "--data-dir", str(data), "--out-dir", str(out), "--device", device,
        "--dtype", dtype, "--attn", attn, "--loss-backend", loss_backend,
        "--micro-batch", str(MICRO_BATCH), "--seq-len", str(SEQ_LEN),
        "--grad-accum", str(GRAD_ACCUM), "--mix-start-tokens", str(mix_steps * STEP),
        "--stage1-tokens", str(stage1_steps * STEP), "--decay-tokens", str(decay_steps * STEP),
        "--warmup-tokens", str(warmup_steps * STEP),
        # Four times the course peak rates, for a small model and batch; same in all arms.
        "--lr", "2.4e-3", "--muon-lr", "3.2e-3",
        "--eval-interval", str(eval_interval), "--eval-sequences", str(EVAL_SEQUENCES),
        "--log-interval", "10", "--save-interval", "0", "--seed", str(seed),
        "--ngram-mode", mode, "--ngram-buckets", str(NGRAM_BUCKETS),
        "--ngram-dim", str(NGRAM_DIM),
    ]
    if short:
        arguments += ["--train-tokens", str(short_train_steps * STEP),
                      "--lr-decay-start-tokens", str(short_decay_start * STEP)]
    if target is not None:
        arguments += ["--target-loss", repr(target)]
    sys.argv = arguments
    train.main()


def set_aside(out: Path) -> Path:
    """Rename an interrupted attempt so it is kept, never overwritten or reused."""
    number = 1
    while (target := out.with_name(f"{out.name}_interrupted{number}")).exists():
        number += 1
    out.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/pilot")
    parser.add_argument("--seed", type=int, nargs="+", default=[1337])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--attn", choices=["sdpa", "auto", "flash"], default="sdpa")
    parser.add_argument("--loss-backend", choices=["chunked", "auto", "torch", "liger"],
                        default="chunked")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS),
                        default=["control", "candidate", "ablation", "ablation_unigram"])
    parser.add_argument("--steps-mult", type=int, default=1)
    parser.add_argument("--arm", choices=list(ARMS), help=argparse.SUPPRESS)
    parser.add_argument("--target", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.steps_mult < 1:
        parser.error("--steps-mult must be >= 1")
    if args.arm:  # child process
        run_arm(
            args.arm, args.data_dir, args.out, args.seed[0], args.target, args.threads,
            device_spec=args.device, dtype_spec=args.dtype, attn=args.attn,
            loss_backend=args.loss_backend, steps_mult=args.steps_mult,
        )
        return

    arms = list(dict.fromkeys(args.arms))
    if "control" in arms:
        arms = ["control"] + [arm for arm in arms if arm != "control"]

    data = args.out / (f"data_m{args.steps_mult}" if args.steps_mult > 1 else "data")
    if not (data / "metadata.json").exists():
        make_subset.main([
            "--source", str(args.data_dir), "--out", str(data),
            "--mix-steps", str(MIX_STEPS * args.steps_mult),
            "--stage1-steps", str(STAGE1_STEPS * args.steps_mult),
            "--decay-steps", str(DECAY_STEPS * args.steps_mult),
            "--micro-batch", str(MICRO_BATCH), "--seq-len", str(SEQ_LEN),
            "--grad-accum", str(GRAD_ACCUM)])
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": str(args.threads)}
    for seed in args.seed:
        target = None
        for arm in arms:
            out = args.out / f"{arm}_seed{seed}"
            if (out / "metrics.jsonl").exists() and not Run(out).complete:
                kept = set_aside(out)
                print(f"{out.name}: unfinished earlier attempt kept as {kept.name}", flush=True)
            if (out / "metrics.jsonl").exists():
                print(f"{out.name}: already complete, not repeated", flush=True)
            else:
                out.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--arm", arm,
                           "--data-dir", str(data), "--out", str(out), "--seed", str(seed),
                           "--threads", str(args.threads), "--device", args.device,
                           "--dtype", args.dtype, "--attn", args.attn,
                           "--loss-backend", args.loss_backend,
                           "--steps-mult", str(args.steps_mult)]
                if target is not None:
                    command += ["--target", repr(target)]
                start = time.perf_counter()
                print(f"{out.name}: started {time.strftime('%H:%M:%S')}", flush=True)
                with (out / "train.log").open("w", encoding="utf-8") as log:
                    result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                            stderr=subprocess.STDOUT)
                if result.returncode:
                    sys.exit((out / "train.log").read_text(encoding="utf-8")[-4000:])
                print(f"{out.name}: finished in {(time.perf_counter() - start) / 60:.1f} min",
                      flush=True)
            if arm == "control":
                target = Run(out).final()["loss"]
                print(f"pilot target for seed {seed} (control final CE): {target:.6f}", flush=True)
            if not args.keep_checkpoints:
                for checkpoint in out.glob("*.pt"):
                    checkpoint.unlink()
    print("pilot runs complete; analyze with experiments/track_b/analyze.py --pilot", flush=True)


if __name__ == "__main__":
    main()
