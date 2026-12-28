"""Cross-platform Track B pilot runner for a friend's 16 GB NVIDIA GPU.

Works identically on Windows PowerShell, WSL2, and Linux without flash-attn or
liger-kernel. Runs in stages or all at once via ``--step``:

    python experiments/track_b/run_friend_gpu_pilot.py --step all
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from runlog import Run  # noqa: E402

PILOT_STAGE1_TOKENS = 25_200_000
PILOT_DECAY_TOKENS = 10_800_000
PILOT_MIX_START_TOKENS = 18_000_000
SMOKE_SEQ_LEN = 2048


def _child_env() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    }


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


def _run_cmd(cmd: list[str], *, log_path: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"+ {' '.join(cmd)}", flush=True)
    if log_path is None:
        return subprocess.run(cmd, cwd=ROOT, env=_child_env(), check=check)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=_child_env(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        )
        assert proc.stdout is not None
        lines: list[str] = []
        for line in proc.stdout:
            sys.stdout.write(line)
            handle.write(line)
            lines.append(line)
        code = proc.wait()
    if check and code != 0:
        tail = "".join(lines[-40:])
        raise subprocess.CalledProcessError(code, cmd, output=tail)
    return subprocess.CompletedProcess(cmd, code, stdout="".join(lines))


def _set_aside(out: Path) -> Path:
    index = 1
    while (backup := out.with_name(f"{out.name}_interrupted{index}")).exists():
        index += 1
    out.rename(backup)
    return backup


def step_check(args: argparse.Namespace) -> None:
    import torch

    cuda_ok = torch.cuda.is_available()
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    vram_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if cuda_ok else None
    )
    bf16_ok = bool(torch.cuda.is_bf16_supported()) if cuda_ok else False
    has_flash = importlib.util.find_spec("flash_attn") is not None
    has_liger = importlib.util.find_spec("liger_kernel") is not None
    resolved_device, resolved_dtype = _resolve_device_dtype(args.device, args.dtype)

    env_info = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": cuda_ok,
        "mps_available": mps_ok,
        "gpu_name": gpu_name,
        "vram_gib": vram_gib,
        "bf16_supported": bf16_ok,
        "flash_attn_installed": has_flash,
        "liger_kernel_installed": has_liger,
        "resolved_device": resolved_device,
        "resolved_dtype": resolved_dtype,
        "attn": args.attn,
        "loss_backend": args.loss_backend,
    }
    print("=== Environment check ===", flush=True)
    print(json.dumps(env_info, indent=2), flush=True)

    if os.name == "nt":
        print("Skipping scripts/check_starter.py on Windows (requires POSIX bash/shebang).", flush=True)
    elif " " in sys.executable:
        print(
            "Skipping scripts/check_starter.py because Python path contains spaces (breaks POSIX shebang).",
            flush=True,
        )
    else:
        _run_cmd([sys.executable, "scripts/check_starter.py"])
    _run_cmd([sys.executable, "scripts/verify_artifacts.py", "--checkpoints", "none"])

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "friend_gpu_env.json"
    out_json.write_text(json.dumps(env_info, indent=2) + "\n", encoding="utf-8")
    print(f"Saved environment report to {out_json}", flush=True)


def step_prepare(args: argparse.Namespace) -> None:
    data_dir = ROOT / args.data_dir if not args.data_dir.is_absolute() else args.data_dir
    if not (data_dir / "metadata.json").exists():
        print(f"Preparing 36M pilot corpus in {data_dir} ...", flush=True)
        _run_cmd([
            sys.executable, "-u", "prepare_data.py",
            "--out-dir", str(data_dir),
            "--stage1-tokens", str(PILOT_STAGE1_TOKENS),
            "--decay-tokens", str(PILOT_DECAY_TOKENS),
            "--mix-start-tokens", str(PILOT_MIX_START_TOKENS),
            "--val-tokens", "5000000",
            "--validation-reference", "baselines/validation/val_l2.bin",
            "--tokenizer-json", "baselines/validation/tokenizer.json",
        ])
    else:
        print(f"Prepared corpus already exists in {data_dir}; skipping download.", flush=True)
    _run_cmd([sys.executable, "-u", "train.py", "--data-dir", str(data_dir), "--validate-data-only"])


def _run_pilot_8m(args: argparse.Namespace, *, steps_mult: int, tag: str) -> None:
    data_dir = ROOT / args.data_dir if not args.data_dir.is_absolute() else args.data_dir
    runs_dir = ROOT / "runs" / tag
    results_dir = ROOT / "results" / tag
    _run_cmd([
        sys.executable, "-u", "experiments/track_b/pilot.py",
        "--data-dir", str(data_dir),
        "--out", str(runs_dir),
        "--seed", str(args.seed),
        "--device", args.device,
        "--dtype", args.dtype,
        "--attn", args.attn,
        "--loss-backend", args.loss_backend,
        "--arms", "control", "candidate", "ablation", "ablation_unigram",
        "--steps-mult", str(steps_mult),
    ])
    _run_cmd([
        sys.executable, "-u", "experiments/track_b/analyze.py", "--pilot",
        "--control", str(runs_dir / f"control_seed{args.seed}"),
        "--candidate", str(runs_dir / f"candidate_seed{args.seed}"),
        "--ablation", str(runs_dir / f"ablation_seed{args.seed}"),
        "--ablation-unigram", str(runs_dir / f"ablation_unigram_seed{args.seed}"),
        "--out", str(results_dir),
    ])
    md_path = results_dir / "results.md"
    if md_path.exists():
        print(f"\n=== {tag} results ===", flush=True)
        print(md_path.read_text(encoding="utf-8"), flush=True)


def step_pilot8m(args: argparse.Namespace) -> None:
    _run_pilot_8m(args, steps_mult=1, tag="pilot_8m")


def step_pilot8m_long(args: argparse.Namespace) -> None:
    _run_pilot_8m(args, steps_mult=5, tag="pilot_8m_long")


def step_smoke146m(args: argparse.Namespace) -> None:
    import torch

    data_dir = ROOT / args.data_dir if not args.data_dir.is_absolute() else args.data_dir
    mb = args.smoke_micro_batch
    ga = args.smoke_grad_accum
    step_tokens = mb * SMOKE_SEQ_LEN * ga
    if step_tokens != 163_840:
        print(
            f"Note: smoke146m tokens/update = {step_tokens:,} (reference is 163,840)",
            flush=True,
        )

    subset_dir = ROOT / "data" / "smoke_146m_16gb"
    if not (subset_dir / "metadata.json").exists():
        _run_cmd([
            sys.executable, "-u", "experiments/track_b/make_subset.py",
            "--source", str(data_dir),
            "--out", str(subset_dir),
            "--mix-steps", "20",
            "--stage1-steps", "40",
            "--decay-steps", "20",
            "--micro-batch", str(mb),
            "--seq-len", str(SMOKE_SEQ_LEN),
            "--grad-accum", str(ga),
        ])

    device, dtype = _resolve_device_dtype(args.device, args.dtype)
    runs_root = ROOT / "runs" / "smoke_146m"
    runs_root.mkdir(parents=True, exist_ok=True)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    has_flash = importlib.util.find_spec("flash_attn") is not None

    specs = [
        ("control", "off", 60, 40),
        ("candidate", "bigram", 54, 38),
        ("ablation", "off", 54, 38),
    ]
    gen_note = "deferred (flash_attn not installed; will run on RTX 3090 pilot)"
    for arm, mode, train_steps, cooldown_step in specs:
        arm_dir = runs_root / f"{arm}_seed{args.seed}"
        if (arm_dir / "metrics.jsonl").exists():
            try:
                if Run(arm_dir).complete:
                    print(f"{arm_dir.name}: already complete, skipping.", flush=True)
                    continue
            except Exception:
                pass
            kept = _set_aside(arm_dir)
            print(f"{arm_dir.name}: incomplete attempt moved to {kept.name}", flush=True)
        arm_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-u", "train.py",
            "--data-dir", str(subset_dir),
            "--out-dir", str(arm_dir),
            "--device", device,
            "--dtype", dtype,
            "--attn", args.attn,
            "--loss-backend", args.loss_backend,
            "--micro-batch", str(mb),
            "--seq-len", str(SMOKE_SEQ_LEN),
            "--grad-accum", str(ga),
            "--mix-start-tokens", str(20 * step_tokens),
            "--stage1-tokens", str(40 * step_tokens),
            "--decay-tokens", str(20 * step_tokens),
            "--warmup-tokens", str(2 * step_tokens),
            "--train-tokens", str(train_steps * step_tokens),
            "--lr-decay-start-tokens", str(cooldown_step * step_tokens),
            "--target-loss", "100",
            "--eval-interval", "30",
            "--eval-sequences", "128",
            "--log-interval", "10",
            "--save-interval", "0",
            "--seed", str(args.seed),
            "--ngram-mode", mode,
            "--ngram-buckets", "131072",
            "--ngram-dim", "64",
        ]
        if args.grad_checkpointing:
            cmd.append("--grad-checkpointing")

        print(f"=== smoke146m: {arm} ({device}/{dtype}, mb={mb}, ga={ga}) ===", flush=True)
        try:
            _run_cmd(cmd, log_path=arm_dir / "train.log")
        except subprocess.CalledProcessError as exc:
            tail = (exc.output or "").lower()
            if "out of memory" in tail or "cuda error" in tail:
                print(
                    "\n[HINT] 16 GB VRAM limit hit during smoke146m. Re-run with:\n"
                    "  python experiments/track_b/run_friend_gpu_pilot.py --step smoke146m --grad-checkpointing\n"
                    "or:\n"
                    "  python experiments/track_b/run_friend_gpu_pilot.py --step smoke146m --smoke-micro-batch 5 --smoke-grad-accum 16 --grad-checkpointing",
                    file=sys.stderr,
                    flush=True,
                )
            raise

        target_ckpt = arm_dir / "target_reached.pt"
        if not target_ckpt.is_file():
            raise RuntimeError(f"Expected checkpoint missing: {target_ckpt}")
        if arm == "candidate":
            if has_flash and torch.cuda.is_available():
                res = _run_cmd(
                    [
                        sys.executable, "-u", "experiments/track_b/check_cached_generation.py",
                        "--checkpoint", str(target_ckpt),
                    ],
                    log_path=results_dir / "smoke_146m_generation.txt",
                )
                gen_note = "PASS (check_cached_generation.py)" if res.returncode == 0 else "FAIL"
            else:
                (results_dir / "smoke_146m_generation.txt").write_text(
                    "Skipped cached generation check: flash_attn is not installed in this environment.\n"
                    "Will be verified on RTX 3090 via scripts/gpu_pilot_track_b.sh.\n",
                    encoding="utf-8",
                )
        for ckpt in arm_dir.glob("*.pt"):
            ckpt.unlink()

    ctrl_run = Run(runs_root / f"control_seed{args.seed}")
    cand_run = Run(runs_root / f"candidate_seed{args.seed}")
    abl_run = Run(runs_root / f"ablation_seed{args.seed}")

    lines = [
        "# 146M / 154.9M Smoke Check Summary",
        f"Settings: device={device}, dtype={dtype}, attn={args.attn}, loss_backend={args.loss_backend}, "
        f"micro_batch={mb}, grad_accum={ga}, grad_checkpointing={args.grad_checkpointing}",
        f"Cached generation check: {gen_note}",
        "",
        "## Control vs Ablation train loss on steps 1, 10, 20, 30 (should match closely):",
    ]
    for step in (1, 10, 20, 30):
        c_loss = ctrl_run.train.get(step, {}).get("loss")
        a_loss = abl_run.train.get(step, {}).get("loss")
        diff = None if (c_loss is None or a_loss is None) else abs(c_loss - a_loss)
        lines.append(f"- step {step:2d}: control={c_loss} | ablation={a_loss} | |diff|={diff}")

    lines += ["", "## Speed and Peak Memory:"]
    for name, run in (("control", ctrl_run), ("candidate", cand_run), ("ablation", abl_run)):
        lines.append(
            f"- {name:9s}: params={run.parameters:,} | median tok/s={run.tokens_per_second()} | "
            f"peak_alloc_gib={run.peak_gib('peak_allocated_gib')} | "
            f"peak_reserved_gib={run.peak_gib('peak_reserved_gib')}"
        )
    summary_text = "\n".join(lines) + "\n"
    summary_path = results_dir / "smoke_146m_summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")
    print("\n" + summary_text, flush=True)


def step_pack(_args: argparse.Namespace) -> None:
    out_zip = ROOT / "pilot_results_to_send_back.zip"
    added = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        results_dir = ROOT / "results"
        if results_dir.exists():
            for path in sorted(results_dir.rglob("*")):
                if path.is_file() and path.suffix not in {".pt", ".bin"}:
                    zf.write(path, path.relative_to(ROOT).as_posix())
                    added += 1
        runs_dir = ROOT / "runs"
        if runs_dir.exists():
            keep_names = {"metrics.jsonl", "train.log", "metadata.json"}
            for path in sorted(runs_dir.rglob("*")):
                if path.is_file() and path.name in keep_names and path.suffix not in {".pt", ".bin"}:
                    zf.write(path, path.relative_to(ROOT).as_posix())
                    added += 1
    size_kb = out_zip.stat().st_size / 1024
    print(f"Packed {added} files into {out_zip} ({size_kb:.1f} KB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--step",
        choices=["all", "check", "prepare", "pilot8m", "pilot8m_long", "smoke146m", "pack"],
        default="all",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/pilot_36m"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--attn", choices=["sdpa", "auto", "flash"], default="sdpa")
    parser.add_argument("--loss-backend", choices=["chunked", "auto", "torch", "liger"],
                        default="chunked")
    parser.add_argument("--smoke-micro-batch", type=int, default=10)
    parser.add_argument("--smoke-grad-accum", type=int, default=8)
    parser.add_argument("--grad-checkpointing", action="store_true")
    args = parser.parse_args()

    handlers = {
        "check": step_check,
        "prepare": step_prepare,
        "pilot8m": step_pilot8m,
        "pilot8m_long": step_pilot8m_long,
        "smoke146m": step_smoke146m,
        "pack": step_pack,
    }
    if args.step == "all":
        for name in ("check", "prepare", "pilot8m", "smoke146m", "pack"):
            handlers[name](args)
    else:
        handlers[args.step](args)


if __name__ == "__main__":
    main()
