"""CPU end-to-end smoke test of the real train.py with the full-size models.

This is a correctness check, NOT a result: a few updates with a 64-token context
(several minutes per run on a laptop CPU). On real prepared data it verifies that
  1. without the new options, the modified code reproduces the original train.py;
  2. the full-size candidate runs the short plan inside the size band, with the
     same first-update loss as the control (zero-initialized projection);
  3. the candidate stops at its plan with zero learning rate, and saves
     target_reached.pt at the first scheduled validation that meets the target;
  4. the saved target checkpoint reproduces the logged validation loss.

    python experiments/track_b/smoke_test.py --source-data data/local_smoke_36m \
        --original-repo PATH_TO_UNMODIFIED_RELEASE --work-dir PATH_FOR_CHECKPOINTS
"""
from __future__ import annotations

import argparse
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

SEQ_LEN, MICRO_BATCH, GRAD_ACCUM, EVAL_SEQUENCES = 64, 1, 8, 16
STEP = SEQ_LEN * MICRO_BATCH * GRAD_ACCUM
MIX_STEPS, STAGE1_STEPS, DECAY_STEPS = 1, 3, 2   # data schedule: 5 updates
SHORT_TRAIN_STEPS, SHORT_DECAY_START = 4, 2      # short plan
ALWAYS_MET = 100.0
COMPARED = ("step", "loss", "grad_norm", "lr", "candidate_min", "candidate_max", "stage")


def train(repo: Path, data: Path, out: Path, extra: list[str]) -> list[dict]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    command = [
        sys.executable, "-u", "train.py", "--data-dir", str(data), "--out-dir", str(out),
        "--stage1-tokens", str(STAGE1_STEPS * STEP), "--decay-tokens", str(DECAY_STEPS * STEP),
        "--mix-start-tokens", str(MIX_STEPS * STEP), "--warmup-tokens", str(STEP),
        "--micro-batch", str(MICRO_BATCH), "--seq-len", str(SEQ_LEN),
        "--grad-accum", str(GRAD_ACCUM), "--eval-interval", "2",
        "--eval-sequences", str(EVAL_SEQUENCES), "--log-interval", "1", "--save-interval", "0",
        "--device", "cpu", "--dtype", "fp32", "--attn", "sdpa", "--loss-backend", "chunked",
        "--seed", "1337", *extra,
    ]
    environment = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "4",
                   "PYTHONDONTWRITEBYTECODE": "1"}
    start = time.perf_counter()
    with (out / "train.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=repo, env=environment, stdout=log,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError((out / "train.log").read_text(encoding="utf-8")[-4000:])
    print(f"  finished {out.name} in {time.perf_counter() - start:.0f}s", flush=True)
    return [json.loads(line) for line in
            (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def trace(records: list[dict]) -> list[tuple]:
    return [(r["event"], *(r.get(key) for key in COMPARED))
            for r in records if r["event"] in ("train", "validation")]


def events(records: list[dict], name: str) -> list[dict]:
    return [r for r in records if r["event"] == name]


def score_checkpoint(path: Path, data: Path) -> tuple[int, float]:
    """Reload a saved checkpoint and recompute its validation loss on CPU."""
    import torch
    from model import MiniPLE, MiniPLEConfig
    from train import MemmapTokenLoader, evaluate

    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend, cfg.loss_backend = "sdpa", "chunked"
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    step = int(state["step"]) + 1
    del state
    loader = MemmapTokenLoader(data / "val_l2.bin", MICRO_BATCH, SEQ_LEN,
                               torch.device("cpu"), seed=1)
    torch.set_num_threads(4)
    return step, evaluate(model, loader, EVAL_SEQUENCES, torch.device("cpu"), torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--original-repo", type=Path, required=True,
                        help="Unmodified release, for the control-equivalence check")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runs/smoke",
                        help="Checkpoints (about 1.5 GB each) are written here")
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "results/smoke")
    args = parser.parse_args()

    work = args.work_dir.resolve()
    data = work / "data"
    if data.exists():
        shutil.rmtree(data)
    make_subset.main([
        "--source", str(args.source_data.resolve()), "--out", str(data),
        "--mix-steps", str(MIX_STEPS), "--stage1-steps", str(STAGE1_STEPS),
        "--decay-steps", str(DECAY_STEPS), "--micro-batch", str(MICRO_BATCH),
        "--seq-len", str(SEQ_LEN), "--grad-accum", str(GRAD_ACCUM)])

    def clean(out: Path, keep: tuple[str, ...] = ()) -> None:
        for checkpoint in out.glob("*.pt"):
            if checkpoint.name not in keep:
                checkpoint.unlink()

    runs = {"original": train(args.original_repo.resolve(), data, work / "original", [])}
    clean(work / "original")
    runs["control"] = train(ROOT, data, work / "control", [])
    clean(work / "control")
    runs["candidate"] = train(ROOT, data, work / "candidate", [
        "--ngram-mode", "bigram", "--train-tokens", str(SHORT_TRAIN_STEPS * STEP),
        "--lr-decay-start-tokens", str(SHORT_DECAY_START * STEP),
        "--target-loss", str(ALWAYS_MET)])
    target_path = work / "candidate/target_reached.pt"
    clean(work / "candidate", keep=("target_reached.pt",))

    candidate = runs["candidate"]
    reached = events(candidate, "target_reached")
    first_validation = events(candidate, "validation")[0]
    step, rescored = score_checkpoint(target_path, data) if target_path.exists() else (None, None)
    start = candidate[0]
    checks = {
        "control_matches_original_train_py_exactly":
            trace(runs["original"]) == trace(runs["control"]),
        "candidate_first_update_loss_equals_control":
            events(candidate, "train")[0]["loss"] == events(runs["control"], "train")[0]["loss"],
        "candidate_stops_at_short_plan":
            events(candidate, "complete")[0]["step"] == SHORT_TRAIN_STEPS,
        "control_runs_whole_data_schedule":
            events(runs["control"], "complete")[0]["step"] == STAGE1_STEPS + DECAY_STEPS,
        "candidate_final_learning_rate_is_zero": events(candidate, "train")[-1]["lr"] == 0.0,
        "target_saved_once_at_first_scheduled_validation":
            len(reached) == 1 and reached[0]["step"] == first_validation["step"],
        "target_checkpoint_matches_logged_step": step == first_validation["step"],
        "target_checkpoint_reproduces_logged_loss":
            rescored is not None and abs(rescored - first_validation["loss"]) < 1e-5,
    }
    clean(work / "candidate")
    summary = {
        "label": "CPU smoke test; correctness only, not a quality or efficiency result",
        "tokens_per_update": STEP, "context": SEQ_LEN, "validation_rows": EVAL_SEQUENCES,
        "parameters": {"control": runs["control"][0]["parameters"],
                       "candidate": start["parameters"]},
        "first_update_loss": {name: events(records, "train")[0]["loss"]
                              for name, records in runs.items()},
        "logged_target_loss": first_validation["loss"], "rescored_target_loss": rescored,
        "checks": checks,
    }
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    for name in runs:
        for filename in ("metrics.jsonl", "train.log"):
            shutil.copy2(work / name / filename, args.evidence_dir / f"{name}.{filename}")
    (args.evidence_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not all(checks.values()):
        sys.exit("SMOKE TEST FAILED")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
