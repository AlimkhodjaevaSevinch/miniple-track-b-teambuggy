"""Cut a short-schedule copy out of a prepared corpus for the GPU pilot.

Only file prefixes are copied; sources, revisions, tokenizer and the frozen
validation are unchanged and the new metadata says where it came from. Never use
the result for a reported score.

    python experiments/track_b/make_subset.py --source data/ultrafineweb_3b \
        --out data/track_b_gpu_pilot --mix-steps 20 --stage1-steps 40 --decay-steps 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from train import DecayMixtureLoader, load_metadata, validate_prepared_data  # noqa: E402

FILES = {"l2": "decay_l2.bin", "qa": "decay_l3_qa.bin", "style": "decay_l3_style.bin"}


def required_tokens(mix_steps: int, stage1_steps: int, decay_steps: int,
                    micro_batch: int, seq_len: int, grad_accum: int) -> dict[str, int]:
    """The same accounting as train.py, plus the final next-token label."""
    if not 0 < mix_steps <= stage1_steps or decay_steps <= 0:
        raise ValueError("Need 0 < mix-steps <= stage1-steps and a positive decay")
    counts = dict.fromkeys(FILES, 0)
    for steps, pattern in ((stage1_steps - mix_steps, DecayMixtureLoader.stable_pattern),
                           (decay_steps, DecayMixtureLoader.cooldown_pattern)):
        cycles, remainder = divmod(steps * grad_accum, len(pattern))
        if remainder:
            raise ValueError("Steps and accumulation must complete both data-mixture cycles")
        for source in counts:
            counts[source] += cycles * pattern.count(source)
    required = {"stage1_l2.bin": mix_steps * micro_batch * seq_len * grad_accum + 1}
    for source, count in counts.items():
        required[FILES[source]] = count * micro_batch * seq_len + 1
    return required


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mix-steps", type=int, default=20)
    parser.add_argument("--stage1-steps", type=int, default=40)
    parser.add_argument("--decay-steps", type=int, default=20)
    parser.add_argument("--micro-batch", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--grad-accum", type=int, default=4)
    args = parser.parse_args(argv)
    meta = load_metadata(args.source)
    validate_prepared_data(args.source, meta)
    if (args.out / "metadata.json").exists():
        parser.error(f"{args.out} already holds a corpus; choose a new directory")
    required = required_tokens(args.mix_steps, args.stage1_steps, args.decay_steps,
                               args.micro_batch, args.seq_len, args.grad_accum)
    short = [name for name, count in required.items() if meta["files"][name] < count]
    if short:
        parser.error(f"Source files are too short: {', '.join(short)}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "val_l2.bin"):
        shutil.copy2(args.source / name, args.out / name)
    for name, count in required.items():
        with (args.source / name).open("rb") as source, (args.out / name).open("wb") as target:
            remaining = count * 2
            while remaining:
                block = source.read(min(remaining, 1 << 24))
                if not block:
                    raise ValueError(f"{name} ended early")
                target.write(block)
                remaining -= len(block)
    tokens_per_step = args.micro_batch * args.seq_len * args.grad_accum
    meta.update(stage1_tokens=args.stage1_steps * tokens_per_step,
                decay_tokens=args.decay_steps * tokens_per_step,
                mix_start_tokens=args.mix_steps * tokens_per_step)
    meta.pop("progressive_preparation", None)
    meta["files"] = {"val_l2.bin": meta["files"]["val_l2.bin"], **required}
    meta["derived_from"] = {"source": args.source.name,
                            "method": "prefix truncation for a short pilot only"}
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    validate_prepared_data(args.out, meta)
    print(f"wrote {args.out}")
    for key in ("mix_start_tokens", "stage1_tokens", "decay_tokens"):
        print(f"  {key.upper()}={meta[key]}")


if __name__ == "__main__":
    main()
