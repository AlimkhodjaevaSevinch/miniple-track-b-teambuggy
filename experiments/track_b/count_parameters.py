"""Parameter inventory of the Track B arms (no weights are allocated).

    python experiments/track_b/count_parameters.py --out results/design/parameters.json

"Active per token" counts every dense weight plus only the lookup rows one token
reads. The tied token embedding is counted once and is fully active, because it is
also the output projection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import MiniPLE, MiniPLEConfig, ngram_bucket_ids  # noqa: E402
from runlog import ARMS  # noqa: E402
from train import PARAMETER_BAND, check_parameter_band  # noqa: E402


def inventory(mode: str) -> dict:
    cfg = MiniPLEConfig(ngram_mode=mode)
    with torch.device("meta"):
        model = MiniPLE(cfg)
    total = model.num_parameters()
    check_parameter_band(total)
    ple = model.ple_embedding.weight.numel()
    active = total - ple + cfg.n_layers * cfg.ple_dim
    ngram = {name: p.numel() for name, p in model.named_parameters() if name.startswith("ngram.")}
    addressable = None
    if mode != "off":
        active -= ngram["ngram.table.weight"] - cfg.ngram_dim
        if mode == "unigram":
            every_token = torch.arange(cfg.vocab_size).reshape(1, -1)
            ids = ngram_bucket_ids(every_token, None, cfg.vocab_size, cfg.ngram_buckets,
                                   cfg.ngram_bos_id, "unigram")
            addressable = int(torch.unique(ids).numel())
        else:
            addressable = cfg.ngram_buckets
    return {"ngram_mode": mode, "total": total, "trainable": total, "deployed": total,
            "auxiliary_heads": 0, "active_per_token": active, "ngram_tensors": ngram,
            "ngram_total": sum(ngram.values()), "addressable_table_rows": addressable,
            "addressable_table_parameters": (None if addressable is None
                                             else addressable * cfg.ngram_dim)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {"band": list(PARAMETER_BAND),
              "arms": {arm: inventory(mode) for arm, (mode, _) in ARMS.items()}}
    control = report["arms"]["control"]["total"]
    for arm, row in report["arms"].items():
        row["change_vs_control"] = row["total"] - control
        row["change_vs_control_percent"] = 100 * (row["total"] - control) / control
        print(f"{arm:16s} total={row['total']:,} ({row['change_vs_control_percent']:+.2f}%) "
              f"active/token={row['active_per_token']:,} n-gram={row['ngram_total']:,} "
              f"addressable rows={row['addressable_table_rows']}")
    # FP32 weight, gradient and two AdamW moments for the table.
    table = report["arms"]["candidate"]["ngram_tensors"]["ngram.table.weight"]
    report["estimated_extra_gib_fp32_table_state"] = table * 4 * 4 / 2**30
    print(f"estimated extra memory for the table state: "
          f"{report['estimated_extra_gib_fp32_table_state']:.3f} GiB")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
