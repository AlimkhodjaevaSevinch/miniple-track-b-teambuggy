"""Record hardware, software, code hashes and (optionally) data hashes for the report.

    python experiments/track_b/collect_env.py --out runs/track_b/environment.json \
        --data-dir data/ultrafineweb_3b
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("model.py", "train.py", "inference.py", "muon.py", "sampled_softmax.py",
           "attention_sinks.py", "prepare_data.py", "scripts/train.sh",
           "scripts/run_track_b.sh", "scripts/evaluate_loss.py", "scripts/evaluate.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def command(*arguments: str) -> str | None:
    if not shutil.which(arguments[0]):
        return None
    result = subprocess.run(arguments, capture_output=True, text=True, errors="replace")
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="Hash every prepared data file")
    args = parser.parse_args()
    import torch

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(), "python": platform.python_version(),
        "cpu_count": os.cpu_count(), "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": command("nvidia-smi",
                       "--query-gpu=name,uuid,driver_version,memory.total,power.limit",
                       "--format=csv"),
        "disk_free_gib": shutil.disk_usage(ROOT).free / 2**30,
        "threads": {key: os.environ.get(key)
                    for key in ("OMP_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS")},
        "packages": sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()),
        "source_sha256": {name: sha256(ROOT / name) for name in SOURCES if (ROOT / name).is_file()},
    }
    if args.data_dir:
        report["data_dir"] = str(args.data_dir)
        report["data_sha256"] = {path.name: sha256(path)
                                 for path in sorted(args.data_dir.iterdir()) if path.is_file()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
