"""Check that the tests can fail: plant one bug at a time in a throwaway copy.

    python experiments/track_b/mutation_check.py
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MODEL, TRAIN, TOOLS, LAUNCH = ("tests.test_ngram", "tests.test_track_b_training",
                               "tests.test_track_b_tools", "tests.test_track_b_launchers")
# (description, file, original text, planted bug, test module that must fail)
MUTANTS = [
    ("future token leaks into the feature", "model.py",
     "previous = torch.cat((first, input_ids[:, :-1]), dim=1)",
     "previous = torch.cat((input_ids[:, 1:], first), dim=1)", MODEL),
    ("unigram ablation sees the previous token", "model.py",
     "    if mode == \"unigram\":\n        previous = torch.full_like(input_ids, none)\n"
     "    elif mode == \"bigram\":", "    if mode in (\"bigram\", \"unigram\"):", MODEL),
    ("context crosses a document boundary", "model.py",
     "previous = previous.masked_fill(input_ids == bos_id, none)", "pass", MODEL),
    ("projection not zero-initialized", "model.py", "nn.init.zeros_(self.proj.weight)",
     "nn.init.normal_(self.proj.weight, std=0.02)", MODEL),
    ("feature never added to the residual", "model.py",
     "x = x + self._ngram_residual(input_ids, previous_tokens).to(x.dtype)", "pass", MODEL),
    ("new modules consume the global RNG", "model.py",
     "with torch.random.fork_rng(devices=[]):", "if True:", MODEL),
    ("cached decoding forgets the previous token", "inference.py",
     "self.previous.copy_(tokens[:, -1:])", "pass", MODEL),
    ("LR cooldown ignores the short plan", "train.py",
     "            train_steps,\n            lr_decay_start,\n            1.0,",
     "            total_steps,\n            stage1_steps,\n            1.0,", TRAIN),
    ("training ignores the short stop", "train.py",
     "for step in range(start_step, train_steps):",
     "for step in range(start_step, total_steps):", TRAIN),
    ("full softmax not moved with the cooldown", "train.py",
     "step, train_steps, vocab_size,\n                full_start_step=lr_decay_start",
     "step, total_steps, vocab_size,\n                full_start_step=stage1_steps", TRAIN),
    ("data mixture moves with the LR plan", "train.py",
     "pattern = (DecayMixtureLoader.stable_pattern if step < stage1_steps",
     "pattern = (DecayMixtureLoader.stable_pattern if step < lr_decay_start", TRAIN),
    ("target saved again at later evaluations", "train.py",
     "if (args.target_loss is not None and not target_saved",
     "if (args.target_loss is not None", TRAIN),
    ("strictly-below instead of at-or-below target", "train.py",
     "and val_loss <= args.target_loss):", "and val_loss < args.target_loss):", TRAIN),
    ("resume accepts a different plan", "train.py",
     "if int(previous) != int(schedule[key]):\n                    raise ValueError(\n"
     "                        f\"Resume training-plan",
     "if False:\n                    raise ValueError(\n"
     "                        f\"Resume training-plan", TRAIN),
    ("cooldown checkpoint at the data boundary", "train.py",
     "if step + 1 == lr_decay_start:", "if step + 1 == stage1_steps:", TRAIN),
    ("leftover target checkpoint silently kept", "train.py",
     "if target_saved and args.resume is None:", "if False:", TRAIN),
    ("replayed tokens not charged", "experiments/track_b/runlog.py",
     "\"consumed_tokens\": record[\"tokens\"] + self.replayed_tokens,",
     "\"consumed_tokens\": record[\"tokens\"],", TOOLS),
    ("off-grid evaluations counted", "experiments/track_b/runlog.py",
     "if point[\"loss\"] <= target and self.scheduled(point[\"step\"]):",
     "if point[\"loss\"] <= target:", TOOLS),
    ("verdict ignores the ablation", "experiments/track_b/analyze.py",
     "if ablation is not None and ablation <= candidate:", "if False:", TOOLS),
    ("different save policy accepted", "experiments/track_b/analyze.py",
     "if not pilot and run.args.get(\"target_loss\") != TARGET_CE:", "if False:", TOOLS),
    ("ablation launched with the feature", "scripts/run_track_b.sh",
     "ablation)         mode=off;     short=1 ;;", "ablation)         mode=bigram;  short=1 ;;",
     LAUNCH),
    ("control launched on the short plan", "scripts/run_track_b.sh",
     "control)          mode=off;     short=0 ;;", "control)          mode=off;     short=1 ;;",
     LAUNCH),
    ("short plan differs from the registration", "scripts/run_track_b.sh",
     "TRAIN_TOKENS=2703360000", "TRAIN_TOKENS=2600000000", LAUNCH),
    ("plan never reaches the trainer", "scripts/train.sh",
     "${plan_args[@]+\"${plan_args[@]}\"} \\\n", "", LAUNCH),
]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    missed = 0
    for number, (label, filename, old, new, module) in enumerate(MUTANTS, 1):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            copy = Path(directory) / "repo"
            shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(
                ".venv", "data", "runs", "results", "submission", "__pycache__"))
            # One test reads the historical metrics; everything else is source.
            target = copy / filename
            text = target.read_text(encoding="utf-8")
            if text.count(old) != 1:
                raise SystemExit(f"mutant {label!r}: expected one match, found {text.count(old)}")
            target.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
            result = subprocess.run(
                [sys.executable, "-m", "unittest", module], cwd=copy, env=environment,
                capture_output=True, text=True, encoding="utf-8", errors="replace")
            summary = [line for line in result.stderr.splitlines()
                       if line.startswith(("FAILED", "OK", "Ran "))]
            caught = result.returncode != 0
            missed += not caught
            print(f"{number:2d} {'CAUGHT' if caught else 'MISSED'}  {label}: "
                  f"{' | '.join(summary)}", flush=True)
    print(f"mutants={len(MUTANTS)} missed={missed}")
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    main()
