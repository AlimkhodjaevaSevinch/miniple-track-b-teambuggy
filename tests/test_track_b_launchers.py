"""Run the Track B shell launchers with inert stand-ins for Python and the GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/track_b"))
from runlog import (SHORT_DECAY_START_TOKENS, SHORT_TRAIN_TOKENS,  # noqa: E402
                    TARGET_CE)


def find_bash():
    if os.name != "nt":
        return shutil.which("bash")
    # The WSL launcher in System32 is not usable here; prefer Git for Windows.
    for base in (os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        for candidate in ("Git/bin/bash.exe", "Programs/Git/bin/bash.exe"):
            if base and (Path(base) / candidate).is_file():
                return str(Path(base) / candidate)
    return None


BASH = find_bash()
MOCKS = {
    # Logs its arguments; no interpreter path in the shebang, so any location works.
    # A "training" call leaves the target checkpoint that the GPU pilot expects.
    "python": ('#!/bin/bash\necho "$*" >>"$CALL_LOG"\n'
               'if [[ "$*" == *train.py* && "$*" == *--out-dir* ]]; then\n'
               '  while (( $# )); do [[ "$1" == --out-dir ]] && touch "$2/target_reached.pt"; shift; done\n'
               'fi\n'),
    "nvidia-smi": '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n',
    "flock": "#!/bin/bash\nexit 0\n",
}
ARMS = ("control", "candidate", "ablation", "ablation_unigram")


@unittest.skipUnless(BASH, "bash is not available")
class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "scripts").mkdir()
        for name in ("train.sh", "run_track_b.sh", "gpu_pilot_track_b.sh"):
            shutil.copy2(ROOT / "scripts" / name, self.root / "scripts" / name)
        bindir = self.root / ".venv/bin"
        bindir.mkdir(parents=True)
        for name, text in MOCKS.items():
            (bindir / name).write_text(text, encoding="utf-8", newline="\n")
            (bindir / name).chmod(0o755)
        reference = self.root / "baselines/validation"
        reference.mkdir(parents=True)
        for name in ("val_l2.bin", "tokenizer.json"):
            (reference / name).touch()
        (self.root / "data/ultrafineweb_3b").mkdir(parents=True)
        (self.root / "data/ultrafineweb_3b/metadata.json").write_text("{}", encoding="utf-8")
        self.log = self.root / "calls.log"
        environment = {key: value for key, value in os.environ.items() if key not in {
            "PYTHON", "OUT_DIR", "DATA_DIR", "STAGE1_TOKENS", "DECAY_TOKENS", "MIX_START_TOKENS",
            "WARMUP_TOKENS", "GPU_ID", "SEED", "NGRAM_MODE", "NGRAM_BUCKETS", "NGRAM_DIM",
            "VALUE_RESIDUAL", "TRAIN_TOKENS", "LR_DECAY_START_TOKENS", "TARGET_LOSS"}}
        environment["PATH"] = str(bindir) + os.pathsep + environment["PATH"]
        environment["CALL_LOG"] = self.log.as_posix()
        self.environment = environment

    def run_script(self, script, *arguments, **extra):
        return subprocess.run(
            [BASH, (self.root / "scripts" / script).as_posix(), *arguments],
            env={**self.environment, **extra}, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120)

    def training_calls(self):
        calls = [line.split() for line in self.log.read_text(encoding="utf-8").splitlines()]
        return [call for call in calls if "train.py" in call and "--validate-data-only" not in call]

    def flag(self, call, name):
        return call[call.index(name) + 1] if name in call else None

    def arm_calls(self, **extra):
        for arm in ARMS:
            result = self.run_script("run_track_b.sh", arm, **extra)
            self.assertEqual(result.returncode, 0, result.stderr)
        return dict(zip(ARMS, self.training_calls()))

    def test_arms_match_the_preregistered_plan(self):
        calls = self.arm_calls()
        self.assertEqual([self.flag(calls[arm], "--ngram-mode") for arm in ARMS],
                         ["off", "off", "off", "unigram"])
        self.assertNotIn("--value-residual", calls["control"])
        self.assertIn("--value-residual", calls["candidate"])
        self.assertNotIn("--value-residual", calls["ablation"])
        self.assertNotIn("--value-residual", calls["ablation_unigram"])
        self.assertIsNone(self.flag(calls["control"], "--train-tokens"))
        self.assertIsNone(self.flag(calls["control"], "--lr-decay-start-tokens"))
        for arm in ARMS[1:]:
            self.assertEqual(self.flag(calls[arm], "--train-tokens"), str(SHORT_TRAIN_TOKENS))
            self.assertEqual(self.flag(calls[arm], "--lr-decay-start-tokens"),
                             str(SHORT_DECAY_START_TOKENS))
        shared = {
            "--target-loss": repr(TARGET_CE), "--stage1-tokens": "2100000000",
            "--decay-tokens": "900000000", "--mix-start-tokens": "1500000000",
            "--warmup-tokens": "10000000", "--micro-batch": "20", "--grad-accum": "4",
            "--seq-len": "2048", "--eval-interval": "250", "--eval-sequences": "128",
            "--ngram-buckets": "131072", "--ngram-dim": "64", "--seed": "1337"}
        for arm in ARMS:
            self.assertEqual(self.flag(calls[arm], "--out-dir"), f"runs/track_b/{arm}_seed1337")
            for name, value in shared.items():
                self.assertEqual(self.flag(calls[arm], name), value, (arm, name))

    def test_control_ignores_a_plan_left_in_the_environment(self):
        result = self.run_script("run_track_b.sh", "control", TRAIN_TOKENS="123",
                                 LR_DECAY_START_TOKENS="45")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(self.flag(self.training_calls()[0], "--train-tokens"))

    def test_standard_launcher_defaults_to_the_reference_recipe(self):
        result = self.run_script("train.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        call = self.training_calls()[0]
        self.assertEqual(self.flag(call, "--ngram-mode"), "off")
        for name in ("--train-tokens", "--lr-decay-start-tokens", "--target-loss", "--value-residual"):
            self.assertNotIn(name, call)

    def test_replicate_seed_gets_its_own_directory(self):
        result = self.run_script("run_track_b.sh", "candidate", SEED="1338")
        self.assertEqual(result.returncode, 0, result.stderr)
        call = self.training_calls()[0]
        self.assertEqual(self.flag(call, "--seed"), "1338")
        self.assertEqual(self.flag(call, "--out-dir"), "runs/track_b/candidate_seed1338")

    def test_unknown_arm_is_refused_before_anything_runs(self):
        result = self.run_script("run_track_b.sh", "bigram")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.log.exists())

    def test_gpu_pilot_runs_three_short_arms_with_target_saving(self):
        result = self.run_script("gpu_pilot_track_b.sh")
        # The stand-in writes no train.log lines, so only the final grep summary may fail.
        calls = self.training_calls()
        self.assertEqual([self.flag(call, "--ngram-mode") for call in calls],
                         ["off", "off", "off"], result.stderr)
        self.assertEqual(["--value-residual" in call for call in calls],
                         [False, True, False], result.stderr)
        self.assertEqual([self.flag(call, "--train-tokens") for call in calls],
                         [str(steps * 163_840) for steps in (60, 54, 54)])
        self.assertEqual([self.flag(call, "--lr-decay-start-tokens") for call in calls],
                         [str(steps * 163_840) for steps in (40, 38, 38)])
        for call in calls:
            self.assertEqual(self.flag(call, "--data-dir"), "data/track_b_gpu_pilot")
            self.assertEqual(self.flag(call, "--stage1-tokens"), str(40 * 163_840))
            self.assertEqual(self.flag(call, "--target-loss"), "100")
        text = self.log.read_text(encoding="utf-8")
        self.assertIn("make_subset.py", text)
        self.assertIn("check_cached_generation.py", text)


if __name__ == "__main__":
    unittest.main()
