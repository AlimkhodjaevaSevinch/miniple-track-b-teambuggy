"""End-to-end checks of train.main() for Track B on a tiny model and corpus (CPU).

Only the model size and the frozen-file hashes are replaced; the training loop,
data loaders, schedules, checkpoints and metrics are the real ones.
"""
import contextlib
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/track_b"))

import analyze
import monitor
import pilot
import train
import validation_reference
from make_subset import required_tokens
from model import MiniPLE, MiniPLEConfig
from runlog import Run

ROW, ACCUM = 8, 4
MICRO = 2
STEP = MICRO * ROW * ACCUM  # 64 tokens per update
MIX, STAGE1, DECAY = 4, 8, 8  # data schedule: 16 updates
SHORT_STEPS, SHORT_COOLDOWN = 12, 6
LR = 3e-3
VALIDATION_ROWS = 4
VALIDATION_TOKENS = 65
SHORT = ["--train-tokens", str(SHORT_STEPS * STEP),
         "--lr-decay-start-tokens", str(SHORT_COOLDOWN * STEP)]


@dataclass
class TinyConfig(MiniPLEConfig):
    n_layers: int = 3
    d_model: int = 16
    d_ff: int = 32
    n_heads: int = 2
    n_kv_heads: int = 1
    head_dim: int = 8
    local_window: int = 4
    attention_pattern: str = "GGL"
    ple_dim: int = 4


class TrainingPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.directory.name)
        cls.data = cls.root / "data"
        cls.data.mkdir()
        rng = np.random.default_rng(0)
        files = {"val_l2.bin": VALIDATION_TOKENS,
                 **required_tokens(MIX, STAGE1, DECAY, MICRO, ROW, ACCUM)}
        for name, count in files.items():
            rng.integers(1, 200, count).astype(np.uint16).tofile(cls.data / name)
        tokenizer = b'{"fixture": "tokenizer"}'
        (cls.data / "tokenizer.json").write_bytes(tokenizer)
        validation_sha = hashlib.sha256((cls.data / "val_l2.bin").read_bytes()).hexdigest()
        tokenizer_sha = hashlib.sha256(tokenizer).hexdigest()
        mixture = {"Ultra-FineWeb L2": 0.75,
                   "Ultra-FineWeb-L3 English QA Synthetic": 0.125,
                   "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.125}
        meta = {
            "format_version": 2, "vocab_size": 32768, "bos_token_id": 32759,
            "packing": {"split_documents_across_output_files": False},
            "tokenizer": {"local_file": "tokenizer.json", "sha256": tokenizer_sha},
            "files": files, "mix_start_tokens": MIX * STEP,
            "curriculum": {"stable_l3_mix": mixture, "decay_l3_mix": {
                name: (0.5 if "L2" == name.split()[-1] else 0.25) for name in mixture}},
        }
        (cls.data / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        cls.patches = [
            patch.object(train, "VALIDATION_TOKENS", VALIDATION_TOKENS),
            patch.object(validation_reference, "VALIDATION_TOKENS", VALIDATION_TOKENS),
            patch.object(validation_reference, "VALIDATION_SHA256", validation_sha),
            patch.object(validation_reference, "TOKENIZER_SHA256", tokenizer_sha),
            patch.object(train, "MiniPLEConfig", TinyConfig),
            patch.object(train, "check_parameter_band", lambda parameters: None),
        ]
        for item in cls.patches:
            item.start()
        cls.reference = cls.train("reference", "--save-interval", str(SHORT_STEPS))
        cls.short = cls.train("short", *SHORT)

    @classmethod
    def tearDownClass(cls):
        for item in reversed(cls.patches):
            item.stop()
        cls.directory.cleanup()

    @classmethod
    def train(cls, name, *extra):
        out = cls.root / name
        arguments = [
            "train.py", "--data-dir", str(cls.data), "--out-dir", str(out), "--device", "cpu",
            "--dtype", "fp32", "--attn", "sdpa", "--loss-backend", "chunked",
            "--micro-batch", str(MICRO), "--seq-len", str(ROW), "--grad-accum", str(ACCUM),
            "--mix-start-tokens", str(MIX * STEP), "--stage1-tokens", str(STAGE1 * STEP),
            "--decay-tokens", str(DECAY * STEP), "--warmup-tokens", str(2 * STEP),
            "--lr", str(LR), "--muon-lr", str(LR), "--eval-interval", "2",
            "--eval-sequences", str(VALIDATION_ROWS), "--log-interval", "1",
            "--save-interval", "0", "--seed", "1337", *extra,
        ]
        with patch.object(sys, "argv", arguments), contextlib.redirect_stdout(io.StringIO()):
            train.main()
        return out

    @staticmethod
    def records(out, event):
        lines = (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        return [record for record in map(json.loads, lines) if record["event"] == event]

    def losses(self, out, event="train"):
        return {record["step"]: record["loss"] for record in self.records(out, event)}

    @staticmethod
    def checkpoint(path):
        return torch.load(path, map_location="cpu", weights_only=False)

    def test_default_plan_is_the_reference_schedule(self):
        out = self.reference
        for record in self.records(out, "train"):
            expected = train.wsd_lr(record["step"] - 1, 16, STAGE1, LR, 2)
            self.assertAlmostEqual(record["lr"], expected, places=12)
        stages = [record["stage"] for record in self.records(out, "train")]
        self.assertEqual(stages, ["stable-L2"] * 4 + ["stable-l3_mix_75"] * 4
                         + ["decay-l3_mix_50"] * 8)
        self.assertEqual(sorted(self.losses(out, "validation")), list(range(2, 17, 2)))
        self.assertEqual(self.records(out, "complete")[0]["step"], 16)
        self.assertFalse((out / "target_reached.pt").exists())
        self.assertEqual(self.records(out, "target_reached"), [])
        self.assertEqual(self.checkpoint(out / "stage1_end.pt")["step"], STAGE1 - 1)

    def test_short_plan_stops_early_with_zero_learning_rate(self):
        out = self.short
        records = self.records(out, "train")
        self.assertEqual(records[-1]["step"], SHORT_STEPS)
        self.assertEqual(records[-1]["lr"], 0.0)
        self.assertEqual(self.records(out, "complete")[0]["step"], SHORT_STEPS)
        self.assertEqual(max(self.losses(out, "validation")), SHORT_STEPS)
        self.assertEqual(self.checkpoint(out / "final_l3_mix.pt")["step"], SHORT_STEPS - 1)
        self.assertEqual(self.checkpoint(out / "stage1_end.pt")["step"], SHORT_COOLDOWN - 1)
        # The cooldown moved earlier; the data mixture boundary did not.
        self.assertEqual([record["stage"] for record in records],
                         ["stable-L2"] * 4 + ["stable-l3_mix_75"] * 2
                         + ["decay-l3_mix_75"] * 2 + ["decay-l3_mix_50"] * 4)

    def test_short_plan_reads_an_exact_prefix_of_the_reference_data(self):
        reference = self.checkpoint(self.reference / "latest.pt")  # after update 12
        short = self.checkpoint(self.short / "final_l3_mix.pt")    # after update 12
        self.assertEqual(reference["step"], short["step"])
        for name in ("stage1", "decay_l2"):
            self.assertEqual(reference["loader_states"][name]["pos"],
                             short["loader_states"][name]["pos"], name)
        left = reference["loader_states"]["decay_l3"]
        right = short["loader_states"]["decay_l3"]
        self.assertEqual((left["index"], left["pattern"]), (right["index"], right["pattern"]))
        for source in ("l2", "qa", "style"):
            self.assertEqual(left["loaders"][source]["pos"], right["loaders"][source]["pos"])
        # Identical until the short plan's cooldown (and full softmax) begins.
        a, b = self.losses(self.reference), self.losses(self.short)
        self.assertEqual([a[s] for s in range(1, 7)], [b[s] for s in range(1, 7)])
        self.assertNotEqual(a[7], b[7])

    def test_target_is_saved_at_the_first_scheduled_crossing_only(self):
        history = self.losses(self.short, "validation")
        target = history[6]
        first = min(step for step, value in history.items() if value <= target)
        out = self.train("target", *SHORT, "--target-loss", repr(target))
        events = self.records(out, "target_reached")
        self.assertEqual([event["step"] for event in events], [first])
        self.assertEqual(events[0]["loss"], history[first])
        state = self.checkpoint(out / "target_reached.pt")
        self.assertEqual(state["step"], first - 1)
        model = MiniPLE(MiniPLEConfig.from_checkpoint(state["model_config"]))
        model.load_state_dict(state["model"])
        loader = train.MemmapTokenLoader(self.data / "val_l2.bin", MICRO, ROW,
                                         torch.device("cpu"), seed=1)
        value = train.evaluate(model, loader, VALIDATION_ROWS, torch.device("cpu"), torch.float32)
        self.assertAlmostEqual(value, history[first], places=6)
        # The target policy does not change training.
        self.assertEqual(self.losses(out), self.losses(self.short))

    def test_missed_target_saves_nothing(self):
        out = self.train("missed", *SHORT, "--target-loss", "0.0")
        self.assertFalse((out / "target_reached.pt").exists())
        self.assertEqual(self.records(out, "target_reached"), [])
        self.assertIsNone(Run(out).crossing(0.0))

    def test_resume_keeps_the_first_target_and_continues_identically(self):
        arguments = [*SHORT, "--target-loss", "100.0", "--save-interval", "8"]
        out = self.train("resume", *arguments)
        saved = (out / "target_reached.pt").read_bytes()
        before = self.losses(out)
        self.train("resume", *arguments, "--resume", str(out / "latest.pt"))
        self.assertEqual((out / "target_reached.pt").read_bytes(), saved)
        self.assertEqual([e["step"] for e in self.records(out, "target_reached")], [2])
        replayed = [r for r in self.records(out, "train") if r["step"] > 8]
        self.assertEqual(len(replayed), 2 * (SHORT_STEPS - 8))
        for record in replayed:
            self.assertEqual(record["loss"], before[record["step"]])
        run = Run(out)
        self.assertEqual(run.replayed_tokens, (SHORT_STEPS - 8) * STEP)
        self.assertEqual(run.consumed_tokens, SHORT_STEPS * STEP + run.replayed_tokens)
        self.assertEqual(run.crossing(100.0)["consumed_tokens"], 2 * STEP)

    def test_resume_refuses_a_different_plan_or_target(self):
        out = self.train("guard", *SHORT, "--target-loss", "100.0", "--save-interval", "8")
        resume = ["--resume", str(out / "latest.pt")]
        cases = {
            "training-plan": ["--train-tokens", str(14 * STEP), "--lr-decay-start-tokens",
                              str(SHORT_COOLDOWN * STEP), "--target-loss", "100.0"],
            "target": [*SHORT, "--target-loss", "99.0"],
        }
        for message, arguments in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.train("guard", *arguments, *resume)
        with self.assertRaisesRegex(ValueError, "target"):
            self.train("guard", *SHORT, *resume)

    def test_fresh_run_refuses_a_leftover_target_checkpoint(self):
        out = self.root / "leftover"
        out.mkdir()
        (out / "target_reached.pt").write_bytes(b"older run")
        with self.assertRaisesRegex(FileExistsError, "fresh"):
            self.train("leftover", *SHORT)
        self.assertEqual((out / "target_reached.pt").read_bytes(), b"older run")

    def test_analysis_and_monitor_accept_real_trainer_logs(self):
        feature = ["--ngram-mode", "bigram", "--ngram-buckets", "256", "--ngram-dim", "4"]
        candidate = self.train("analysis_candidate", *SHORT, *feature)
        out = self.root / "analysis"
        with contextlib.redirect_stdout(io.StringIO()):
            summary = analyze.main([
                "--control", str(self.reference), "--candidate", str(candidate),
                "--ablation", str(self.short), "--out", str(out), "--pilot"])
            monitor.main([str(self.reference), str(candidate), str(self.short),
                          "--out", str(out / "PROGRESS.md")])
        self.assertEqual(summary["kind"], "pilot")
        rows = {row["arm"]: row for row in summary["runs"]}
        self.assertTrue(rows["control"]["target_reached"])  # its own final CE
        self.assertEqual(rows["candidate"]["planned_tokens"], SHORT_STEPS * STEP)
        self.assertTrue((out / "validation_ce.png").is_file())
        self.assertIn("analysis_candidate", (out / "PROGRESS.md").read_text(encoding="utf-8"))

    def test_interrupted_pilot_attempt_is_kept_aside(self):
        for expected in ("attempt_interrupted1", "attempt_interrupted2"):
            attempt = self.root / "attempt"
            attempt.mkdir()
            (attempt / "metrics.jsonl").write_text(expected, encoding="utf-8")
            kept = pilot.set_aside(attempt)
            self.assertEqual(kept.name, expected)
            self.assertFalse(attempt.exists())
            self.assertEqual((kept / "metrics.jsonl").read_text(encoding="utf-8"), expected)

    def test_invalid_plans_are_rejected(self):
        cases = {
            "within the data schedule": ["--train-tokens", str(17 * STEP)],
            "not inside": ["--train-tokens", str(6 * STEP)],
            "Warmup": ["--lr-decay-start-tokens", str(2 * STEP)],
            "finite": ["--target-loss", "nan"],
        }
        for number, (message, arguments) in enumerate(cases.items()):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.train(f"invalid{number}", *arguments)


if __name__ == "__main__":
    unittest.main()
