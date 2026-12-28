"""Checks for the Track B analysis, monitoring and design tools on synthetic logs."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/track_b"))

import analyze
import make_subset
import monitor
import plot_schedule
from runlog import REFERENCE_TOKENS, SHORT_TRAIN_TOKENS, TARGET_CE, Run

TPS = 163_840
FULL, SHORT = (18_310, 12_817), (16_500, 11_550)
MODES = {"control": "off", "candidate": "bigram", "ablation": "off",
         "ablation_unigram": "unigram"}


def grid(steps):
    return sorted({*range(250, steps + 1, 250), steps})


def write_run(root, arm, crosses_at=None, *, seed=1337, fingerprint="data-a", plan=None,
              target_policy=TARGET_CE, parameters=None, complete=True, records=None):
    """A run whose validation CE first meets the target at update ``crosses_at``."""
    steps, cooldown = plan or (FULL if arm == "control" else SHORT)
    path = Path(root) / f"{arm}_seed{seed}"
    path.mkdir(parents=True)
    schedule = {"data_fingerprint": fingerprint, "micro_batch": 20, "grad_accum": 4,
                "seq_len": 2048, "tokens_per_step": TPS, "stage1_steps": 12_817,
                "decay_steps": 5_493, "mix_start_steps": 9_155, "total_steps": 18_310,
                "warmup_steps": 62, "lr": 6e-4, "sampled_softmax": "pr360",
                "full_softmax_at_decay": True, "data_mix_patterns": {},
                "dtype": "torch.bfloat16", "train_steps": steps,
                "lr_decay_start_step": cooldown}
    start = {"time_unix": 0.0, "event": "start", "step": 0, "schedule": schedule,
             "args": {"seed": seed, "lr": 6e-4, "eval_sequences": 128, "eval_interval": 250,
                      "target_loss": target_policy},
             "model_config": {"ngram_mode": MODES[arm]},
             "parameters": parameters or (
                 154_925_648 if MODES[arm] != "off" else 146_496_016)}
    if records is None:
        def loss(step):
            reference = crosses_at if crosses_at is not None else steps + 600
            return TARGET_CE + (reference - step) * 1e-5
        records = [{"time_unix": float(step), "event": "validation", "step": step,
                    "tokens": step * TPS, "loss": loss(step)} for step in grid(steps)]
        if complete:
            records.append({"time_unix": steps + 1.0, "event": "complete", "step": steps})
    (path / "metrics.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in [start, *records]), encoding="utf-8")
    return path


def point(clock, step, loss):
    return {"time_unix": clock, "event": "validation", "step": step, "tokens": step * TPS,
            "loss": loss}


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return function(*args)


class DecisionRuleTests(unittest.TestCase):
    def test_every_branch_of_the_preregistered_table(self):
        cap = REFERENCE_TOKENS
        cases = [
            ((None, None, None), "not_reached"),
            ((None, 2_900, None), "not_reached"),
            ((cap, None, None), "reached_not_earlier"),
            ((2_700, 2_700, None), "reached_not_earlier"),
            ((2_700, 2_600, None), "reached_not_earlier"),
            ((2_600, 2_900, 2_600), "earlier_without_the_feature"),
            ((2_600, None, 2_500), "earlier_without_the_feature"),
            ((2_600, 2_900, 2_700), "supported"),
            ((2_600, None, None), "supported"),
        ]
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(analyze.decide(*arguments, cap)[0], expected)


class RunLogTests(unittest.TestCase):
    def test_only_scheduled_evaluations_count_and_nothing_is_interpolated(self):
        with tempfile.TemporaryDirectory() as directory:
            records = [point(1, 250, TARGET_CE + 0.1), point(2, 300, TARGET_CE - 0.1),
                       point(3, 500, TARGET_CE + 1e-9), point(4, 750, TARGET_CE)]
            run = Run(write_run(directory, "candidate", records=records))
            crossing = run.crossing(TARGET_CE)
            self.assertEqual(crossing["step"], 750)  # 300 is off the grid, 500 is above
            self.assertEqual(crossing["consumed_tokens"], 750 * TPS)
            self.assertEqual(crossing["preceding"]["step"], 500)

    def test_replayed_tokens_are_charged_to_a_later_crossing(self):
        with tempfile.TemporaryDirectory() as directory:
            records = [point(10, 250, 3.2), point(20, 500, 3.1),
                       {"time_unix": 100, "event": "start", "step": 250},
                       point(110, 500, 3.1), point(120, 750, 3.0)]
            run = Run(write_run(directory, "candidate", records=records))
            crossing = run.crossing(TARGET_CE)
            self.assertEqual(crossing["consumed_tokens"], (750 + 250) * TPS)
            self.assertEqual(crossing["seconds"], 20 + 20)
            self.assertEqual(sorted(run.validation), [250, 500, 750])

    def test_a_restart_cannot_move_an_earlier_crossing(self):
        with tempfile.TemporaryDirectory() as directory:
            records = [point(10, 250, 3.2), point(20, 500, 3.0),
                       {"time_unix": 100, "event": "start", "step": 250},
                       point(110, 500, 3.01), point(120, 750, 3.0)]
            run = Run(write_run(directory, "candidate", records=records))
            self.assertEqual(run.crossing(TARGET_CE)["consumed_tokens"], 500 * TPS)


class AnalysisTests(unittest.TestCase):
    def analyze(self, root, paths, *extra):
        arguments = []
        for arm, path in paths.items():
            arguments += [f"--{arm.replace('_', '-')}", str(path)]
        return quiet(analyze.main, [*arguments, "--out", str(Path(root) / "out"), *extra])

    def make(self, root, crossings, **changes):
        return {arm: write_run(root, arm, step, **changes.get(arm, {}))
                for arm, step in crossings.items()}

    def test_supported_result_with_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make(directory, {"control": 18_310, "candidate": 16_000,
                                          "ablation": None, "ablation_unigram": 16_500})
            summary = self.analyze(directory, paths)
            self.assertEqual(summary["overall_verdict"], "supported")
            self.assertIn("single seed", summary["strength"])
            rows = {row["arm"]: row for row in summary["runs"]}
            self.assertEqual(rows["candidate"]["tokens_to_target"], 16_000 * TPS)
            self.assertEqual(rows["candidate"]["preceding_tokens"], 15_750 * TPS)
            self.assertEqual(rows["control"]["tokens_to_target"], REFERENCE_TOKENS)
            self.assertFalse(rows["ablation"]["target_reached"])
            self.assertEqual(summary["verdicts"][0]["tokens_saved_vs_control_or_cap"],
                             (18_310 - 16_000) * TPS)
            report = (Path(directory) / "out/results.md").read_text(encoding="utf-8")
            self.assertIn("NOT REACHED", report)
            for name in ("validation_ce.png", "ce_difference.png", "validation_curves.csv"):
                self.assertTrue((Path(directory) / "out" / name).is_file(), name)

    def test_negative_outcomes_are_reported_as_such(self):
        cases = {
            "not_reached": {"control": 18_310, "candidate": None, "ablation": None},
            "earlier_without_the_feature": {"control": 18_310, "candidate": 16_250,
                                            "ablation": 16_000},
            "reached_not_earlier": {"control": 15_000, "candidate": 16_000, "ablation": None},
        }
        for expected, crossings in cases.items():
            with self.subTest(expected), tempfile.TemporaryDirectory() as directory:
                summary = self.analyze(directory, self.make(directory, crossings))
                self.assertEqual(summary["overall_verdict"], expected)

    def test_unfair_comparisons_are_refused(self):
        crossings = {"control": 18_310, "candidate": 16_000, "ablation": None}
        problems = {
            "different data": dict(candidate=dict(fingerprint="data-b")),
            "different seed": dict(candidate=dict(seed=1338)),
            "different save policy": dict(control=dict(target_policy=None)),
            "control on a short plan": dict(control=dict(plan=SHORT)),
            "ablation on another plan": dict(ablation=dict(plan=(16_000, 11_200))),
            "unregistered plan": dict(candidate=dict(plan=(16_000, 11_200)),
                                      ablation=dict(plan=(16_000, 11_200))),
            "bigger ablation model": dict(ablation=dict(parameters=150_000_000)),
        }
        for label, changes in problems.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(SystemExit):
                    self.analyze(directory, self.make(directory, crossings, **changes))

    def test_unfinished_runs_count_only_after_a_crossing(self):
        crossings = {"control": 18_310, "candidate": 16_000, "ablation": None}
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make(directory, crossings, candidate=dict(complete=False))
            self.assertEqual(self.analyze(directory, paths)["overall_verdict"], "supported")
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make(directory, crossings, ablation=dict(complete=False))
            with self.assertRaises(SystemExit):
                self.analyze(directory, paths)

    def test_pilot_target_comes_from_the_control_and_is_labelled(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.make(directory, {"control": 18_310, "candidate": 16_000,
                                          "ablation": None},
                              candidate=dict(target_policy=None))
            summary = self.analyze(directory, paths, "--pilot")
            self.assertEqual(summary["kind"], "pilot")
            self.assertEqual({row["target"] for row in summary["runs"]}, {TARGET_CE})
            report = (Path(directory) / "out/results.md").read_text(encoding="utf-8")
            self.assertIn("NOT a Track B result", report)


class DesignTests(unittest.TestCase):
    def test_reference_plan_matches_the_documented_baseline(self):
        report = plot_schedule.describe()
        reference, short = report["reference"], report["short"]
        # docs/BASELINE.md: 62 warmup, mix at 9,155, cooldown at 12,817, 18,310 updates,
        # P=10,240 for updates 1-10,437, 14,336 to 12,817, then the full vocabulary.
        self.assertEqual((reference["updates"], reference["warmup_updates"],
                          reference["data_mix_start_update"],
                          reference["cooldown_start_update"]), (18_310, 62, 9_155, 12_817))
        self.assertEqual(reference["sampled_softmax"], [
            {"from_update": 0, "candidates": 10_240},
            {"from_update": 10_437, "candidates": 14_336},
            {"from_update": 12_817, "candidates": 32_768}])
        self.assertEqual((short["tokens"], short["updates"], short["cooldown_start_update"]),
                         (SHORT_TRAIN_TOKENS, 16_500, 11_550))
        self.assertAlmostEqual(short["cooldown_fraction"], 0.3)
        self.assertAlmostEqual(reference["cooldown_fraction"], 0.3, places=3)
        self.assertEqual(short["data_50_25_25_start_update"], 12_817)
        self.assertEqual(short["updates"] % 250, 0)


class SubsetTests(unittest.TestCase):
    def test_required_tokens_follow_the_trainer_mixture_accounting(self):
        required = make_subset.required_tokens(20, 40, 20, 20, 2048, 4)
        row = 20 * 2048
        # 80 stable microbatches (60/10/10) and 80 cooldown ones (40/20/20).
        self.assertEqual(required, {"stage1_l2.bin": 20 * 4 * row + 1,
                                    "decay_l2.bin": 100 * row + 1,
                                    "decay_l3_qa.bin": 30 * row + 1,
                                    "decay_l3_style.bin": 30 * row + 1})

    def test_incomplete_mixture_cycles_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "mixture cycles"):
            make_subset.required_tokens(1, 4, 3, 1, 8, 1)
        with self.assertRaises(ValueError):
            make_subset.required_tokens(5, 4, 4, 1, 8, 8)


class MonitorTests(unittest.TestCase):
    def test_progress_document_and_history_have_no_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [write_run(directory, "candidate", 16_000),
                     write_run(directory, "ablation", None)]
            out = Path(directory) / "PROGRESS.md"
            arguments = [*map(str, paths), str(Path(directory) / "missing"), "--out", str(out)]
            quiet(monitor.main, arguments)
            quiet(monitor.main, arguments)
            text = out.read_text(encoding="utf-8")
            self.assertIn(f"YES at {16_000 * TPS:,}", text)
            self.assertIn("NOT REACHED", text)
            self.assertIn("not started", text)
            # candidate − ablation at the last step: (16000 − 17100) × 1e-5
            self.assertIn("-0.0110", text)
            history = (Path(directory) / "PROGRESS_history.md").read_text(encoding="utf-8")
            self.assertEqual(history.count("candidate_seed1337 step 250:"), 1)
            self.assertEqual(history.count("candidate_seed1337 TARGET:"), 1)
            self.assertEqual(history.count("\n- "), 2 * len(grid(16_500)) + 1)


if __name__ == "__main__":
    unittest.main()
