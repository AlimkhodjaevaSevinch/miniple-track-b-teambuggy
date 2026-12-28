"""Read a run's metrics.jsonl, including runs that were interrupted and resumed."""
from __future__ import annotations

import json
from pathlib import Path
import statistics

REFERENCE_TOKENS = 2_999_910_400  # the A budget and the B cap
TARGET_CE = 3.0081611946225166
# The pre-registered short plan (see submission/PROPOSAL.md).
SHORT_TRAIN_TOKENS = 2_703_360_000
SHORT_DECAY_START_TOKENS = 1_892_352_000
ARMS = {  # arm: (n-gram mode, uses the short plan)
    "control": ("off", False),
    "candidate": ("bigram", True),
    "ablation": ("off", True),
    "ablation_unigram": ("unigram", True),
}


class Run:
    """The curve keeps the latest record per step; the score counts every exposure.

    ``observations`` lists every scheduled validation in the order it happened,
    with the tokens consumed up to that moment (replayed tokens included) and the
    elapsed training seconds. A target crossing is judged on that list, so a
    restart can neither erase an earlier crossing nor hide its cost.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        metrics = self.path / "metrics.jsonl"
        if not metrics.is_file():
            raise FileNotFoundError(f"No metrics.jsonl in {self.path}")
        records = []
        for line in metrics.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # the trainer may still be appending the last line
        starts = [record for record in records if record["event"] == "start"]
        if not starts:
            raise ValueError(f"{metrics} has no start record")
        self.start = starts[0]
        self.schedule = self.start["schedule"]
        self.args = self.start["args"]
        self.config = self.start["model_config"]
        self.seed = int(self.args.get("seed", 1337))
        self.mode = self.config.get("ngram_mode", "off")
        self.value_residual = bool(self.config.get("value_residual", False))
        self.parameters = self.start.get("parameters")
        self.train: dict[int, dict] = {}
        self.validation: dict[int, dict] = {}
        self.observations: list[dict] = []
        self.target_events: list[dict] = []
        self.segments = 0
        self.seconds = 0.0
        self.replayed_tokens = 0
        self.complete = False
        segment_start = last_time = None
        last_step = 0
        for record in records:
            event = record["event"]
            if event == "start":
                if segment_start is not None:
                    self.seconds += last_time - segment_start
                    # Steps already logged beyond the resume point run again.
                    resume_at = int(record["step"])
                    self.replayed_tokens += max(0, last_step - resume_at) * self.tokens_per_step
                    for table in (self.train, self.validation):
                        for step in [s for s in table if s > resume_at]:
                            del table[step]
                    last_step = resume_at
                    self.complete = False
                segment_start = record["time_unix"]
                self.segments += 1
            elif event in ("train", "validation"):
                getattr(self, event)[record["step"]] = record
                last_step = max(last_step, record["step"])
                if event == "validation":
                    self.observations.append({
                        "step": record["step"], "loss": record["loss"],
                        "schedule_tokens": record["tokens"],
                        "consumed_tokens": record["tokens"] + self.replayed_tokens,
                        "seconds": self.seconds + record["time_unix"] - segment_start,
                    })
            elif event == "target_reached":
                self.target_events.append(record)
            elif event == "complete":
                self.complete = True
            last_time = record["time_unix"]
        self.seconds += last_time - segment_start
        self.last_time = last_time

    @property
    def tokens_per_step(self) -> int:
        return int(self.schedule["tokens_per_step"])

    @property
    def train_steps(self) -> int:
        return int(self.schedule.get("train_steps", self.schedule["total_steps"]))

    @property
    def decay_start_step(self) -> int:
        return int(self.schedule.get("lr_decay_start_step", self.schedule["stage1_steps"]))

    @property
    def planned_tokens(self) -> int:
        return self.train_steps * self.tokens_per_step

    @property
    def step(self) -> int:
        return max([0, *self.train, *self.validation])

    @property
    def consumed_tokens(self) -> int:
        return self.step * self.tokens_per_step + self.replayed_tokens

    def scheduled(self, step: int) -> bool:
        interval = int(self.args.get("eval_interval", 250))
        return step == self.train_steps or (interval > 0 and step % interval == 0)

    def crossing(self, target: float) -> dict | None:
        """First scheduled validation with CE <= target, with the one before it."""
        for index, point in enumerate(self.observations):
            if point["loss"] <= target and self.scheduled(point["step"]):
                earlier = [p for p in self.observations[:index] if p["step"] < point["step"]]
                return {**point, "preceding": earlier[-1] if earlier else None}
        return None

    def best(self) -> dict | None:
        return min(self.observations, key=lambda p: p["loss"]) if self.observations else None

    def final(self) -> dict | None:
        return self.validation.get(self.train_steps) if self.complete else None

    def tokens_per_second(self, last: int | None = None) -> float | None:
        steps = sorted(self.train)[-last:] if last else sorted(self.train)
        values = [self.train[s]["tokens_per_second"] for s in steps
                  if "tokens_per_second" in self.train[s]]
        return statistics.median(values) if values else None

    def peak_gib(self, key: str = "peak_allocated_gib") -> float | None:
        values = [record[key] for record in self.train.values() if key in record]
        return max(values) if values else None
