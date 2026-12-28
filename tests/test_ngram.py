"""Correctness checks for the causal hashed n-gram feature (CPU only)."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train
from inference import KVGenerator
from model import NGRAM_HASH_MULTIPLIER, MiniPLE, MiniPLEConfig, ngram_bucket_ids
from muon import MuonAdamW
from sampled_softmax import CandidateBuilder

REFERENCE_PARAMETERS = 146_496_016
NGRAM_PARAMETERS = 131_072 * 64 + 64 + 64 * 640  # table + RMSNorm + projection
VOCAB, BOS = 32, 0


def tiny(mode, **changes):
    values = dict(
        vocab_size=VOCAB, max_seq_len=16, n_layers=3, d_model=16, d_ff=32,
        n_heads=2, n_kv_heads=1, head_dim=8, local_window=4, attention_pattern="GGL",
        ple_dim=4, attn_backend="sdpa", loss_backend="chunked",
        ngram_mode=mode, ngram_buckets=256, ngram_dim=4, ngram_bos_id=BOS,
    )
    values.update(changes)
    return MiniPLEConfig(**values)


def build(mode, seed=1337, **changes):
    torch.manual_seed(seed)
    return MiniPLE(tiny(mode, **changes))


def activate(model, seed=7):
    """Give every zero-initialized path weight so that a dependency becomes visible."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 2 and not parameter.any():
                parameter.normal_(0.0, 0.2, generator=generator)
    return model


def tokens(seed, batch=2, length=16, low=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(low, VOCAB, (batch, length), generator=generator)


def ids(input_ids, mode="bigram", previous=None):
    return ngram_bucket_ids(input_ids, previous, VOCAB, 256, BOS, mode)


class ParameterInventoryTests(unittest.TestCase):
    def count(self, mode):
        with torch.device("meta"):
            return MiniPLE(MiniPLEConfig(ngram_mode=mode)).num_parameters()

    def test_default_configuration_is_the_unchanged_reference(self):
        self.assertEqual(MiniPLEConfig().ngram_mode, "off")
        self.assertEqual(self.count("off"), REFERENCE_PARAMETERS)

    def test_candidate_and_ablation_have_identical_in_band_counts(self):
        expected = REFERENCE_PARAMETERS + NGRAM_PARAMETERS
        self.assertEqual(expected, 154_925_648)
        for mode in ("bigram", "unigram"):
            self.assertEqual(self.count(mode), expected)
        train.check_parameter_band(expected)

    def test_band_rejects_an_oversized_table(self):
        with torch.device("meta"):
            model = MiniPLE(MiniPLEConfig(ngram_mode="bigram", ngram_buckets=262_144))
        with self.assertRaisesRegex(ValueError, "outside the course band"):
            train.check_parameter_band(model.num_parameters())


class PairedInitializationTests(unittest.TestCase):
    def test_shared_tensors_rng_state_and_outputs_match_the_control(self):
        control = build("off")
        control_rng = torch.get_rng_state()
        for mode in ("bigram", "unigram"):
            with self.subTest(mode=mode):
                model = build(mode)
                self.assertTrue(torch.equal(torch.get_rng_state(), control_rng))
                state = model.state_dict()
                for name, value in control.state_dict().items():
                    self.assertTrue(torch.equal(value, state[name]), name)
                self.assertEqual(
                    sorted(set(state) - set(control.state_dict())),
                    ["ngram.norm.weight", "ngram.proj.weight", "ngram.table.weight"])
                x = tokens(1)
                with torch.no_grad():
                    expected = control(x, return_logits=True)["logits"]
                    actual = model(x, return_logits=True)["logits"]
                self.assertTrue(torch.equal(expected, actual))

    def test_candidate_and_ablation_start_from_identical_tensors(self):
        first, second = build("bigram").state_dict(), build("unigram").state_dict()
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]), name)

    def test_feature_is_connected_once_the_projection_is_nonzero(self):
        model = activate(build("bigram"))
        x = tokens(2)
        with torch.no_grad():
            with_feature = model(x, return_logits=True)["logits"]
            model.ngram.proj.weight.zero_()
            without = model(x, return_logits=True)["logits"]
        self.assertFalse(torch.allclose(with_feature, without))


class CausalityTests(unittest.TestCase):
    def test_future_tokens_never_change_earlier_logits(self):
        for mode in ("bigram", "unigram"):
            model = activate(build(mode)).eval()
            x = tokens(3)
            for cut in (1, 5, 11, 15):
                with self.subTest(mode=mode, cut=cut):
                    y = x.clone()
                    y[:, cut:] = (y[:, cut:] - 1 + 7) % (VOCAB - 1) + 1
                    self.assertTrue((y[:, cut:] != x[:, cut:]).all())
                    with torch.no_grad():
                        a = model(x, return_logits=True)["logits"]
                        b = model(y, return_logits=True)["logits"]
                    torch.testing.assert_close(a[:, :cut], b[:, :cut], rtol=0, atol=1e-6)
                    self.assertFalse(torch.allclose(a[:, cut:], b[:, cut:]))

    def test_bucket_at_t_reads_only_t_minus_1_and_t(self):
        x = tokens(4)
        base = ids(x)
        for changed in range(x.size(1)):
            y = x.clone()
            y[:, changed] = (y[:, changed] % (VOCAB - 1)) + 1
            differs = (ids(y) != base).any(dim=0).nonzero().flatten().tolist()
            allowed = {changed, changed + 1} & set(range(x.size(1)))
            self.assertTrue(set(differs) <= allowed, (changed, differs))
            self.assertIn(changed, differs)


class MechanismTests(unittest.TestCase):
    """The candidate sees the previous token; the ablation must not."""

    def test_only_the_bigram_arm_depends_on_the_previous_token(self):
        x = torch.tensor([[5, 9, 3], [6, 9, 3]])
        self.assertNotEqual(ids(x)[0, 1].item(), ids(x)[1, 1].item())
        self.assertEqual(ids(x)[0, 2].item(), ids(x)[1, 2].item())
        unigram = ids(x, "unigram")
        self.assertEqual(unigram[0, 1].item(), unigram[1, 1].item())

    def test_unigram_bucket_is_a_function_of_the_current_token_alone(self):
        x = tokens(5, batch=8)
        unigram = ids(x, "unigram")
        table = {}
        for token, bucket in zip(x.flatten().tolist(), unigram.flatten().tolist()):
            self.assertEqual(table.setdefault(token, bucket), bucket)
        # A supplied previous token must be ignored by the ablation.
        self.assertTrue(torch.equal(ids(x, "unigram", torch.full((8, 1), 3)), unigram))

    def test_document_start_hides_the_preceding_document(self):
        x = torch.tensor([[5, BOS, 3], [6, BOS, 3]])
        result = ids(x)
        self.assertEqual(result[0, 1].item(), result[1, 1].item())
        # The token after BOS keeps "start of document" as its context.
        self.assertEqual(result[0, 2].item(), result[1, 2].item())
        self.assertNotEqual(result[0, 2].item(), ids(torch.tensor([[7, 3]]))[0, 1].item())
        # The first row position means the same "no previous token".
        self.assertEqual(ids(torch.tensor([[BOS]]))[0, 0].item(), result[0, 1].item())

    def test_chunked_decoding_matches_the_full_sequence(self):
        x = tokens(6, low=0)
        full = ids(x)
        for split in (1, 7, 15):
            joined = torch.cat((ids(x[:, :split]),
                                ids(x[:, split:], previous=x[:, split - 1:split])), dim=1)
            self.assertTrue(torch.equal(joined, full), split)


class PremiseTests(unittest.TestCase):
    """The hypothesis rests on this property of the reference architecture."""

    def first_block_output(self, mode, input_ids):
        model = activate(build(mode)).eval()
        captured = []
        handle = model.blocks[0].register_forward_hook(
            lambda module, inputs, output: captured.append(output))
        with torch.no_grad():
            model(input_ids, return_logits=True)
        handle.remove()
        return captured[0][:, -1]

    def test_first_global_nope_block_cannot_tell_which_token_came_last(self):
        # Same current token, same set of earlier tokens, different order.
        first = torch.tensor([[3, 4, 5, 6, 7]])
        swapped = torch.tensor([[3, 4, 6, 5, 7]])
        torch.testing.assert_close(self.first_block_output("off", first),
                                   self.first_block_output("off", swapped))
        torch.testing.assert_close(self.first_block_output("unigram", first),
                                   self.first_block_output("unigram", swapped))
        self.assertFalse(torch.allclose(self.first_block_output("bigram", first),
                                        self.first_block_output("bigram", swapped)))


class HashTests(unittest.TestCase):
    def test_int64_arithmetic_matches_unbounded_integers(self):
        vocab, buckets = 32_768, 131_072
        pairs = [(0, 0), (32_767, 32_767), (32_768, 32_767), (12_345, 678), (1, 32_758)]
        x = torch.tensor([[current] for _, current in pairs])
        previous = torch.tensor([[prior] for prior, _ in pairs])
        actual = ngram_bucket_ids(x, previous, vocab, buckets, 32_759).flatten().tolist()
        expected = [(((p * (vocab + 1) + c) * NGRAM_HASH_MULTIPLIER) % 2**32) >> (32 - 17)
                    for p, c in pairs]
        self.assertEqual(actual, expected)

    def test_buckets_are_in_range_and_evenly_loaded(self):
        generator = torch.Generator().manual_seed(1)
        x = torch.randint(0, 32_759, (1, 2_000_000), generator=generator)
        result = ngram_bucket_ids(x, None, 32_768, 131_072, 32_759)
        self.assertGreaterEqual(result.min().item(), 0)
        self.assertLess(result.max().item(), 131_072)
        load = torch.bincount(result.flatten(), minlength=131_072).float()
        # About 15 random pairs per bucket: a Poisson-like spread, no hot spots.
        self.assertLess((load == 0).float().mean().item(), 0.001)
        self.assertLess(load.max().item(), 3.0 * load.mean().item())
        self.assertAlmostEqual((load.var() / load.mean()).item(), 1.0, delta=0.15)


class TrainingPathTests(unittest.TestCase):
    def test_gradients_reach_the_projection_then_the_table(self):
        model = build("bigram")
        optimizer = MuonAdamW(model, lr=1e-2, muon_lr=1e-2, weight_decay=0.1, betas=(0.9, 0.95))
        x, y = tokens(8), tokens(9)
        model(x, y).backward()
        self.assertGreater(model.ngram.proj.weight.grad.abs().sum().item(), 0)
        # Zero projection at step 0 blocks the table gradient, as designed.
        self.assertEqual(model.ngram.table.weight.grad.abs().sum().item(), 0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model(x, y).backward()
        self.assertGreater(model.ngram.table.weight.grad.abs().sum().item(), 0)

    def test_optimizer_groups_place_each_new_tensor_once(self):
        model = build("bigram")
        optimizer = MuonAdamW(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
        muon, adamw = (group["param_names"] for group in optimizer.param_groups)
        self.assertIn("ngram.proj.weight", muon)
        self.assertIn("ngram.table.weight", adamw)
        self.assertIn("ngram.norm.weight", adamw)
        self.assertEqual(len(muon) + len(adamw), len(list(model.parameters())))

    def test_validation_loss_is_the_direct_full_vocabulary_next_token_ce(self):
        model = activate(build("bigram", max_seq_len=8))
        stream = np.random.default_rng(3).integers(0, VOCAB, 33).astype(np.uint16)
        x = torch.from_numpy(stream[:32].astype(np.int64)).reshape(4, 8)
        y = torch.from_numpy(stream[1:33].astype(np.int64)).reshape(4, 8)
        with torch.no_grad():
            logits = model(x, return_logits=True)["logits"]
            direct = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1)).item()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            path = Path(directory) / "val.bin"
            stream.tofile(path)
            for batch in (1, 3, 4):
                loader = train.MemmapTokenLoader(path, batch, 8, torch.device("cpu"), seed=1)
                value = train.evaluate(model, loader, 4, torch.device("cpu"), torch.float32)
                self.assertAlmostEqual(value, direct, places=5)
                del loader

    def test_sampled_softmax_with_the_whole_vocabulary_equals_full_softmax(self):
        model = activate(build("bigram"))
        x, y = tokens(10), tokens(11)
        candidates = torch.arange(VOCAB)
        torch.testing.assert_close(
            model(x, y, sampled_candidates=candidates, sampled_targets=y), model(x, y))
        builder = CandidateBuilder(VOCAB, candidate_counts=(16, 24), negative_stride=5)
        chosen, positions, count = builder.build(24, y.numpy())
        self.assertEqual(count, 24)
        loss = model(x, y, sampled_candidates=torch.from_numpy(chosen),
                     sampled_targets=torch.from_numpy(positions))
        self.assertTrue(torch.isfinite(loss))


class SerializationTests(unittest.TestCase):
    def test_config_and_weights_round_trip(self):
        model = activate(build("bigram"))
        restored = MiniPLE(MiniPLEConfig.from_checkpoint(asdict(model.cfg)))
        restored.load_state_dict(model.state_dict(), strict=True)
        x, y = tokens(12), tokens(13)
        self.assertEqual(model(x, y).item(), restored(x, y).item())

    def test_checkpoint_without_ngram_fields_loads_as_the_reference(self):
        legacy = {name: value for name, value in asdict(MiniPLEConfig()).items()
                  if not name.startswith("ngram_")}
        self.assertEqual(MiniPLEConfig.from_checkpoint(legacy).ngram_mode, "off")

    def test_historical_baseline_metrics_config_is_still_accepted(self):
        import json
        first = (ROOT / "baselines/3b/metrics.jsonl").read_text(encoding="utf-8").splitlines()
        start = next(record for record in map(json.loads, first) if record["event"] == "start")
        self.assertEqual(MiniPLEConfig.from_checkpoint(start["model_config"]).ngram_mode, "off")

    def test_invalid_settings_are_rejected(self):
        for changes in ({"ngram_buckets": 100}, {"ngram_buckets": 1}, {"ngram_dim": 0},
                        {"ngram_bos_id": VOCAB}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                MiniPLE(tiny("bigram", **changes))
        with self.assertRaises(ValueError):
            MiniPLE(tiny("trigram"))
        # A reference model does not care about unused n-gram settings.
        MiniPLE(tiny("off", ngram_buckets=100))

    def test_resume_must_name_the_checkpoint_architecture(self):
        args = argparse.Namespace(ngram_mode="bigram", ngram_buckets=256, ngram_dim=4)
        train.check_resume_ngram(tiny("bigram"), args)
        for changed in ({"ngram_mode": "unigram"}, {"ngram_buckets": 512}, {"ngram_dim": 8}):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "mismatch"):
                train.check_resume_ngram(tiny("bigram"), argparse.Namespace(**{**vars(args), **changed}))
        train.check_resume_ngram(tiny("off"), argparse.Namespace(
            ngram_mode="off", ngram_buckets=1, ngram_dim=1))

    def test_command_line_defaults_to_the_reference(self):
        original = sys.argv
        try:
            sys.argv = ["train.py", "--data-dir", "unused"]
            args = train.parse_args()
        finally:
            sys.argv = original
        self.assertEqual((args.ngram_mode, args.ngram_buckets, args.ngram_dim),
                         ("off", 131_072, 64))
        # The launcher's literal defaults and the model's must stay in step.
        self.assertEqual((MiniPLEConfig.ngram_buckets, MiniPLEConfig.ngram_dim),
                         (args.ngram_buckets, args.ngram_dim))


class CachedGenerationPlumbingTests(unittest.TestCase):
    """KVGenerator needs CUDA to run kernels; here only its token bookkeeping runs."""

    def run_generator(self, uses_ngram):
        calls = []

        def forward(chunk, cache, lengths, *previous):
            calls.append((chunk.clone(), previous[0].clone() if previous else None))
            logits = torch.zeros(chunk.size(0), VOCAB)
            logits[torch.arange(chunk.size(0)), (chunk[:, -1] + 1) % VOCAB] = 1.0
            return logits

        class Model:
            cfg = tiny("bigram" if uses_ngram else "off")
            forward_cached = staticmethod(forward)

        generator = object.__new__(KVGenerator)
        generator.model = Model()
        generator.batch_size, generator.temperature = 1, 0
        generator.prefill_chunk_size = 3
        generator.uses_ngram = uses_ngram
        generator.token = torch.zeros((1, 1), dtype=torch.long)
        generator.previous = torch.full((1, 1), 99)
        generator.lengths = torch.zeros(1, dtype=torch.int32)
        generator.cache, generator.graph, generator.prepared = [], None, True
        generator.decode = forward
        prompt = torch.tensor([[4, 5, 6, 7, 8]])
        output = generator.generate(prompt, 4)
        return prompt, output, calls

    def test_every_chunk_receives_the_token_before_it(self):
        prompt, output, calls = self.run_generator(True)
        self.assertEqual(output.tolist(), [[9, 10, 11, 12]])
        stream = torch.cat((prompt, output), dim=1)[0].tolist()
        position = 0
        for chunk, previous in calls:
            self.assertEqual(chunk[0].tolist(), stream[position:position + chunk.size(1)])
            expected = VOCAB if position == 0 else stream[position - 1]
            self.assertEqual(previous.item(), expected, position)
            position += chunk.size(1)
        # A second request must not inherit the previous request's last token.
        self.assertEqual(calls[0][1].item(), VOCAB)

    def test_reference_model_keeps_the_original_call_signature(self):
        _, output, calls = self.run_generator(False)
        self.assertEqual(output.tolist(), [[9, 10, 11, 12]])
        self.assertTrue(all(previous is None for _, previous in calls))


if __name__ == "__main__":
    unittest.main()
