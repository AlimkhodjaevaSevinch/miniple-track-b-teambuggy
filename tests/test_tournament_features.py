"""Unit tests for the Track B tournament mechanisms (CPU only)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/track_b"))

import analyze  # noqa: E402
import model as model_mod  # noqa: E402
import train  # noqa: E402
from attention_sinks import sdpa_attention_with_sink  # noqa: E402
from model import MiniPLE, MiniPLEConfig, trigram_bucket_ids  # noqa: E402
from muon import MuonAdamW  # noqa: E402
from runlog import REFERENCE_TOKENS, SHORT_DECAY_START_TOKENS, SHORT_TRAIN_TOKENS, TARGET_CE  # noqa: E402
from tournament import CONTENDERS  # noqa: E402

VOCAB, BOS = 32, 0


def _tiny_cfg(**overrides) -> MiniPLEConfig:
    vals = dict(
        vocab_size=VOCAB,
        max_seq_len=16,
        n_layers=3,
        d_model=16,
        d_ff=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        local_window=4,
        attention_pattern="GGL",
        ple_dim=4,
        attn_backend="sdpa",
        loss_backend="chunked",
        ngram_buckets=256,
        ngram_dim=4,
        ngram_bos_id=BOS,
    )
    vals.update(overrides)
    return MiniPLEConfig(**vals)


class WsdSqrtTests(unittest.TestCase):
    def test_sqrt_decay_shape(self):
        total, stage1, warmup = 100, 60, 10
        # Warmup and stable phases must match linear exactly.
        for step in (0, 5, 9, 10, 35, 59, 60, 99):
            lin = train.wsd_lr(step, total, stage1, 1.0, warmup, decay_shape="linear")
            sqr = train.wsd_lr(step, total, stage1, 1.0, warmup, decay_shape="sqrt")
            if step <= stage1:
                self.assertAlmostEqual(lin, sqr, places=12)
            elif step == total - 1:
                self.assertAlmostEqual(lin, 0.0, places=12)
                self.assertAlmostEqual(sqr, 0.0, places=12)
            else:
                self.assertLess(sqr, lin)


class GlobalRopeTests(unittest.TestCase):
    def test_global_rope_distinguishes_prefix_order_at_block_0(self):
        torch.manual_seed(1337)
        m_nope = MiniPLE(_tiny_cfg(global_nope=True))
        torch.manual_seed(1337)
        m_rope = MiniPLE(_tiny_cfg(global_nope=False))
        for m in (m_nope, m_rope):
            with torch.no_grad():
                m.blocks[0].attn.out_proj.weight.normal_(0.0, 0.2)
        self.assertIsNone(m_nope.blocks[0].attn.rope)
        self.assertIsNotNone(m_rope.blocks[0].attn.rope)
        self.assertIsNotNone(m_rope.blocks[1].attn.rope)

        a = torch.tensor([[1, 2, 3, 4]])
        b = torch.tensor([[3, 1, 2, 4]])
        with torch.no_grad():
            h_nope_a = m_nope.blocks[0](m_nope.token_embedding(a), torch.zeros(1, 4, 4), m_nope.local_mask[:4, :4])
            h_nope_b = m_nope.blocks[0](m_nope.token_embedding(b), torch.zeros(1, 4, 4), m_nope.local_mask[:4, :4])
            h_rope_a = m_rope.blocks[0](m_rope.token_embedding(a), torch.zeros(1, 4, 4), m_rope.local_mask[:4, :4])
            h_rope_b = m_rope.blocks[0](m_rope.token_embedding(b), torch.zeros(1, 4, 4), m_rope.local_mask[:4, :4])
        self.assertTrue(torch.allclose(h_nope_a[:, -1], h_nope_b[:, -1], atol=1e-6))
        self.assertGreater((h_rope_a[:, -1] - h_rope_b[:, -1]).abs().max().item(), 1e-4)


class ValueResidualTests(unittest.TestCase):
    def test_zero_init_equivalence_param_count_and_optimizer_group(self):
        torch.manual_seed(1337)
        ref = MiniPLE(_tiny_cfg(value_residual=False))
        torch.manual_seed(1337)
        vr = MiniPLE(_tiny_cfg(value_residual=True))

        self.assertEqual(vr.num_parameters() - ref.num_parameters(), _tiny_cfg().n_layers - 1)
        x = torch.randint(1, VOCAB, (2, 8))
        with torch.no_grad():
            out_ref = ref(x, return_logits=True)["logits"]
            out_vr = vr(x, return_logits=True)["logits"]
        self.assertTrue(torch.equal(out_ref, out_vr))

        opt = MuonAdamW(vr, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
        aux_names = set(opt.param_groups[1]["param_names"])
        self.assertIn("blocks.1.attn.v_lambda", aux_names)
        self.assertIn("blocks.2.attn.v_lambda", aux_names)

        # Activate residual projections so gradients reach v_lambda.
        with torch.no_grad():
            for blk in vr.blocks:
                blk.attn.out_proj.weight.normal_(0.0, 0.2)
        y = torch.randint(1, VOCAB, (2, 8))
        loss = vr(x, y)
        loss.backward()
        self.assertIsNotNone(vr.blocks[1].attn.v_lambda.grad)
        self.assertGreater(vr.blocks[1].attn.v_lambda.grad.abs().item(), 0.0)


class BigramTrigramTests(unittest.TestCase):
    def test_causality_bos_masking_and_no_overflow(self):
        with torch.device("meta"):
            m_bi = MiniPLE(MiniPLEConfig(ngram_mode="bigram"))
            m_bt = MiniPLE(MiniPLEConfig(ngram_mode="bigram_trigram"))
        self.assertEqual(m_bi.num_parameters(), m_bt.num_parameters())

        torch.manual_seed(1337)
        ref = MiniPLE(_tiny_cfg(ngram_mode="off"))
        torch.manual_seed(1337)
        bt = MiniPLE(_tiny_cfg(ngram_mode="bigram_trigram"))
        x = torch.tensor([[1, 2, 3, BOS, 5, 6, 7, 8]])
        with torch.no_grad():
            self.assertTrue(torch.equal(
                ref(x, return_logits=True)["logits"],
                bt(x, return_logits=True)["logits"],
            ))
            bt.ngram.proj.weight.normal_(0.0, 0.2)
            # Mutating future tokens beyond t=4 must not alter logits <= t=4.
            x_fut = x.clone()
            x_fut[:, 5:] = 9
            l1 = bt(x, return_logits=True)["logits"][:, :5]
            l2 = bt(x_fut, return_logits=True)["logits"][:, :5]
            self.assertTrue(torch.allclose(l1, l2, atol=1e-6))

        # BOS at index 3 must hide tokens 1 and 2 from index 4 (5).
        x_alt = torch.tensor([[11, 12, 13, BOS, 5, 6, 7, 8]])
        b_orig = trigram_bucket_ids(x, None, VOCAB, 128, BOS)
        b_alt = trigram_bucket_ids(x_alt, None, VOCAB, 128, BOS)
        self.assertEqual(b_orig[0, 4].item(), b_alt[0, 4].item())
        self.assertTrue(((b_orig >= 128) & (b_orig < 256)).all())

        # Max vocab id must not overflow signed int64 hash.
        full_v = 32_768
        big = torch.full((1, 4), full_v - 1, dtype=torch.int64)
        out = trigram_bucket_ids(big, None, full_v, 65_536, 32_759)
        self.assertTrue(((out >= 65_536) & (out < 131_072)).all())


class MtpTests(unittest.TestCase):
    def test_training_grads_bos_mask_and_eval_purity(self):
        torch.manual_seed(1337)
        m_plain = MiniPLE(_tiny_cfg(mtp_weight=0.0))
        torch.manual_seed(1337)
        m_mtp = MiniPLE(_tiny_cfg(mtp_weight=0.3))
        self.assertIsNotNone(m_mtp.mtp)

        x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        y = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])
        m_plain.eval()
        m_mtp.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(m_plain(x, y), m_mtp(x, y), atol=1e-6))

        m_mtp.train()
        loss = m_mtp(x, y)
        loss.backward()
        self.assertGreater(m_mtp.mtp.proj.weight.grad.abs().max().item(), 0.0)

        # If all pairs cross BOS, valid mask is empty and train loss equals plain loss.
        y_bos = torch.full((1, 8), BOS, dtype=torch.int64)
        m_plain.train()
        with torch.no_grad():
            self.assertTrue(torch.allclose(m_plain(x, y_bos), m_mtp(x, y_bos), atol=1e-6))


class TournamentParameterBandTests(unittest.TestCase):
    def test_all_contenders_inside_course_parameter_band(self):
        for name, spec in CONTENDERS.items():
            with self.subTest(contender=name):
                cfg = MiniPLEConfig(
                    ngram_mode=spec.ngram_mode,
                    global_nope=spec.global_nope,
                    value_residual=spec.value_residual,
                    mtp_weight=spec.mtp_weight,
                )
                with torch.device("meta"):
                    params = MiniPLE(cfg).num_parameters()
                train.check_parameter_band(params)


class ValueResidualIntegrationTests(unittest.TestCase):
    def test_value_residual_cached_decoding_matches_full_forward(self):
        cfg = _tiny_cfg(value_residual=True)
        torch.manual_seed(1337)
        m = MiniPLE(cfg).eval()
        with torch.no_grad():
            for idx, blk in enumerate(m.blocks):
                blk.attn.out_proj.weight.normal_(0.0, 0.2)
                if idx > 0:
                    blk.attn.v_lambda.fill_(0.4 * idx)

        def cpu_cached_attention(q, k, v, key_cache, value_cache, lengths,
                                 sink_logits, window_left=-1, rotary_cos=None, rotary_sin=None):
            b, t, h_q, d = q.shape
            h_kv = k.size(2)
            start = int(lengths.item())
            end = start + t
            if rotary_cos is not None and rotary_sin is not None:
                cos = rotary_cos[start:end].to(device=q.device, dtype=q.dtype)[None, :, None, :]
                sin = rotary_sin[start:end].to(device=q.device, dtype=q.dtype)[None, :, None, :]

                def apply_rope(ten):
                    ev, od = ten[..., 0::2], ten[..., 1::2]
                    return torch.stack((ev * cos - od * sin, ev * sin + od * cos), dim=-1).flatten(-2)

                q = apply_rope(q)
                k = apply_rope(k)
            key_cache[:, start:end] = k
            value_cache[:, start:end] = v
            k_all = key_cache[:, :end].transpose(1, 2).repeat_interleave(h_q // h_kv, dim=1)
            v_all = value_cache[:, :end].transpose(1, 2).repeat_interleave(h_q // h_kv, dim=1)
            i = torch.arange(start, end, device=q.device)[:, None]
            j = torch.arange(0, end, device=q.device)[None, :]
            mask = (j <= i) if window_left < 0 else ((j <= i) & ((i - j) <= window_left))
            out = sdpa_attention_with_sink(q.transpose(1, 2), k_all, v_all, sink_logits, mask=mask)
            return out.transpose(1, 2).contiguous()

        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
        with torch.no_grad():
            full_logits = m(tokens, return_logits=True)["logits"]
            shape = (1, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
            cache = [(torch.zeros(shape), torch.zeros(shape)) for _ in m.blocks]
            lengths = torch.zeros(1, dtype=torch.int32)
            with mock.patch.object(model_mod, "cached_attention_with_sink", cpu_cached_attention):
                prefill_logits = m.forward_cached(tokens[:, :4], cache, lengths)
                step5_logits = m.forward_cached(tokens[:, 4:5], cache, lengths)
                step6_logits = m.forward_cached(tokens[:, 5:6], cache, lengths)
                step7_logits = m.forward_cached(tokens[:, 6:7], cache, lengths)

        torch.testing.assert_close(prefill_logits, full_logits[:, 3], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(step5_logits, full_logits[:, 4], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(step6_logits, full_logits[:, 5], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(step7_logits, full_logits[:, 6], atol=1e-5, rtol=1e-5)

    def test_analyze_accepts_value_residual_candidate(self):
        tps = 163_840
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            specs = [
                ("control", 18_310, 12_817, 146_496_016, False, 17_500),
                ("candidate", 16_500, 11_550, 146_496_033, True, 15_000),
                ("ablation", 16_500, 11_550, 146_496_016, False, None),
            ]
            paths = {}
            for arm, steps, cooldown, params, vr, cross in specs:
                arm_dir = root / f"{arm}_seed1337"
                arm_dir.mkdir(parents=True)
                schedule = {
                    "data_fingerprint": "fp", "micro_batch": 20, "grad_accum": 4,
                    "seq_len": 2048, "tokens_per_step": tps, "stage1_steps": 12_817,
                    "decay_steps": 5_493, "mix_start_steps": 9_155, "total_steps": 18_310,
                    "warmup_steps": 62, "lr": 6e-4, "sampled_softmax": "pr360",
                    "full_softmax_at_decay": True, "data_mix_patterns": {},
                    "dtype": "torch.bfloat16", "train_steps": steps,
                    "lr_decay_start_step": cooldown,
                }
                start = {
                    "time_unix": 0.0, "event": "start", "step": 0, "schedule": schedule,
                    "args": {"seed": 1337, "lr": 6e-4, "eval_sequences": 128,
                             "eval_interval": 250, "target_loss": TARGET_CE},
                    "model_config": {"ngram_mode": "off", "value_residual": vr},
                    "parameters": params,
                }
                grid = sorted({*range(250, steps + 1, 250), steps})
                records = [start]
                for s in grid:
                    ref = cross if cross is not None else steps + 500
                    records.append({
                        "time_unix": float(s), "event": "validation", "step": s,
                        "tokens": s * tps, "loss": TARGET_CE + (ref - s) * 1e-5,
                    })
                records.append({"time_unix": steps + 1.0, "event": "complete", "step": steps})
                (arm_dir / "metrics.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
                )
                paths[arm] = arm_dir

            out_dir = root / "out"
            summary = analyze.main([
                "--control", str(paths["control"]),
                "--candidate", str(paths["candidate"]),
                "--ablation", str(paths["ablation"]),
                "--out", str(out_dir),
            ])
            self.assertEqual(summary["overall_verdict"], "supported")
            self.assertEqual(SHORT_TRAIN_TOKENS, 16_500 * tps)
            self.assertEqual(SHORT_DECAY_START_TOKENS, 11_550 * tps)
            self.assertEqual(REFERENCE_TOKENS, 18_310 * tps)


if __name__ == "__main__":
    unittest.main()
