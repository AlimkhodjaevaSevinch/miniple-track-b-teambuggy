"""GPU check: cached greedy decoding must agree with full recomputation.

Run on the RTX 3090 before showing any generated sample from an n-gram model
(it needs CUDA and FlashAttention, so it cannot run on a laptop CPU).

    python experiments/track_b/check_cached_generation.py \
        --checkpoint runs/track_b/candidate_seed1337/target_reached.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference import KVGenerator  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402

PROMPT = "The most important discovery was"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--new-tokens", type=int, default=32)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This check requires CUDA and FlashAttention")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "flash"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.to(device="cuda", dtype=torch.bfloat16).eval()
    tokenizer, _ = load_fixed_nanochat_tokenizer(ROOT / "baselines/validation")
    prompt = [tokenizer.token_to_id("<|bos|>")] + tokenizer.encode(PROMPT).ids
    ids = torch.tensor([prompt], device="cuda")
    # A small prefill chunk exercises the chunk boundary as well as decoding.
    generator = KVGenerator(model, 1, temperature=0, prefill_chunk_size=4,
                            compile_decode=False, cuda_graph=False)
    cached = generator.generate(ids, args.new_tokens)[0].tolist()
    stream, agreement, gaps = ids, 0, []
    with torch.inference_mode():
        for index in range(args.new_tokens):
            logits = model(stream, return_logits=True)["logits"][0, -1].float()
            best = int(logits.argmax())
            agreement += best == cached[index]
            gaps.append(float(logits[best] - logits[cached[index]]))
            # Teacher-force the cached token so one tie cannot cascade.
            stream = torch.cat((stream, torch.tensor([[cached[index]]], device="cuda")), dim=1)
    print(f"cached text: {tokenizer.decode(cached)!r}")
    print(f"greedy agreement: {agreement}/{args.new_tokens}; largest logit gap: {max(gaps):.4f}")
    # Kernel and precision differences allow only near-ties.
    if max(gaps) > 0.25:
        sys.exit("FAIL: cached decoding disagrees with full recomputation")
    print("PASS")


if __name__ == "__main__":
    main()
