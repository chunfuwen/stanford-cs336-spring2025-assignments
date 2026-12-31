"""
Demo: token embeddings using token IDs produced by our own trained BPE tokenizer.

Pipeline:
    1. Load the byte-level BPE tokenizer we trained (workspace/*.pkl by default).
    2. Tokenize some text with it -> token IDs.
    3. Look those IDs up with cs336_basics.modules.Embedding (no nn.Embedding).
    4. Compare forward output and weight gradients against torch.nn.Embedding.

Usage:
    python scripts/embedding_demo.py
    python scripts/embedding_demo.py --text "Once upon a time there was a cat."
    python scripts/embedding_demo.py --d-model 64 --seed 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

# Allow running this file directly from the repo root without installing.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cs336_basics.modules import Embedding
from cs336_basics.tokenizer import Tokenizer

EOT = "<|endoftext|>"
DEFAULT_VOCAB = _REPO_ROOT / "workspace" / "tinystories_bpe_vocab.pkl"
DEFAULT_MERGES = _REPO_ROOT / "workspace" / "tinystories_bpe_merges.pkl"
DEFAULT_TEXT = "Once upon a time, there was a little girl named Lily."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", default=str(DEFAULT_VOCAB), help="path to vocab .pkl")
    parser.add_argument("--merges", default=str(DEFAULT_MERGES), help="path to merges .pkl")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="text to tokenize")
    parser.add_argument("--d-model", type=int, default=32, help="embedding dimension")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu or cuda")
    parser.add_argument("--atol", type=float, default=1e-6, help="absolute tolerance")
    parser.add_argument("--rtol", type=float, default=1e-5, help="relative tolerance")
    args = parser.parse_args()

    device = torch.device(args.device)
    d_model = args.d_model
    text = args.text

    # ---- 1. Tokenize with our own trained BPE tokenizer -------------------
    tokenizer = Tokenizer.from_files(
        args.vocab,
        args.merges,
        special_tokens=[EOT],
    )
    vocab_size = len(tokenizer.vocab)

    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    roundtrip = decoded == text

    print("=== Tokenizer (self-produced tokenization) ===")
    print(f"vocab_size : {vocab_size}")
    print(f"text       : {text!r}")
    print(f"ids        : {ids}  ({len(ids)} tokens)")
    print(f"decoded    : {decoded!r}")
    print(f"roundtrip  : {roundtrip}")
    if not ids or not roundtrip:
        print("ERROR: tokenizer produced empty IDs or a non-roundtripping encoding.")
        return 1

    # Pair the text with a second TinyStories-style sentence to show a batch.
    # Both sequences are padded with the EOT token ID to the same length.
    batch_texts = [text, "Lily was a happy little girl."]
    batch_ids = [tokenizer.encode(t) for t in batch_texts]
    max_len = max(len(seq) for seq in batch_ids)
    eot_id = tokenizer.special_id[EOT]
    padded = [seq + [eot_id] * (max_len - len(seq)) for seq in batch_ids]
    token_ids = torch.tensor(padded, dtype=torch.long, device=device)  # (B, T)

    print()
    print("=== Tokenized batch ===")
    print(f"token_ids shape: {tuple(token_ids.shape)}  (batch={len(batch_texts)}, seq_len={max_len})")
    print(f"token_ids      : {token_ids.tolist()}")

    # ---- 2. Embed our token IDs with the custom Embedding -----------------
    torch.manual_seed(args.seed)
    mine = Embedding(vocab_size, d_model, device=device, dtype=torch.float32)
    ref = nn.Embedding(vocab_size, d_model, device=device, dtype=torch.float32)
    ref.load_state_dict(mine.state_dict())  # same weights for a fair comparison

    emb_mine = mine(token_ids)  # (B, T, d_model)
    emb_ref = ref(token_ids)    # (B, T, d_model)

    # ---- 3. Forward / gradient comparison against nn.Embedding -----------
    fwd_diff = (emb_mine - emb_ref).abs().max().item()
    fwd_ok = torch.allclose(emb_mine, emb_ref, atol=args.atol, rtol=args.rtol)

    grad_out = torch.randn_like(emb_mine)
    emb_mine.backward(grad_out)
    emb_ref.backward(grad_out)
    grad_diff = (mine.weight.grad - ref.weight.grad).abs().max().item()
    bwd_ok = torch.allclose(mine.weight.grad, ref.weight.grad, atol=args.atol, rtol=args.rtol)

    print()
    print("=== Embedding lookup (cs336_basics.modules.Embedding) ===")
    print(f"output shape   : {tuple(emb_mine.shape)}  (B, T, d_model)")
    print(f"fwd max diff   : {fwd_diff:.2e}  {'OK' if fwd_ok else 'FAIL'}")
    print(f"weight grad diff: {grad_diff:.2e}  {'OK' if bwd_ok else 'FAIL'}")
    print(f"embedding norm : min={emb_mine.norm(dim=-1).min().item():.4f} "
          f"mean={emb_mine.norm(dim=-1).mean().item():.4f} "
          f"max={emb_mine.norm(dim=-1).max().item():.4f}")

    ok = fwd_ok and bwd_ok
    print()
    print("All checks passed." if ok else "Some checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
