"""Generate text from a checkpoint trained with :mod:`cs336_scaling.train`."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Optional

import torch

from cs336_scaling.model import BasicsTransformerLM
from cs336_scaling.train import resolve_device


def load_vocab(pickle_path: str | Path) -> dict[int, bytes]:
    """Load an assignment-1 style ``{token_id: bytes}`` pickle for decoding."""
    with open(pickle_path, "rb") as f:
        vocab = pickle.load(f)
    if not isinstance(vocab, dict):
        raise ValueError("vocab pickle must contain a dict[id, bytes]")
    return vocab


def decode_ids(ids: list[int], vocab: Optional[dict[int, bytes]] = None) -> str:
    if not ids:
        return ""
    if vocab is None:
        parts = []
        for token_id in ids:
            token_id = int(token_id)
            if 0 <= token_id <= 255:
                parts.append(bytes([token_id]))
            elif token_id == 256:
                # Token id 256 is the optional EOT token from prepare_data.
                parts.append(b"<|endoftext|>")
            else:
                raise ValueError(
                    f"byte-level token id out of range: {token_id} "
                    "(provide --vocab-pkl for BPE vocabularies)"
                )
        data = b"".join(parts)
    else:
        missing = [i for i in ids if int(i) not in vocab]
        if missing:
            raise KeyError(f"token ids not in vocab: {missing[:5]}")
        data = b"".join(vocab[int(i)] for i in ids)
    return data.decode("utf-8", errors="replace")


def generate_ids(
    model: BasicsTransformerLM,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    device: str | torch.device = "cpu",
) -> list[int]:
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive when provided")

    model.eval()
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=eos_token_id,
    )
    return out[0].tolist()


def load_model_for_generation(
    checkpoint_dir: str | Path, device: str = "auto"
) -> tuple[BasicsTransformerLM, torch.device]:
    checkpoint_dir = Path(checkpoint_dir)
    if not (checkpoint_dir / "model_config.json").is_file():
        raise FileNotFoundError(
            f"missing model_config.json in checkpoint: {checkpoint_dir}"
        )
    if not (checkpoint_dir / "model.pt").is_file():
        raise FileNotFoundError(f"missing model.pt in checkpoint: {checkpoint_dir}")
    torch_device = resolve_device(device)
    model = BasicsTransformerLM.from_pretrained(str(checkpoint_dir))
    model.to(torch_device)
    model.eval()
    return model, torch_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate text from a BasicsTransformerLM checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="directory containing model_config.json and model.pt",
    )
    parser.add_argument(
        "--prompt",
        default="Once upon a time",
        help="UTF-8 prompt; encoded as bytes unless --prompt-ids is given",
    )
    parser.add_argument(
        "--prompt-ids",
        default=None,
        help="comma-separated token IDs (overrides --prompt)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--eos-token-id", type=int, default=None)
    parser.add_argument(
        "--vocab-pkl",
        default=None,
        help="optional pickle mapping token id -> bytes for BPE decoding",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Optional[list[str]] = None) -> str:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)

    model, device = load_model_for_generation(args.checkpoint, args.device)
    vocab = load_vocab(args.vocab_pkl) if args.vocab_pkl else None

    if args.prompt_ids:
        prompt_ids = [int(x.strip()) for x in args.prompt_ids.split(",") if x.strip()]
    else:
        prompt_ids = list(args.prompt.encode("utf-8"))
    if not prompt_ids:
        raise ValueError("prompt must contain at least one token")

    vocab_size = int(model.config["vocab_size"])
    bad = [i for i in prompt_ids if i < 0 or i >= vocab_size]
    if bad:
        raise ValueError(
            f"prompt token ids out of range [0, {vocab_size}): {bad[:5]}"
        )

    generated = generate_ids(
        model,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=args.eos_token_id,
        device=device,
    )
    full_ids = prompt_ids + generated
    text = decode_ids(full_ids, vocab)
    print(text)
    return text


if __name__ == "__main__":
    main()
