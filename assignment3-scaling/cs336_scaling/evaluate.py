"""Evaluate a saved BasicsTransformerLM checkpoint on a token dataset."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Iterator, Optional

import torch
import torch.nn.functional as F

from cs336_scaling.dataset import TokenDataset
from cs336_scaling.model import BasicsTransformerLM
from cs336_scaling.train import resolve_device


def iter_eval_batches(
    dataset: TokenDataset,
    batch_size: int,
    context_length: int,
    max_tokens: Optional[int] = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield deterministic, non-overlapping (inputs, targets) evaluation batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    n = len(dataset)
    if n <= context_length:
        raise ValueError(
            f"dataset too small: need > context_length tokens, got {n} "
            f"and context_length={context_length}"
        )

    num_windows = (n - 1) // context_length
    if max_tokens is not None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        num_windows = min(num_windows, max_tokens // context_length)
    if num_windows <= 0:
        raise ValueError("no complete evaluation windows available")

    tokens = dataset.tokens
    starts = [i * context_length for i in range(num_windows)]
    for batch_start in range(0, len(starts), batch_size):
        chunk_starts = starts[batch_start : batch_start + batch_size]
        rows = [
            tokens[start : start + context_length + 1].tolist()
            for start in chunk_starts
        ]
        block = torch.tensor(rows, dtype=torch.long)
        yield block[:, :-1], block[:, 1:]


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint: str | Path,
    data_path: str | Path,
    *,
    batch_size: int = 8,
    context_length: Optional[int] = None,
    max_tokens: Optional[int] = None,
    device: str | torch.device = "auto",
    log_every: int = 0,
) -> dict:
    checkpoint = Path(checkpoint)
    data_path = Path(data_path)
    if not (checkpoint / "model_config.json").is_file():
        raise FileNotFoundError(
            f"missing model_config.json in checkpoint: {checkpoint}"
        )
    if not (checkpoint / "model.pt").is_file():
        raise FileNotFoundError(f"missing model.pt in checkpoint: {checkpoint}")

    torch_device = resolve_device(device) if isinstance(device, str) else device
    model = BasicsTransformerLM.from_pretrained(str(checkpoint))
    model.to(torch_device)
    model.eval()

    model_config = model.config
    vocab_size = int(model_config["vocab_size"])
    model_context_length = int(model_config["context_length"])
    if context_length is None:
        context_length = model_context_length
    if context_length > model_context_length:
        raise ValueError(
            f"context_length {context_length} exceeds model context length "
            f"{model_context_length}"
        )

    dataset = TokenDataset(data_path)
    total_loss = 0.0
    total_tokens = 0
    num_batches = 0
    start_time = time.time()
    try:
        for xb, yb in iter_eval_batches(
            dataset,
            batch_size=batch_size,
            context_length=context_length,
            max_tokens=max_tokens,
        ):
            xb = xb.to(torch_device)
            yb = yb.to(torch_device)
            logits = model(xb)
            loss_sum = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                yb.reshape(-1),
                reduction="sum",
            )
            total_loss += float(loss_sum.item())
            total_tokens += int(yb.numel())
            num_batches += 1
            if log_every > 0 and num_batches % log_every == 0:
                avg = total_loss / max(1, total_tokens)
                print(
                    f"batch={num_batches} tokens={total_tokens} "
                    f"loss={avg:.4f}",
                    flush=True,
                )
    finally:
        dataset.close()

    elapsed = max(time.time() - start_time, 1e-9)
    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss) if avg_loss < 700 else float("inf")
    result = {
        "checkpoint": str(checkpoint),
        "data": str(data_path),
        "batches": num_batches,
        "tokens": total_tokens,
        "context_length": context_length,
        "loss": avg_loss,
        "perplexity": ppl,
        "bits_per_token": avg_loss / math.log(2.0),
        "non_embedding_params": model.get_num_params(),
        "total_params": sum(p.numel() for p in model.parameters()),
        "elapsed_sec": elapsed,
        "tokens_per_sec": total_tokens / elapsed,
    }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a BasicsTransformerLM checkpoint on a token file."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="checkpoint directory with model_config.json and model.pt",
    )
    parser.add_argument("--data", required=True, help="validation uint16 token file")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="evaluation context length (default: model context_length)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="evaluate at most this many tokens (default: entire file)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--json-out", default=None, help="optional result JSON path")
    return parser


def main(argv: Optional[list[str]] = None) -> dict:
    args = build_parser().parse_args(argv)
    result = evaluate_checkpoint(
        args.checkpoint,
        args.data,
        batch_size=args.batch_size,
        context_length=args.context_length,
        max_tokens=args.max_tokens,
        device=args.device,
        log_every=args.log_every,
    )
    print(
        f"checkpoint={result['checkpoint']}\n"
        f"tokens={result['tokens']} batches={result['batches']}\n"
        f"val_loss={result['loss']:.4f} "
        f"val_ppl={result['perplexity']:.2f} "
        f"bits_per_token={result['bits_per_token']:.4f}\n"
        f"tokens/sec={result['tokens_per_sec']:.1f}"
    )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
