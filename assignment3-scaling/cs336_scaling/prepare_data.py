"""Prepare tokenized binary datasets for :mod:`cs336_scaling.train`.

This module intentionally has no third-party dependencies (no NumPy needed).
It converts UTF-8 text into a flat ``uint16`` token file that
:class:`cs336_scaling.dataset.TokenDataset` memory-maps for training.

The default tokenizer is byte-level (vocab size 256). If ``--eot-token`` is
given, occurrences of that string are encoded as a single extra token with id
256 (so use ``--vocab-size 257`` for training).
"""

from __future__ import annotations

import argparse
import os
from array import array
from pathlib import Path
from typing import Optional

FLUSH_EVERY = 1_000_000
BYTE_VOCAB_SIZE = 256
EOT_ID = 256


class _TokenWriter:
    def __init__(self, fout):
        self.fout = fout
        self.buf = array("H")
        self.count = 0

    def extend_bytes(self, data: bytes) -> None:
        if not data:
            return
        self.buf.extend(data)
        self.count += len(data)
        if len(self.buf) >= FLUSH_EVERY:
            self.flush()

    def append_id(self, token_id: int) -> None:
        if not 0 <= token_id <= 0xFFFF:
            raise ValueError(f"token id {token_id} does not fit in uint16")
        self.buf.append(token_id)
        self.count += 1
        if len(self.buf) >= FLUSH_EVERY:
            self.flush()

    def flush(self) -> None:
        if self.buf:
            self.buf.tofile(self.fout)
            self.buf = array("H")

    def close(self) -> None:
        self.flush()


def prepare_byte_data(
    input_path: str | os.PathLike,
    output_path: str | os.PathLike,
    *,
    eot_token: Optional[str] = None,
    max_chars: Optional[int] = None,
    val_fraction: float = 0.0,
    val_output_path: Optional[str | os.PathLike] = None,
    chunk_chars: int = 1 << 20,
) -> dict:
    """Encode *input_path* as UTF-8 bytes into a uint16 token file.

    Args:
        input_path: UTF-8 text file to encode.
        output_path: Destination token file (``uint16`` little/native-endian).
        eot_token: Optional string mapped to token id 256 instead of being
            encoded as bytes. Use this for TinyStories' ``<|endoftext|>``.
        max_chars: Optional cap on input characters (useful for quick subsets).
        val_fraction: If > 0, split off the final fraction of tokens into a
            validation file. The training tokens remain in *output_path*.
        val_output_path: Validation file path. Defaults to
            ``<output stem>.val<output suffix>``.
        chunk_chars: Number of characters read per chunk.

    Returns:
        A dict with ``tokens``, ``train_tokens``, ``val_tokens``, ``chars``,
        ``vocab_size``, ``output`` and ``val_output``.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not input_path.is_file():
        raise FileNotFoundError(f"input text file not found: {input_path}")
    if max_chars is not None and max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")

    eot_id = EOT_ID if eot_token else None
    vocab_size = BYTE_VOCAB_SIZE + (1 if eot_id is not None else 0)
    chars = 0
    leftover = ""

    with open(input_path, "r", encoding="utf-8", errors="ignore") as fin, open(
        output_path, "wb"
    ) as fout:
        writer = _TokenWriter(fout)
        try:
            while True:
                if max_chars is None:
                    to_read = chunk_chars
                else:
                    remaining = max_chars - chars
                    if remaining <= 0:
                        break
                    to_read = min(chunk_chars, remaining)

                chunk = fin.read(to_read)
                if not chunk:
                    break
                chars += len(chunk)

                if not eot_token:
                    writer.extend_bytes(chunk.encode("utf-8"))
                    continue

                buf = leftover + chunk
                start = 0
                while True:
                    idx = buf.find(eot_token, start)
                    if idx == -1:
                        break
                    part = buf[start:idx]
                    if part:
                        writer.extend_bytes(part.encode("utf-8"))
                    writer.append_id(eot_id)
                    start = idx + len(eot_token)
                leftover = buf[start:]

            if leftover:
                writer.extend_bytes(leftover.encode("utf-8"))
        finally:
            writer.close()

    total_tokens = writer.count
    if total_tokens == 0:
        raise ValueError("input produced zero tokens")

    val_path: Optional[Path] = None
    train_tokens = total_tokens
    val_tokens = 0

    if val_fraction > 0.0:
        val_tokens = int(total_tokens * val_fraction)
        if val_tokens <= 0 or val_tokens >= total_tokens:
            raise ValueError(
                f"val_fraction={val_fraction} gives invalid split for "
                f"{total_tokens} tokens"
            )
        if val_output_path is None:
            val_path = output_path.with_name(
                f"{output_path.stem}.val{output_path.suffix}"
            )
        else:
            val_path = Path(val_output_path)
        if val_path.resolve() == output_path.resolve():
            raise ValueError("val output path must differ from output path")
        val_path.parent.mkdir(parents=True, exist_ok=True)
        train_tokens = total_tokens - val_tokens
        _split_uint16_file(output_path, train_tokens, val_tokens, val_path)

    return {
        "tokens": total_tokens,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "chars": chars,
        "vocab_size": vocab_size,
        "output": str(output_path),
        "val_output": str(val_path) if val_path is not None else None,
    }


def _split_uint16_file(
    path: Path, train_tokens: int, val_tokens: int, val_path: Path
) -> None:
    """Keep the first *train_tokens* in *path* and move the rest to *val_path*."""
    tmp_path = path.with_name(path.name + ".train.tmp")
    val_bytes = val_tokens * 2
    copy_chunk = 8 << 20
    try:
        with open(path, "rb") as fin, open(tmp_path, "wb") as ftrain, open(
            val_path, "wb"
        ) as fval:
            remaining_train = train_tokens * 2
            while remaining_train > 0:
                data = fin.read(min(copy_chunk, remaining_train))
                if not data:
                    raise IOError("unexpected EOF while splitting token file")
                ftrain.write(data)
                remaining_train -= len(data)

            remaining_val = val_bytes
            while remaining_val > 0:
                data = fin.read(min(copy_chunk, remaining_val))
                if not data:
                    raise IOError("unexpected EOF while splitting token file")
                fval.write(data)
                remaining_val -= len(data)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare byte-level uint16 token data for LLM training."
    )
    parser.add_argument("--input", required=True, help="UTF-8 text file")
    parser.add_argument("--output", required=True, help="output uint16 token file")
    parser.add_argument(
        "--eot-token",
        default=None,
        help="string mapped to token id 256, e.g. '<|endoftext|>'",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="only encode the first N characters (for quick subsets)",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.0,
        help="fraction of tokens moved to a validation file (default: 0)",
    )
    parser.add_argument(
        "--val-output",
        default=None,
        help="validation token file path (default: <stem>.val<.bin>)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> dict:
    args = build_parser().parse_args(argv)
    stats = prepare_byte_data(
        args.input,
        args.output,
        eot_token=args.eot_token,
        max_chars=args.max_chars,
        val_fraction=args.val_fraction,
        val_output_path=args.val_output,
    )
    print(
        f"Wrote {stats['train_tokens']} train tokens -> {stats['output']}"
        + (
            f"; {stats['val_tokens']} val tokens -> {stats['val_output']}"
            if stats["val_output"]
            else ""
        )
    )
    print(
        f"vocab_size={stats['vocab_size']} "
        f"(use --vocab-size {stats['vocab_size']} when training)"
    )
    return stats


if __name__ == "__main__":
    main()
