"""Memory-mapped token dataset and language-model batch sampling."""

from __future__ import annotations

import mmap
import os
from pathlib import Path
from typing import Optional

import torch

_DTYPE_INFO = {
    "uint8": ("B", 1),
    "uint16": ("H", 2),
    "uint32": ("I", 4),
}


class TokenDataset:
    """A read-only memory-mapped 1D array of token IDs.

    The token file should be a flat binary array of unsigned integers produced
    by :mod:`cs336_scaling.prepare_data` (or another tokenizer).
    """

    def __init__(self, path: str | os.PathLike, dtype: str = "uint16"):
        if dtype not in _DTYPE_INFO:
            raise ValueError(
                f"unsupported dtype {dtype!r}; choose from {sorted(_DTYPE_INFO)}"
            )
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"token file not found: {self.path}")
        code, itemsize = _DTYPE_INFO[dtype]
        self.dtype = dtype
        self.itemsize = itemsize
        size = self.path.stat().st_size
        if size == 0:
            raise ValueError(f"token file is empty: {self.path}")
        if size % itemsize != 0:
            raise ValueError(
                f"token file size {size} is not divisible by itemsize {itemsize}"
            )

        self._file = open(self.path, "rb")
        try:
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except BaseException:
            self._file.close()
            raise
        self._memoryview = memoryview(self._mm)
        self.tokens = self._memoryview.cast(code)
        self.length = len(self.tokens)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index):
        return self.tokens[index]

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self.tokens.release()
            except Exception:
                pass
            try:
                self._memoryview.release()
            except Exception:
                pass
            self._mm.close()
            self._mm = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "TokenDataset":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def get_batch(
    dataset: TokenDataset,
    batch_size: int,
    context_length: int,
    device: str | torch.device = "cpu",
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample contiguous (input, target) sequences from *dataset*.

    Returns:
        inputs: ``LongTensor`` of shape ``(batch_size, context_length)``
        targets: ``LongTensor`` of shape ``(batch_size, context_length)``,
            where ``targets[:, t]`` is the token following ``inputs[:, t]``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if context_length <= 0:
        raise ValueError(f"context_length must be positive, got {context_length}")
    n = len(dataset)
    if n <= context_length:
        raise ValueError(
            f"dataset too small: need > context_length tokens, got {n} "
            f"and context_length={context_length}"
        )

    starts = torch.randint(
        0,
        n - context_length,
        (batch_size,),
        generator=generator,
    ).tolist()

    tokens = dataset.tokens
    rows = [
        tokens[start : start + context_length + 1].tolist()
        for start in starts
    ]
    block = torch.tensor(rows, dtype=torch.long)
    inputs = block[:, :-1].to(device)
    targets = block[:, 1:].to(device)
    return inputs, targets
