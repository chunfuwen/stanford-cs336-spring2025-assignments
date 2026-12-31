"""
Demo: a Linear layer implemented from scratch (no nn.Linear / F.linear)
versus torch.nn.Linear, on CPU.

The custom layer lives in cs336_basics.modules.Linear and stores its weight
as (d_out, d_in), applying x @ W.T via einsum.

Usage:
    python scripts/linear_demo.py
    python scripts/linear_demo.py --seed 1 --device cuda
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

from cs336_basics.modules import Linear


def compare(
    d_in: int,
    d_out: int,
    input_shape: tuple[int, ...],
    *,
    seed: int,
    device: torch.device,
    atol: float,
    rtol: float,
) -> bool:
    """Compare the custom Linear against nn.Linear(bias=False) on one shape."""
    torch.manual_seed(seed)

    # Two independent copies of the input so the two backward passes do not
    # accumulate gradients into the same tensor.
    x_ref = torch.randn(*input_shape, d_in, device=device, requires_grad=True)
    x_mine = x_ref.detach().clone().requires_grad_(True)

    ref = nn.Linear(d_in, d_out, bias=False, device=device)
    mine = Linear(d_in, d_out, device=device)

    # Load the reference weights so both layers compute the same function.
    mine.load_state_dict(ref.state_dict())

    # Forward pass.
    y_ref = ref(x_ref)
    y_mine = mine(x_mine)
    fwd_diff = (y_ref - y_mine).abs().max().item()
    fwd_ok = torch.allclose(y_mine, y_ref, atol=atol, rtol=rtol)

    # Backward pass: compare gradients w.r.t. the input and the weight.
    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_mine.backward(grad_out)
    x_grad_diff = (x_ref.grad - x_mine.grad).abs().max().item()
    w_grad_diff = (ref.weight.grad - mine.weight.grad).abs().max().item()
    bwd_ok = (
        torch.allclose(x_mine.grad, x_ref.grad, atol=atol, rtol=rtol)
        and torch.allclose(mine.weight.grad, ref.weight.grad, atol=atol, rtol=rtol)
    )

    print(
        f"  d_in={d_in:<3} d_out={d_out:<3} input={str(input_shape + (d_in,)):<16} "
        f"out={str(tuple(y_mine.shape)):<16} "
        f"fwd_max_diff={fwd_diff:.2e}  "
        f"x_grad_max_diff={x_grad_diff:.2e}  "
        f"w_grad_max_diff={w_grad_diff:.2e}  "
        f"{'OK' if fwd_ok and bwd_ok else 'FAIL'}"
    )

    return fwd_ok and bwd_ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device, e.g. cpu or cuda (default: cpu)",
    )
    parser.add_argument("--atol", type=float, default=1e-6, help="absolute tolerance")
    parser.add_argument("--rtol", type=float, default=1e-5, help="relative tolerance")
    args = parser.parse_args()

    device = torch.device(args.device)

    cases = [
        (4, 6, ()),          # single vector
        (4, 6, (3,)),        # batch of vectors
        (8, 16, (2, 5)),     # (batch, seq) -> (batch, seq, d_out)
        (8, 16, (2, 3, 5)),  # arbitrary leading dims
        (16, 8, (7,)),       # down-projection
    ]

    print("Comparing cs336_basics.modules.Linear vs nn.Linear(bias=False)")
    print(f"device={device} seed={args.seed} atol={args.atol} rtol={args.rtol}")
    print("weight shape: (d_out, d_in) for both implementations (no bias)")
    print()

    ok = True
    for i, (d_in, d_out, input_shape) in enumerate(cases):
        ok &= compare(
            d_in,
            d_out,
            input_shape,
            seed=args.seed + i,
            device=device,
            atol=args.atol,
            rtol=args.rtol,
        )

    print()
    print("All cases passed." if ok else "Some cases FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
