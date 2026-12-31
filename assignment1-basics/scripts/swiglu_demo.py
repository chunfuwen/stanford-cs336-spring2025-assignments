"""
Demo: SwiGLU feed-forward network implemented from scratch
(cs336_basics.modules.SwiGLU, using our own Linear and hand-written SiLU)
compared against a reference built with torch.nn.Linear + F.silu.

SwiGLU(x) = W2( SiLU(W1 x) * (W3 x) ), where SiLU(z) = z * sigmoid(z).

Usage:
    python scripts/swiglu_demo.py
    python scripts/swiglu_demo.py --d-model 64 --d-ff 256 --seed 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# Allow running this file directly from the repo root without installing.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cs336_basics.modules import SwiGLU, default_d_ff


class ReferenceSwiGLU(nn.Module):
    """Reference SwiGLU using torch.nn.Linear and F.silu (no bias)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def compare(
    shape: tuple[int, ...],
    d_model: int,
    mine: SwiGLU,
    ref: ReferenceSwiGLU,
    *,
    seed: int,
    device: torch.device,
    atol: float,
    rtol: float,
) -> bool:
    torch.manual_seed(seed)
    x = torch.randn(*shape, d_model, device=device)

    x_mine = x.detach().clone().requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)

    mine.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)

    y_mine = mine(x_mine)
    y_ref = ref(x_ref)
    fwd_diff = (y_mine - y_ref).abs().max().item()
    fwd_ok = torch.allclose(y_mine, y_ref, atol=atol, rtol=rtol)

    grad_out = torch.randn_like(y_mine)
    y_mine.backward(grad_out)
    y_ref.backward(grad_out)

    x_grad_diff = (x_mine.grad - x_ref.grad).abs().max().item()
    w_diffs = {
        name: (p_mine.grad - dict(ref.named_parameters())[name].grad).abs().max().item()
        for name, p_mine in mine.named_parameters()
    }
    w_grad_diff = max(w_diffs.values())
    grad_ok = (
        torch.allclose(x_mine.grad, x_ref.grad, atol=atol, rtol=rtol)
        and torch.allclose(
            torch.cat([p.grad.flatten() for p in mine.parameters()]),
            torch.cat([p.grad.flatten() for p in ref.parameters()]),
            atol=atol,
            rtol=rtol,
        )
    )

    ok = fwd_ok and grad_ok
    print(
        f"  shape={str(shape + (d_model,)):<18} out={str(tuple(y_mine.shape)):<18} "
        f"fwd_diff={fwd_diff:.2e}  x_grad_diff={x_grad_diff:.2e}  "
        f"w_grad_diff={w_grad_diff:.2e}  {'OK' if ok else 'FAIL'}"
    )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d-model", type=int, default=32, help="model dimension")
    parser.add_argument("--d-ff", type=int, default=None,
                        help="hidden dimension (default: recommended (8/3)*d_model rounded to 64)")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu or cuda")
    parser.add_argument("--atol", type=float, default=1e-6, help="absolute tolerance")
    parser.add_argument("--rtol", type=float, default=1e-5, help="relative tolerance")
    args = parser.parse_args()

    device = torch.device(args.device)
    d_model = args.d_model
    d_ff = args.d_ff if args.d_ff is not None else default_d_ff(d_model)
    used_default = args.d_ff is None

    print("Comparing cs336_basics.modules.SwiGLU vs reference nn.Linear + F.silu")
    print(f"device={device} d_model={d_model} d_ff={d_ff}"
          f"{' (default_d_ff)' if used_default else ''} seed={args.seed} "
          f"atol={args.atol} rtol={args.rtol}")

    torch.manual_seed(args.seed)
    mine = SwiGLU(d_model, d_ff=d_ff, device=device, dtype=torch.float32)
    ref = ReferenceSwiGLU(d_model, d_ff).to(device=device, dtype=torch.float32)
    ref.load_state_dict(mine.state_dict())
    print(f"weights: {[name for name, _ in mine.named_parameters()]}  "
          f"bias={any('bias' in name for name, _ in mine.named_parameters())}")
    print()

    # Check hand-written SiLU against F.silu.
    t = torch.linspace(-5.0, 5.0, 101, device=device)
    silu_diff = (mine.silu(t) - F.silu(t)).abs().max().item()
    silu_ok = torch.allclose(mine.silu(t), F.silu(t), atol=args.atol, rtol=args.rtol)
    print(f"silu vs F.silu: max diff = {silu_diff:.2e}  {'OK' if silu_ok else 'FAIL'}")

    cases = [
        (),
        (5,),
        (2, 7),
        (2, 3, 7),
    ]

    ok = silu_ok
    for i, shape in enumerate(cases):
        ok &= compare(
            shape, d_model, mine, ref,
            seed=args.seed + i, device=device, atol=args.atol, rtol=args.rtol,
        )

    print()
    print("All checks passed." if ok else "Some checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
