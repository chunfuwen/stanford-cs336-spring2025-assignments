"""
Demo: RMSNorm implemented from scratch (cs336_basics.modules.RMSNorm, no
nn.RMSNorm / nn.LayerNorm) compared against a manual fp32 reference formula
and against torch.nn.RMSNorm when available.

RMSNorm(a) = (a / sqrt(mean(a^2) + eps)) * g, applied over the last dim.

Usage:
    python scripts/rmsnorm_demo.py
    python scripts/rmsnorm_demo.py --d-model 64 --eps 1e-6 --seed 1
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

from cs336_basics.modules import RMSNorm


def manual_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Plain fp32 formula: x / sqrt(mean(x^2) + eps) * weight."""
    x32 = x.to(torch.float32)
    rms = torch.sqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x32 / rms) * weight.to(torch.float32)


def compare(
    shape: tuple[int, ...],
    d_model: int,
    eps: float,
    *,
    seed: int,
    device: torch.device,
    atol: float,
    rtol: float,
) -> bool:
    """Compare custom RMSNorm against manual formula and nn.RMSNorm."""
    torch.manual_seed(seed)

    x = torch.randn(*shape, d_model, device=device)
    norm = RMSNorm(d_model, eps=eps, device=device, dtype=torch.float32)

    # Use non-trivial gains so the weight multiplication is actually exercised.
    with torch.no_grad():
        norm.weight.copy_(torch.randn(d_model, device=device) * 0.5 + 1.0)

    y = norm(x)
    y_manual = manual_rmsnorm(x, norm.weight, eps)
    manual_diff = (y - y_manual).abs().max().item()
    manual_ok = torch.allclose(y, y_manual, atol=atol, rtol=rtol)

    # torch.nn.RMSNorm reference (PyTorch >= 2.4), same weights.
    nn_ok = True
    nn_diff = float("nan")
    if hasattr(nn, "RMSNorm"):
        ref = nn.RMSNorm(d_model, eps=eps, device=device, dtype=torch.float32)
        ref.load_state_dict(norm.state_dict())
        y_ref = ref(x)
        nn_diff = (y - y_ref).abs().max().item()
        nn_ok = torch.allclose(y, y_ref, atol=atol, rtol=rtol)

    # Gradient check against the manual formula.
    grad_out = torch.randn_like(y)
    x_g = x.detach().clone().requires_grad_(True)
    w_g = norm.weight.detach().clone().requires_grad_(True)
    y_g = manual_rmsnorm(x_g, w_g, eps)
    y_g.backward(grad_out)

    norm.zero_grad()
    y2 = norm(x.detach().clone().requires_grad_(True))
    y2.backward(grad_out)
    w_grad_diff = (norm.weight.grad - w_g.grad).abs().max().item()
    grad_ok = torch.allclose(norm.weight.grad, w_g.grad, atol=atol, rtol=rtol)

    ok = manual_ok and nn_ok and grad_ok
    print(
        f"  shape={str(shape + (d_model,)):<18} out={str(tuple(y.shape)):<18} "
        f"manual_diff={manual_diff:.2e}  nn_diff={nn_diff:.2e}  "
        f"w_grad_diff={w_grad_diff:.2e}  {'OK' if ok else 'FAIL'}"
    )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d-model", type=int, default=32, help="normalized dimension")
    parser.add_argument("--eps", type=float, default=1e-5, help="epsilon for stability")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu or cuda")
    parser.add_argument("--atol", type=float, default=1e-6, help="absolute tolerance")
    parser.add_argument("--rtol", type=float, default=1e-5, help="relative tolerance")
    args = parser.parse_args()

    device = torch.device(args.device)
    d_model = args.d_model

    print("Comparing cs336_basics.modules.RMSNorm vs manual fp32 formula "
          "and torch.nn.RMSNorm")
    print(f"device={device} d_model={d_model} eps={args.eps} seed={args.seed} "
          f"atol={args.atol} rtol={args.rtol}")
    print()

    cases = [
        (),
        (5,),
        (2, 7),
        (2, 3, 7),
    ]

    ok = True
    for i, shape in enumerate(cases):
        ok &= compare(
            shape,
            d_model,
            args.eps,
            seed=args.seed + i,
            device=device,
            atol=args.atol,
            rtol=args.rtol,
        )

    # Property check: RMSNorm is scale-invariant for positive scaling.
    torch.manual_seed(args.seed)
    norm = RMSNorm(d_model, eps=args.eps, device=device, dtype=torch.float32)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(d_model, device=device) * 0.5 + 1.0)
    x = torch.randn(2, 5, d_model, device=device)
    scale = 7.5
    scale_diff = (norm(x) - norm(x * scale)).abs().max().item()
    scale_ok = torch.allclose(norm(x), norm(x * scale), atol=args.atol, rtol=args.rtol)
    print()
    print(f"scale invariance: max diff between RMSNorm(x) and RMSNorm({scale}*x) = "
          f"{scale_diff:.2e}  {'OK' if scale_ok else 'FAIL'}")

    ok &= scale_ok
    print()
    print("All checks passed." if ok else "Some checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
