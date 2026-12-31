import argparse

import torch

import cs336_systems.flash_triton as ft
from cs336_systems.flash_triton import FlashAttention2Triton


def flash(q, k, v):
    return FlashAttention2Triton.apply(q, k, v, True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FlashAttention Triton autotune info (CPU fallback supported)")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=None, help="default: 16 on CUDA, 2 on CPU")
    p.add_argument("--seq-len", type=int, default=None, help="default: 4096 on CUDA, 512 on CPU")
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    return p.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        use_cuda = torch.cuda.is_available()
    else:
        use_cuda = args.device == "cuda"
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")

    device = "cuda" if use_cuda else "cpu"
    B = args.batch
    H = args.heads if args.heads is not None else (16 if use_cuda else 2)
    S = args.seq_len if args.seq_len is not None else (4096 if use_cuda else 512)
    Dh = args.head_dim
    dtype = getattr(torch, args.dtype)

    if not use_cuda:
        print("[info] CUDA not available: running FlashAttention2Triton on CPU via PyTorch fallback.")
        print("[info] Triton kernel autotune cache is only populated on CUDA.")

    q = torch.randn(B * H, S, Dh, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(B * H, S, Dh, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(B * H, S, Dh, device=device, dtype=dtype, requires_grad=True)

    out = flash(q, k, v)
    out.sum().backward()
    if use_cuda:
        torch.cuda.synchronize()

    if not use_cuda:
        print(f"[OK] forward/backward completed on {device} (shape={tuple(out.shape)})")
        return

    kern = ft.flash_fwd_kernel

    print("kernel type:", type(kern))
    print("keys:", getattr(kern, "keys", None))
    print("cache size:", len(getattr(kern, "cache", {})))

    bc = getattr(kern, "best_config", None)
    if bc is not None:
        print("best.kwargs:", bc.kwargs)
        print("best.num_warps:", bc.num_warps, "best.num_stages:", bc.num_stages)

    cache = getattr(kern, "cache", {})
    if cache:
        for key, best in cache.items():
            print("\nkey:", key)
            print("  best.kwargs:", best.kwargs)
            print("  best.num_warps:", best.num_warps, "best.num_stages:", best.num_stages)

    timings = getattr(kern, "configs_timings", None)
    if timings:
        print("\nconfigs_timings:")
        for cfg, ts in timings.items():
            print("  cfg.kwargs:", cfg.kwargs, "warps:", cfg.num_warps, "stages:", cfg.num_stages, "times:", ts)


if __name__ == "__main__":
    main()
