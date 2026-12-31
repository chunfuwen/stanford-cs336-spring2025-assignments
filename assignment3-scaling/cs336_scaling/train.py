"""Train :class:`cs336_scaling.model.BasicsTransformerLM` on tokenized data.

Example (CPU smoke run):

    uv run python -m cs336_scaling.train \\
        --train-data data/tiny_train.uint16.bin \\
        --val-data data/tiny_train.val.uint16.bin \\
        --vocab-size 257 --context-length 32 \\
        --d-model 64 --num-layers 2 --num-heads 4 --d-ff 128 \\
        --batch-size 4 --max-steps 50 --out-dir runs/tiny
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from cs336_scaling.dataset import TokenDataset, get_batch
from cs336_scaling.model import BasicsTransformerLM


@dataclass
class TrainConfig:
    train_data: str = "data/train.uint16.bin"
    val_data: Optional[str] = None
    vocab_size: int = 256
    context_length: int = 128
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    d_ff: Optional[int] = None  # defaults to 4 * d_model
    attn_pdrop: Optional[float] = None
    residual_pdrop: Optional[float] = None
    moe_num_experts: int = 1
    moe_top_k: int = 1
    moe_aux_loss_coef: float = 0.01
    batch_size: int = 8
    max_steps: int = 100
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 10
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"
    log_every: int = 10
    eval_every: int = 50
    eval_batches: int = 4
    checkpoint_every: int = 0
    out_dir: str = "runs/llm_train"
    resume: Optional[str] = None


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_at_step(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine decay to ``cfg.min_lr``."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    decay_steps = max(1, cfg.max_steps - cfg.warmup_steps)
    progress = min(1.0, max(0.0, (step - cfg.warmup_steps) / decay_steps))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=1e-8,
        weight_decay=cfg.weight_decay,
    )


def save_checkpoint(
    directory: str | os.PathLike,
    model: BasicsTransformerLM,
    optimizer: torch.optim.Optimizer,
    completed_steps: int,
    best_val: float,
    cfg: TrainConfig,
) -> Path:
    """Save in the layout expected by ``BasicsTransformerLM.from_pretrained``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model_config.json").write_text(
        json.dumps(model.config, indent=2), encoding="utf-8"
    )
    torch.save(model.state_dict(), directory / "model.pt")
    torch.save(
        {
            "step": completed_steps,
            "best_val": best_val,
            "optimizer": optimizer.state_dict(),
            "config": asdict(cfg),
        },
        directory / "train_state.pt",
    )
    return directory


def load_checkpoint_for_resume(
    directory: str | os.PathLike,
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[BasicsTransformerLM, torch.optim.Optimizer, int, float]:
    directory = Path(directory)
    config_path = directory / "model_config.json"
    weights_path = directory / "model.pt"
    state_path = directory / "train_state.pt"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"resume checkpoint must contain model_config.json and model.pt: {directory}"
        )
    model_config = json.loads(config_path.read_text(encoding="utf-8"))
    model = BasicsTransformerLM(**model_config).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    optimizer = make_optimizer(model, cfg)
    start_step = 0
    best_val = float("inf")
    if state_path.is_file():
        train_state = torch.load(
            state_path, map_location=device, weights_only=False
        )
        start_step = int(train_state.get("step", 0))
        best_val = float(train_state.get("best_val", float("inf")))
        if "optimizer" in train_state:
            optimizer.load_state_dict(train_state["optimizer"])
    model.train()
    return model, optimizer, start_step, best_val


@torch.no_grad()
def estimate_loss(
    model: BasicsTransformerLM,
    dataset: TokenDataset,
    cfg: TrainConfig,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(cfg.seed + 1000)
    losses = []
    for _ in range(max(1, cfg.eval_batches)):
        xb, yb = get_batch(
            dataset,
            batch_size=cfg.batch_size,
            context_length=cfg.context_length,
            device=device,
            generator=generator,
        )
        logits = model(xb)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), yb.reshape(-1)
        )
        losses.append(float(loss.item()))
    if was_training:
        model.train()
    return sum(losses) / len(losses)


def _append_jsonl(f, record: dict) -> None:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    f.flush()


def train_model(cfg: TrainConfig) -> dict:
    if cfg.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if cfg.context_length <= 0:
        raise ValueError("context_length must be positive")
    if cfg.eval_batches <= 0:
        raise ValueError("eval_batches must be positive")

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if cfg.resume:
        model, optimizer, start_step, best_val = load_checkpoint_for_resume(
            cfg.resume, cfg, device
        )
    else:
        d_ff = cfg.d_ff if cfg.d_ff is not None else 4 * cfg.d_model
        model = BasicsTransformerLM(
            vocab_size=cfg.vocab_size,
            context_length=cfg.context_length,
            d_model=cfg.d_model,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            d_ff=d_ff,
            attn_pdrop=cfg.attn_pdrop,
            residual_pdrop=cfg.residual_pdrop,
            moe_num_experts=cfg.moe_num_experts,
            moe_top_k=cfg.moe_top_k,
        ).to(device)
        optimizer = make_optimizer(model, cfg)
        start_step = 0
        best_val = float("inf")

    is_moe = int(model.config.get("moe_num_experts", 1)) > 1
    if is_moe:
        moe_top_k = int(model.config.get("moe_top_k", 1))
        moe_experts = int(model.config.get("moe_num_experts", 1))
        print(
            f"MoE enabled: experts={moe_experts} top_k={moe_top_k} "
            f"aux_loss_coef={cfg.moe_aux_loss_coef} "
            f"total_params={model.get_num_params():,} "
            f"active_params={model.get_num_active_params():,}",
            flush=True,
        )

    if start_step >= cfg.max_steps:
        raise ValueError(
            f"checkpoint already at step {start_step} >= max_steps {cfg.max_steps}"
        )

    train_ds = TokenDataset(cfg.train_data)
    val_ds = TokenDataset(cfg.val_data) if cfg.val_data else None
    metrics_path = out_dir / "metrics.jsonl"
    metrics_mode = "a" if cfg.resume else "w"
    metrics_file = open(metrics_path, metrics_mode, encoding="utf-8")

    first_train_loss: Optional[float] = None
    last_train_loss: Optional[float] = None
    last_aux_loss: Optional[float] = None
    last_grad_norm: Optional[float] = None
    last_loss_ema: Optional[float] = None
    ema_loss: Optional[float] = None
    val_losses: list[dict] = []
    final_checkpoint: Optional[str] = None
    best_checkpoint: Optional[str] = None

    try:
        generator = torch.Generator().manual_seed(cfg.seed)
        last_log_time = time.time()
        last_log_step = start_step
        model.train()

        for step in range(start_step, cfg.max_steps):
            lr = lr_at_step(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            xb, yb = get_batch(
                train_ds,
                batch_size=cfg.batch_size,
                context_length=cfg.context_length,
                device=device,
                generator=generator,
            )
            optimizer.zero_grad(set_to_none=True)
            logits, aux_loss = model.forward_with_aux(xb)
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), yb.reshape(-1)
            )
            aux_loss_value = float(aux_loss.item())
            loss = ce_loss + cfg.moe_aux_loss_coef * aux_loss
            loss.backward()
            # clip_grad_norm_ returns the total norm BEFORE clipping.
            if cfg.grad_clip > 0:
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.grad_clip
                )
            else:
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf")
                )
            grad_norm_value = float(grad_norm_tensor)
            optimizer.step()

            completed = step + 1
            loss_value = float(ce_loss.item())
            if first_train_loss is None:
                first_train_loss = loss_value
            last_train_loss = loss_value
            last_aux_loss = aux_loss_value
            last_grad_norm = grad_norm_value
            if ema_loss is None:
                ema_loss = loss_value
            else:
                ema_loss = 0.1 * loss_value + 0.9 * ema_loss
            last_loss_ema = ema_loss

            if (
                completed % cfg.log_every == 0
                or completed == start_step + 1
                or completed == cfg.max_steps
            ):
                now = time.time()
                elapsed = max(now - last_log_time, 1e-9)
                steps_since_log = max(1, completed - last_log_step)
                tokens_per_sec = (
                    cfg.batch_size * cfg.context_length * steps_since_log / elapsed
                )
                print(
                    f"step={completed}/{cfg.max_steps} "
                    f"loss={loss_value:.4f} loss_ema={ema_loss:.4f} "
                    f"grad_norm={grad_norm_value:.4f} lr={lr:.3e} "
                    f"tok/s={tokens_per_sec:.1f}"
                    + (
                        f" aux={aux_loss_value:.4f}"
                        if is_moe
                        else ""
                    ),
                    flush=True,
                )
                _append_jsonl(
                    metrics_file,
                    {
                        "type": "train",
                        "step": completed,
                        "loss": loss_value,
                        "loss_ema": ema_loss,
                        "grad_norm": grad_norm_value,
                        "aux_loss": aux_loss_value,
                        "total_loss": float(loss.item()),
                        "lr": lr,
                        "tokens_per_sec": tokens_per_sec,
                    },
                )
                last_log_time = now
                last_log_step = completed

            if val_ds is not None and (
                (cfg.eval_every > 0 and completed % cfg.eval_every == 0)
                or completed == cfg.max_steps
            ):
                val_loss = estimate_loss(model, val_ds, cfg, device)
                val_ppl = math.exp(val_loss) if val_loss < 700 else float("inf")
                val_losses.append(
                    {"step": completed, "loss": val_loss, "ppl": val_ppl}
                )
                print(
                    f"[eval] step={completed} val_loss={val_loss:.4f} "
                    f"val_ppl={val_ppl:.2f}",
                    flush=True,
                )
                _append_jsonl(
                    metrics_file,
                    {
                        "type": "eval",
                        "step": completed,
                        "loss": val_loss,
                        "ppl": val_ppl,
                    },
                )
                if val_loss < best_val:
                    best_val = val_loss
                    best_checkpoint = str(
                        save_checkpoint(
                            out_dir / "checkpoints" / "best",
                            model,
                            optimizer,
                            completed,
                            best_val,
                            cfg,
                        )
                    )

            if (
                cfg.checkpoint_every > 0
                and completed % cfg.checkpoint_every == 0
            ):
                save_checkpoint(
                    out_dir / "checkpoints" / "latest",
                    model,
                    optimizer,
                    completed,
                    best_val,
                    cfg,
                )

        final_checkpoint = str(
            save_checkpoint(
                out_dir / "checkpoints" / "final",
                model,
                optimizer,
                cfg.max_steps,
                best_val,
                cfg,
            )
        )
        result = {
            "out_dir": str(out_dir),
            "steps": cfg.max_steps,
            "first_train_loss": first_train_loss,
            "final_train_loss": last_train_loss,
            "final_loss_ema": last_loss_ema,
            "final_grad_norm": last_grad_norm,
            "final_aux_loss": last_aux_loss,
            "val_losses": val_losses,
            "best_val": None if math.isinf(best_val) else best_val,
            "final_checkpoint": final_checkpoint,
            "best_checkpoint": best_checkpoint,
            "metrics_path": str(metrics_path),
        }
        _append_jsonl(metrics_file, {"type": "done", **result})
        return result
    finally:
        train_ds.close()
        if val_ds is not None:
            val_ds.close()
        metrics_file.close()


def build_parser() -> argparse.ArgumentParser:
    d = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Train BasicsTransformerLM on a uint16 token dataset."
    )
    parser.add_argument("--train-data", default=d.train_data)
    parser.add_argument("--val-data", default=d.val_data)
    parser.add_argument("--vocab-size", type=int, default=d.vocab_size)
    parser.add_argument("--context-length", type=int, default=d.context_length)
    parser.add_argument("--d-model", type=int, default=d.d_model)
    parser.add_argument("--num-layers", type=int, default=d.num_layers)
    parser.add_argument("--num-heads", type=int, default=d.num_heads)
    parser.add_argument("--d-ff", type=int, default=d.d_ff)
    parser.add_argument("--attn-pdrop", type=float, default=d.attn_pdrop)
    parser.add_argument("--residual-pdrop", type=float, default=d.residual_pdrop)
    parser.add_argument(
        "--moe-num-experts",
        type=int,
        default=d.moe_num_experts,
        help="number of FFN experts per layer (1 disables MoE)",
    )
    parser.add_argument(
        "--moe-top-k",
        type=int,
        default=d.moe_top_k,
        help="number of routed experts per token",
    )
    parser.add_argument(
        "--moe-aux-loss-coef",
        type=float,
        default=d.moe_aux_loss_coef,
        help="coefficient for MoE load-balancing auxiliary loss",
    )
    parser.add_argument("--batch-size", type=int, default=d.batch_size)
    parser.add_argument("--max-steps", type=int, default=d.max_steps)
    parser.add_argument("--lr", type=float, default=d.lr)
    parser.add_argument("--min-lr", type=float, default=d.min_lr)
    parser.add_argument("--warmup-steps", type=int, default=d.warmup_steps)
    parser.add_argument("--weight-decay", type=float, default=d.weight_decay)
    parser.add_argument("--beta1", type=float, default=d.beta1)
    parser.add_argument("--beta2", type=float, default=d.beta2)
    parser.add_argument("--grad-clip", type=float, default=d.grad_clip)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--device", default=d.device)
    parser.add_argument("--log-every", type=int, default=d.log_every)
    parser.add_argument("--eval-every", type=int, default=d.eval_every)
    parser.add_argument("--eval-batches", type=int, default=d.eval_batches)
    parser.add_argument("--checkpoint-every", type=int, default=d.checkpoint_every)
    parser.add_argument("--out-dir", default=d.out_dir)
    parser.add_argument("--resume", default=d.resume)
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(**vars(args))


def main(argv: Optional[list[str]] = None) -> dict:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    result = train_model(cfg)
    print(
        f"done: final_train_loss={result['final_train_loss']:.4f} "
        f"final_loss_ema={result['final_loss_ema']:.4f} "
        f"final_grad_norm={result['final_grad_norm']:.4f} "
        f"checkpoint={result['final_checkpoint']}"
    )
    return result


if __name__ == "__main__":
    main()
