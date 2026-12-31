# CS336 Spring 2025 Assignment 3: Scaling

For a full description of the assignment, see the assignment handout at
[cs336_spring2025_assignment3_scaling.pdf](./cs336_spring2025_assignment3_scaling.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

0. Install uv

1. Add whatever dependencies you need with `uv add <package>`.

2. Run anything in the given environment with

```sh
uv run <command>
```

3. If you need the Python binary (for instance to reference the Python interpreter for VSCode), run
```sh
uv run which python
```

## Local LLM training with `BasicsTransformerLM`

The modules below provide a small, dependency-free (PyTorch-only) training
pipeline around `cs336_scaling.model.BasicsTransformerLM`:

- `cs336_scaling.prepare_data`: encode UTF-8 text to a flat `uint16` token file,
  optionally with an EOT token and a train/val split.
- `cs336_scaling.dataset`: memory-mapped `TokenDataset` and `get_batch` for
  next-token prediction.
- `cs336_scaling.train`: AdamW + warmup/cosine LR + grad clipping + eval +
  resumable checkpoints + metrics JSONL. Each train log records `loss`,
  `loss_ema` (0.1 * current loss + 0.9 * previous EMA), `grad_norm`
  (pre-clip total gradient norm), LR, tokens/sec, and MoE aux loss.
- `cs336_scaling.evaluate`: load a checkpoint and compute deterministic
  validation loss, perplexity, and bits-per-token on a token file.
- `cs336_scaling.generate`: load a saved checkpoint and sample text.

Example using a TinyStories subset (CPU-friendly):

```sh
# 1. Prepare data (first 200k characters; EOT token id = 256, vocab size = 257)
uv run python -m cs336_scaling.prepare_data \
  --input ../assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt \
  --output data/tinystories_train.bin \
  --val-output data/tinystories_val.bin \
  --eot-token '<|endoftext|>' \
  --max-chars 200000 \
  --val-fraction 0.1

# 2. Train BasicsTransformerLM
uv run python -m cs336_scaling.train \
  --train-data data/tinystories_train.bin \
  --val-data data/tinystories_val.bin \
  --vocab-size 257 --context-length 64 \
  --d-model 64 --num-layers 2 --num-heads 4 --d-ff 128 \
  --batch-size 4 --max-steps 200 \
  --out-dir runs/tinystories_demo

# 3. Validate the checkpoint (val loss / perplexity / bits-per-token)
uv run python -m cs336_scaling.evaluate \
  --checkpoint runs/tinystories_demo/checkpoints/best \
  --data data/tinystories_val.bin \
  --batch-size 8 --max-tokens 1000000

# 4. Sample from the final checkpoint
uv run python -m cs336_scaling.generate \
  --checkpoint runs/tinystories_demo/checkpoints/final \
  --prompt "Once upon a time" --max-new-tokens 100 \
  --temperature 0.8 --top-k 40
```

Checkpoints use the same `model_config.json` + `model.pt` layout expected by
`BasicsTransformerLM.from_pretrained`. A pre-tokenized BPE binary (e.g. from
assignment 1) can be used directly with its matching `--vocab-size`; for
generation with a BPE vocabulary pass `--prompt-ids 1,2,3` and
`--vocab-pkl path/to/vocab.pkl`.

### MoE FFN

Each Transformer FFN can be replaced by a top-k sparse mixture-of-experts
layer. The router is a learned linear projection `d_model -> num_experts`;
each token is routed to its top-k experts and the outputs are combined with
normalized router weights. A Switch-style load-balancing auxiliary loss is
added to the training objective:

```sh
uv run python -m cs336_scaling.train \
  --train-data data/tinystories_train.bin \
  --val-data data/tinystories_val.bin \
  --vocab-size 257 --context-length 64 \
  --d-model 64 --num-layers 2 --num-heads 4 --d-ff 128 \
  --moe-num-experts 4 --moe-top-k 2 --moe-aux-loss-coef 0.01 \
  --batch-size 4 --max-steps 1000 \
  --out-dir runs/moe_demo
```

Use `--moe-num-experts 1` (the default) for the dense baseline. MoE
architecture fields are saved in `model_config.json`, so `evaluate` and
`generate` load MoE checkpoints without extra flags. Total and active parameter
counts are printed at training start; `get_num_active_params()` reports the
per-token active count.

Run the test suite with:

```sh
uv run pytest tests -v
```

