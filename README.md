# mhc

A PyTorch implementation of **Manifold Constrained Hyper-Connections (mHC)** from the DeepSeek paper, applied to the NanoGPT architecture.

## Overview

Standard residual connections pass a single hidden state through each transformer block. Hyper-Connections generalize this by maintaining **multiple parallel streams** of hidden states, allowing richer information flow across layers. The *manifold constrained* variant enforces doubly-stochastic constraints on the connection weight matrices via Sinkhorn-Knopp normalization, keeping the learned routing on a well-defined manifold.

This repo provides:
- A clean, standalone `mHCConnector` module (`mhc/`)
- A full `MHCNanoGPT` model (`mhc_nanogpt.py`) that drops the connector into the NanoGPT block structure
- A training script (`train.py`) for the [Cosmopedia stories](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) dataset
- A Modal deployment (`modal_run.py`) for cloud training and inference on A100 GPUs

## How It Works

### mHCConnector (`mhc/connector.py`)

The connector replaces the standard `x = x + layer(x)` residual with a learned, multi-stream routing:

```
x_skip     = H_res  @ x_streams          # (n_streams, n_streams) doubly-stochastic routing
x_in       = H_pre  @ x_streams          # (1, n_streams) weighted mix → single input to layer
x_out      = layer(x_in)
x_streams  = x_skip + H_post @ x_out    # (n_streams, 1) broadcast back to all streams
```

- **`H_res`** — square residual routing matrix, constrained to be doubly-stochastic via Sinkhorn-Knopp
- **`H_pre`** — input mixing vector (softmax-normalized), combines streams before the sub-layer
- **`H_post`** — output broadcast vector (softmax-normalized), distributes sub-layer output back to streams

All three matrices are learned parameters initialized with small random values.

### mHCTransformerBlock (`mhc/block.py`)

Each block wraps two sub-layers (attention + MLP) with their own `mHCConnector`:

```
x_streams → attn_connector(x_streams, attention) → mlp_connector(x_streams, mlp) → x_streams
```

Uses **RMSNorm** for pre-normalization and **GELU** activation in the MLP.

### MHCNanoGPT (`mhc_nanogpt.py`)

A GPT-style language model built on top of the mHC block:

- Token + positional embeddings (learned)
- Input embedding expanded to `n_streams` identical copies: `(B, T, C) → (B, T, S, C)`
- `n_layer` stacked `MHCBlock`s with causal self-attention (Flash Attention when available)
- Stream aggregation by mean-pooling: `(B, T, S, C) → (B, T, C)`
- Final RMSNorm + linear LM head with weight tying

**Default config (`GPTConfig`):**

| Param | Value |
|---|---|
| `block_size` | 1024 |
| `vocab_size` | 50304 |
| `n_layer` | 12 |
| `n_head` | 12 |
| `n_embd` | 768 |
| `n_streams` | 4 |
| `dropout` | 0.0 |

## Project Structure

```
mhc/
├── connector.py        # mHCConnector: the core multi-stream residual module
├── block.py            # mHCTransformerBlock: attention + MLP wrapped with connectors
└── model.py            # mHCModel: standalone model using the mhc/ package

mhc_nanogpt.py          # MHCNanoGPT: NanoGPT-style model with mHC blocks
train.py                # Training script (Cosmopedia stories, WandB logging, HF upload)
modal_run.py            # Modal deployment for A100 cloud training and inference
pyproject.toml          # Project dependencies
```

## Training

Training uses the [Cosmopedia stories](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) dataset (streaming), GPT-2 tokenizer via `tiktoken`, cosine LR decay with warmup, and gradient clipping.

**Key training hyperparameters:**

| Param | Value |
|---|---|
| Batch size | 16 |
| Gradient accumulation steps | 4 |
| Max iterations | 20,000 |
| Learning rate | 1e-3 |
| Min LR | 1e-4 |
| Warmup iters | 200 |
| Optimizer | AdamW (β=0.9, 0.95, wd=0.1) |

Checkpoints are saved every 1,000 steps and the final model is uploaded to Hugging Face Hub at `ubermenchh/nano-mhc`. Metrics (train/val loss, perplexity, LR) are logged to WandB under the `nano-mhc` project.

### Run locally

```bash
uv sync
python train.py
```

### Run on Modal (A100)

```bash
modal run modal_run.py
```

Requires `huggingface-secret` and `wandb-secret` configured in Modal. Checkpoints are persisted to a Modal volume (`mhc-checkpoints`).

### Run inference on Modal

```bash
modal run modal_run.py::run_inference --prompt "Once upon a time"
```

## Dependencies

- `torch >= 2.10.0`
- `datasets >= 4.5.0`
- `transformers >= 4.57.6`
- `huggingface-hub >= 0.36.0`
- `tiktoken`
- `wandb >= 0.24.0`
- `tqdm >= 4.67.1`
- `modal >= 1.3.1`

## Reference

> **Hyper-Connections** — DeepSeek-AI
> *Manifold Constrained Hyper-Connections* (`mhc_paper.pdf` included in repo)
