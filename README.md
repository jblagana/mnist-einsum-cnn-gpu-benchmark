# MNIST einsum-CNN — GPU Benchmark

The hand-written [einsum CNN](https://github.com/jblagana/mnist-einsum-cnn)
(23,946 params, no `nn.Conv2d` — convolutions written with `torch.einsum`)
trained on **CPU vs GPU vs multi-GPU** with identical logic, to measure the
speedup.

GPUs are **auto-selected at runtime** from live `nvidia-smi` memory + utilization
(`gpu_select.py`) — no hard-coded `CUDA_VISIBLE_DEVICES`. The free cards on this
shared 8×A100 box change over time, so the scripts pick exactly the idle ones
(3 cards were free for this run).

## Results

| Config | Cards | Total train time | Final test acc |
|--------|-------|-----------------|----------------|
| CPU | — | **188.79 s** | 96.12% |
| GPU, 1 card (auto-picked idle) | 1 | **17.95 s** | 96.12% |
| GPU, 3 cards, same batch (auto-picked free) | 3 | **88.77 s** | 96.11% |

- **CPU → 1 GPU: ~10.5× faster.**
- **1 GPU → 3 GPUs: ~4.9× slower** — the net is too small to amortize
  DataParallel scatter/gather/all-reduce overhead.

Full per-epoch tables + the "why more GPUs lost" analysis: [`BENCHMARK.md`](BENCHMARK.md).

## Files

| File | What it is |
|------|-----------|
| `train_cpu.py` | CPU baseline — exact copy of the original repo logic + timing |
| `train_gpu.py` | 1-GPU — auto-picks the single most-idle free card |
| `train_multi_gpu.py` | DataParallel over all free cards, scaled batch (128/card) |
| `train_multi_gpu_samebatch.py` | DataParallel over free cards, batch kept at 128 (fair comparison) |
| `gpu_select.py` | Live `nvidia-smi` free-GPU detection + `CUDA_VISIBLE_DEVICES` restriction |
| `BENCHMARK.md` | Full benchmark tables (totals + per-epoch) + multi-GPU analysis |

## Run

```bash
pip install torch torchvision

# CPU baseline
python train_cpu.py

# 1 GPU — auto-picks an idle card (no env var needed)
python train_gpu.py

# Multi-GPU — auto-picks only the cards that are actually free
python train_multi_gpu_samebatch.py
```

To force specific cards, set `CUDA_VISIBLE_DEVICES` yourself — the scripts detect
that and trust it rather than overriding. Tune the "free" threshold with
`GPU_MAX_MEM_MB` (default 2048) and `GPU_MAX_UTIL_PCT` (default 10).

## Setup notes

- Torch `2.13.0+cu126` (CUDA build) — the CPU-only `+cpu` wheel must be replaced
  for `torch.cuda.is_available()` to return `True`.
- Hardware: 8× NVIDIA A100-SXM4-40GB, driver 580.159.03.
- Seed 0, Adam lr=1e-3, batch 128, 5 epochs — same hyperparameters as the
  original repo, so the runs are directly comparable.
