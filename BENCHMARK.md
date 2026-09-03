# MNIST einsum-CNN — CPU vs GPU vs multi-GPU benchmark

Same code as `jblagana/mnist-einsum-cnn` (hand-written einsum CNN, 23,946 params,
Adam lr=1e-3, batch 128, 5 epochs, seed 0). Only differences are `device` and
loader settings. GPUs are **auto-selected at runtime** from live `nvidia-smi`
memory + utilization (see `gpu_select.py`) — no hard-coded `CUDA_VISIBLE_DEVICES`.

Hardware: 8× NVIDIA A100-SXM4-40GB (driver 580.159.03, torch 2.13.0+cu126).

## Totals
| Config | Cards | Total train time | Final test acc |
|--------|-------|-----------------|----------------|
| CPU (CPU threads) | — | **188.79 s** | 96.12% |
| GPU, 1 card (auto-picked idle) | 1 | **17.95 s** | 96.12% |
| GPU, 3 cards, same batch 128 (auto-picked the 3 free) | 3 | **88.77 s** | 96.11% |

- **CPU → 1 GPU: ~10.5× faster.**
- **1 GPU → 3 GPUs: ~4.9× SLOWER** (same 469 steps, same accuracy).

## Per epoch — CPU vs 1-GPU
| Epoch | Loss (CPU) | Acc (CPU) | CPU time | Loss (GPU) | Acc (GPU) | GPU time |
|-------|-----------|-----------|----------|-----------|-----------|----------|
| 1 | 0.9169 | 91.48% | 39.32s | 0.9170 | 91.45% | 5.35s |
| 2 | 0.2846 | 93.68% | 37.35s | 0.2846 | 93.69% | 3.06s |
| 3 | 0.2189 | 94.62% | 37.21s | 0.2188 | 94.68% | 3.04s |
| 4 | 0.1865 | 96.07% | 37.50s | 0.1864 | 96.08% | 3.28s |
| 5 | 0.1633 | 96.12% | 37.41s | 0.1632 | 96.12% | 3.22s |

### Per epoch — 3-GPU, same batch 128
| Epoch | Loss | Acc | Time |
|-------|------|-----|------|
| 1 | 0.9173 | 91.59% | 22.65s |
| 2 | 0.2844 | 93.63% | 16.54s |
| 3 | 0.2187 | 94.63% | 16.59s |
| 4 | 0.1863 | 96.13% | 16.73s |
| 5 | 0.1628 | 96.11% | 16.27s |

Losses match to 4 decimals; accuracies within 0.03pp (float nondeterminism).

## Why more GPUs made it slower
The model is tiny (24K params, 28×28 images) — per-step compute is microseconds.
With `nn.DataParallel`, every step pays fixed overhead that does **not** shrink
with the model:
- **scatter** the batch to N cards, **gather** outputs back,
- **all-reduce** gradients across N GPUs,
- N-way synchronization gated by the slowest card.

For a 24K-param net that communication cost dwarfs the compute being parallelized,
so 2–3 cards (~4.9×) and 8 cards (~4×, measured earlier) are all slower than one.
Multi-GPU data parallelism only wins when per-step compute ≫ communication cost
(large models / large images / big batches).

**Bottom line: for this net, 1 idle GPU is optimal.** Auto-selection matters on a
shared box — it avoids landing on a busy card and, for multi-GPU, uses only the
cards that are actually free (here 3 of 8).

## Files
- `train_cpu.py` — CPU baseline (repo logic + timing)
- `train_gpu.py` — 1-GPU; auto-picks the single most-idle free card
- `train_multi_gpu.py` — DataParallel over all free cards, scaled batch (128/card)
- `train_multi_gpu_samebatch.py` — DataParallel over free cards, batch kept at 128 (fair comparison)
- `gpu_select.py` — live `nvidia-smi` free-GPU detection + `CUDA_VISIBLE_DEVICES` restriction
