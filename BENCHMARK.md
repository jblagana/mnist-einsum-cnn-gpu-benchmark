# MNIST einsum-CNN — CPU vs GPU benchmark

Same code as `jblagana/mnist-einsum-cnn` (hand-written einsum CNN, 23,946 params,
Adam lr=1e-3, batch 128, 5 epochs, seed 0). Only difference: `device` and
loader settings. GPU pinned to `CUDA_VISIBLE_DEVICES=0` (A100-SXM4-40GB).

## Totals
| Device | Total train time | Final test acc |
|--------|-----------------|----------------|
| CPU (torch 2.13.0+cu126, CPU threads) | **201.86 s** | 96.12% |
| GPU (NVIDIA A100-SXM4-40GB) | **19.58 s** | 96.12% |

**Speedup: ~10.3×**

## Per epoch
| Epoch | Loss (CPU) | Acc (CPU) | CPU time | Loss (GPU) | Acc (GPU) | GPU time |
|-------|-----------|-----------|----------|-----------|-----------|----------|
| 1 | 0.9169 | 91.48% | 43.26s | 0.9170 | 91.45% | 5.00s |
| 2 | 0.2846 | 93.68% | 40.31s | 0.2846 | 93.69% | 3.49s |
| 3 | 0.2189 | 94.62% | 40.04s | 0.2188 | 94.68% | 3.73s |
| 4 | 0.1865 | 96.07% | 38.98s | 0.1864 | 96.08% | 3.58s |
| 5 | 0.1633 | 96.12% | 39.28s | 0.1632 | 96.12% | 3.78s |

Losses match to 4 decimals; accuracies within 0.03pp (float nondeterminism).

## Files
- `train_cpu.py` — CPU baseline (repo logic + timing)
- `train_gpu.py` — GPU version (adds `device="cuda"`, `non_blocking=True`,
  `pin_memory=True`, `num_workers=4`)
