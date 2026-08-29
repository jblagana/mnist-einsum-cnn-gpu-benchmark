# MNIST einsum-CNN — GPU Benchmark

The hand-written [einsum CNN](https://github.com/jblagana/mnist-einsum-cnn)
(23,946 params, no `nn.Conv2d` — convolutions written with `torch.einsum`)
trained on **CPU vs GPU** with identical logic, to measure the speedup.

## Results

| Device | Total train time | Final test acc |
|--------|-----------------|----------------|
| CPU | **201.86 s** | 96.12% |
| GPU (NVIDIA A100-SXM4-40GB) | **19.58 s** | 96.12% |

**Speedup: ~10.3×** — losses match to 4 decimals, accuracies within 0.03pp.

Full per-epoch table: [`BENCHMARK.md`](BENCHMARK.md).

## Files

| File | What it is |
|------|-----------|
| `train_cpu.py` | CPU baseline — exact copy of the original repo logic + timing |
| `train_gpu.py` | GPU version — identical logic + `device="cuda"`, `pin_memory=True`, `non_blocking=True`, `num_workers=4` |
| `BENCHMARK.md` | Full benchmark tables (totals + per-epoch) |

## Run

```bash
pip install torch torchvision

# CPU baseline
python train_cpu.py

# GPU (pick an idle card)
CUDA_VISIBLE_DEVICES=0 python train_gpu.py
```

Both scripts print per-epoch loss/accuracy and wall-clock time, and evaluate
on the 10k test set at the end.

## Setup notes

- Torch `2.13.0+cu126` (CUDA build) — the CPU-only `+cpu` wheel must be
  replaced for `torch.cuda.is_available()` to return `True`.
- GPU pinned with `CUDA_VISIBLE_DEVICES=0` (A100-SXM4-40GB, driver 580.159.03).
- Seed 0, Adam lr=1e-3, batch 128, 5 epochs — same hyperparameters as the
  original repo, so the two runs are directly comparable.
