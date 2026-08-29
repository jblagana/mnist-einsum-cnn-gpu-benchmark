"""Auto-select idle GPU(s) for a training run.

Instead of guessing (or hard-coding ``CUDA_VISIBLE_DEVICES=0``), this module
queries ``nvidia-smi`` for *live* per-GPU memory + utilization and picks the
cards that are actually free. It sets ``CUDA_VISIBLE_DEVICES`` **before torch
initializes the CUDA context**, so the rest of the script just sees the chosen
card(s) as device 0..n.

A GPU counts as "free" when:
  * memory used  <= ``MAX_MEM_MB``   (default 2048 MiB ~ idle noise)
  * util %       <= ``MAX_UTIL_PCT`` (default 10%)

Override either threshold with env vars, or force specific cards with
``CUDA_VISIBLE_DEVICES`` (already set by the caller -> we trust it and skip).
"""
import os
import subprocess


def _smi_rows():
    """Return [(idx, mem_used_mb, util_pct)] for every visible GPU."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.strip().splitlines():
        idx_s, mem_s, util_s = (tok.strip() for tok in line.split(","))
        rows.append((int(idx_s), int(mem_s), int(util_s)))
    return rows


def select_gpus(max_mem_mb=None, max_util_pct=None, verbose=True):
    """Pick the free GPUs. Returns a sorted list of physical indices.

    Falls back to the *least-loaded* GPU if none pass the thresholds (so a
    busy machine still works, just on the quietest card).
    """
    if max_mem_mb is None:
        max_mem_mb = int(os.environ.get("GPU_MAX_MEM_MB", "2048"))
    if max_util_pct is None:
        max_util_pct = int(os.environ.get("GPU_MAX_UTIL_PCT", "10"))

    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        if verbose:
            print(f"[gpu_select] CUDA_VISIBLE_DEVICES already set "
                  f"({os.environ['CUDA_VISIBLE_DEVICES']}) -> trusting it", flush=True)
        return None  # caller already restricted visibility

    rows = _smi_rows()
    free = [idx for (idx, mem, util) in rows if mem <= max_mem_mb and util <= max_util_pct]

    if verbose:
        print("[gpu_select] live GPU state:", flush=True)
        for idx, mem, util in rows:
            tag = "FREE" if idx in free else "busy"
            print(f"           [{idx}] mem={mem:>6} MiB  util={util:>3}%  {tag}", flush=True)

    if not free:
        # No fully-free card: pick the one with the lowest (util, mem) load.
        fallback = min(rows, key=lambda r: (r[2], r[1]))[0]
        free = [fallback]
        if verbose:
            print(f"[gpu_select] no fully-free GPU -> using least-loaded [{fallback}]",
                  flush=True)

    if verbose:
        print(f"[gpu_select] selected {len(free)} GPU(s): {free}", flush=True)
    return free


def restrict_to(gpus):
    """Set CUDA_VISIBLE_DEVICES to the given physical indices (call early)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)


def pick_single(verbose=True):
    """Convenience: return the single best (most idle) free GPU index."""
    sel = select_gpus(verbose=verbose)
    if sel is None:
        # visibility already pinned; device 0 in that space is our card
        return 0
    # prefer lowest util, then lowest mem among the free set
    rows = {idx: (mem, util) for (idx, mem, util) in _smi_rows()}
    return min(sel, key=lambda i: (rows[i][1], rows[i][0]))
