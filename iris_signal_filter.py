#!/usr/bin/env python3
"""
iris_signal_filter.py

GPU-Accelerated Signal Filtering on Iris Dataset Features
==========================================================

What I'm doing here:
    The Iris dataset has four continuous feature columns (sepal length,
    sepal width, petal length, petal width). I treat each column as a
    1-D time-series signal and run three different GPU-based filters on
    them using PyTorch tensor operations — all on the CUDA device.

    Filters implemented:
        1. Moving Average   — simple low-pass box filter (smoothing)
        2. Savitzky-Golay   — polynomial least-squares smoothing filter
                              (better edge preservation than box filter)
        3. RMS Energy       — windowed root-mean-square (energy envelope)

    Why PyTorch instead of writing my own CUDA kernel for this part?
    PyTorch's torch.nn.functional.conv1d() is backed by cuDNN / CUDA
    kernels under the hood, so the GPU is absolutely doing the work. I
    wanted to show that you can use framework-level GPU acceleration, not
    just raw CUDA, and still get the same speedups. I also time the
    CPU-vs-GPU execution so the difference is visible in the output log.

Usage:
    python iris_signal_filter.py --feature sepal_length --window 7 --filter moving_avg
    python iris_signal_filter.py --filter all --window 9 --output results.csv

Arguments:
    --feature   Which Iris column to process: sepal_length, sepal_width,
                petal_length, petal_width, or all  (default: all)
    --filter    Which filter to apply: moving_avg, rms, savgol, or all  (default: all)
    --window    Window size (must be odd for savgol)  (default: 7)
    --output    Where to save the filtered results CSV  (default: filter_output.csv)
    --epochs    Repeat the filter N times to get stable timing  (default: 100)
"""

import argparse
import time
import csv

import torch
import torch.nn.functional as F
from sklearn.datasets import load_iris
import numpy as np

# ── Feature names map ────────────────────────────────────────────────────────
FEATURE_NAMES = {
    "sepal_length": 0,
    "sepal_width":  1,
    "petal_length": 2,
    "petal_width":  3,
}

# ── Filter implementations ───────────────────────────────────────────────────

def moving_avg_filter(signal_gpu: torch.Tensor, window: int) -> torch.Tensor:
    """
    Box (moving-average) low-pass filter using conv1d.

    I create a uniform kernel of size `window` and let cuDNN do the
    convolution in one shot across the whole signal.
    The 'same' padding via F.pad keeps output length == input length.
    """
    # kernel: all 1/window so it computes an average
    kernel = torch.ones(1, 1, window, device=signal_gpu.device) / window

    # conv1d expects (batch, channels, length)
    x = signal_gpu.view(1, 1, -1)
    pad = window // 2
    x_padded = F.pad(x, (pad, pad), mode='replicate')   # clamp-style padding
    out = F.conv1d(x_padded, kernel)
    return out.squeeze()


def rms_filter(signal_gpu: torch.Tensor, window: int) -> torch.Tensor:
    """
    Windowed RMS energy envelope.

    I square the signal, apply a box filter to get mean(x^2) in each window,
    then take the square root. This is the standard short-time RMS calculation.
    """
    sq = signal_gpu ** 2
    kernel = torch.ones(1, 1, window, device=sq.device) / window

    sq_view = sq.view(1, 1, -1)
    pad = window // 2
    sq_padded = F.pad(sq_view, (pad, pad), mode='replicate')
    mean_sq = F.conv1d(sq_padded, kernel)
    return torch.sqrt(mean_sq.squeeze())


def savgol_filter_gpu(signal_gpu: torch.Tensor, window: int, polyorder: int = 2) -> torch.Tensor:
    """
    Savitzky-Golay smoothing filter — runs on the GPU via matrix multiply.

    SG filters fit a polynomial of degree `polyorder` to each local window
    and return the polynomial's centre value. They smooth noise while
    preserving peaks better than a plain box filter.

    Implementation:
        I pre-compute the SG coefficient vector on CPU (it's a tiny 1-D
        array), move it to the GPU as a convolution kernel, then run
        conv1d — same trick as moving_avg_filter but with a smarter kernel.

    I learned that the SG coefficients for evenly-spaced data are the middle
    row of the pseudo-inverse of the Vandermonde matrix for the window.
    NumPy does the heavy lifting to compute them; PyTorch/CUDA does the
    actual per-sample application.
    """
    assert window % 2 == 1, "window must be odd for Savitzky-Golay"

    # Build SG coefficients on CPU via least-squares polynomial fit
    half = window // 2
    # Position vector [-half, ..., 0, ..., +half]
    pos = np.arange(-half, half + 1, dtype=np.float64)
    # Vandermonde matrix for polynomial of degree polyorder
    A = np.vander(pos, polyorder + 1, increasing=True)
    # Pseudo-inverse: pinv(A)[0] gives coefficients to evaluate at x=0
    coeffs = np.linalg.pinv(A)[0]  # shape (window,)

    # Move coefficients to GPU and run as a convolution
    kernel = torch.tensor(coeffs, dtype=torch.float32, device=signal_gpu.device)
    kernel = kernel.flip(0).view(1, 1, -1)   # conv1d uses cross-correlation internally

    x = signal_gpu.view(1, 1, -1)
    pad = window // 2
    x_padded = F.pad(x, (pad, pad), mode='replicate')
    out = F.conv1d(x_padded, kernel)
    return out.squeeze()


# ── Timing helper ────────────────────────────────────────────────────────────

def time_filter(fn, signal, window, epochs, device):
    """
    Runs `fn(signal, window)` for `epochs` iterations and returns
    (result_tensor, gpu_time_ms, cpu_time_ms).

    I measure GPU time using torch CUDA events (most accurate — they sit
    on the CUDA stream itself) and CPU time using Python's time.perf_counter.
    """

    # --- GPU timing ---
    signal_gpu = signal.to(device)
    # Warm-up pass so CUDA JIT / kernel load doesn't pollute timing
    _ = fn(signal_gpu, window)
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event   = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(epochs):
        result_gpu = fn(signal_gpu, window)
    end_event.record()
    torch.cuda.synchronize()
    gpu_ms = start_event.elapsed_time(end_event) / epochs

    # --- CPU timing (same operation, on CPU tensor) ---
    signal_cpu = signal.cpu()
    t0 = time.perf_counter()
    for _ in range(epochs):
        result_cpu = fn(signal_cpu, window)
    cpu_ms = (time.perf_counter() - t0) / epochs * 1000.0

    return result_gpu.cpu(), gpu_ms, cpu_ms


# ── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    # 1. Load Iris dataset
    iris = load_iris()
    X = iris.data   # shape (150, 4) — 150 samples, 4 features

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory // 1024**2} MB")
    print()

    # 2. Decide which features to process
    if args.feature == "all":
        features = list(FEATURE_NAMES.items())
    else:
        features = [(args.feature, FEATURE_NAMES[args.feature])]

    # 3. Decide which filters to apply
    filter_map = {
        "moving_avg": moving_avg_filter,
        "rms":        rms_filter,
        "savgol":     savgol_filter_gpu,
    }
    if args.filter == "all":
        filters = list(filter_map.items())
    else:
        filters = [(args.filter, filter_map[args.filter])]

    # 4. Run every (feature, filter) combination and collect results
    rows = []   # for CSV output

    for feat_name, feat_idx in features:
        signal_np = X[:, feat_idx].astype(np.float32)
        signal    = torch.from_numpy(signal_np)

        print(f"── Feature: {feat_name} ─────────────────────────────")

        for filter_name, filter_fn in filters:
            result, gpu_ms, cpu_ms = time_filter(
                filter_fn, signal, args.window, args.epochs, device
            )
            speedup = cpu_ms / gpu_ms if gpu_ms > 0 else float('inf')

            print(f"  [{filter_name:12s}]  "
                  f"GPU: {gpu_ms:.4f} ms/iter  |  "
                  f"CPU: {cpu_ms:.4f} ms/iter  |  "
                  f"Speedup: {speedup:.2f}x")

            # Keep first 10 values for the CSV so the file is readable
            rows.append({
                "feature":     feat_name,
                "filter":      filter_name,
                "window":      args.window,
                "gpu_ms":      f"{gpu_ms:.6f}",
                "cpu_ms":      f"{cpu_ms:.6f}",
                "speedup":     f"{speedup:.3f}",
                "first10_raw":    " ".join(f"{v:.4f}" for v in signal_np[:10]),
                "first10_filtered": " ".join(f"{v:.4f}" for v in result.numpy()[:10]),
            })

        print()

    # 5. Save results to CSV
    fieldnames = ["feature", "filter", "window", "gpu_ms", "cpu_ms",
                  "speedup", "first10_raw", "first10_filtered"]
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GPU-Accelerated Signal Filtering on Iris Features (PyTorch)"
    )
    parser.add_argument(
        "--feature",
        choices=list(FEATURE_NAMES.keys()) + ["all"],
        default="all",
        help="Iris feature column to process (default: all)"
    )
    parser.add_argument(
        "--filter",
        choices=["moving_avg", "rms", "savgol", "all"],
        default="all",
        help="Filter to apply (default: all)"
    )
    parser.add_argument(
        "--window",
        type=int,
        default=7,
        help="Filter window size, must be odd for savgol (default: 7)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="filter_output.csv",
        help="Output CSV file path (default: filter_output.csv)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of repeat passes for timing accuracy (default: 100)"
    )
    args = parser.parse_args()

    # Enforce odd window for savgol compatibility
    if args.window % 2 == 0:
        args.window += 1
        print(f"[Note] window bumped to {args.window} (must be odd for Savitzky-Golay)")

    main(args)
