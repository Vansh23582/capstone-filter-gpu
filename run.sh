#!/usr/bin/env bash
# run.sh — Quick demo of the GPU Signal Filter Capstone
#
# This script runs both components:
#   1. The CUDA binary (gpu_filter.exe) with three different operations
#   2. The Python/PyTorch script (iris_signal_filter.py) on the full Iris dataset
#
# Prerequisites:
#   - NVIDIA GPU with CUDA drivers installed
#   - nvcc (CUDA Toolkit) on PATH
#   - Python 3.7+  with:  pip install -r requirements.txt

set -e   # exit immediately on any error

echo "====================================================="
echo "  GPU Signal Filter — Capstone Demonstration"
echo "====================================================="

# ── Step 1: Build the CUDA binary ──────────────────────────────────────────
echo ""
echo "[1/4] Building CUDA binary..."
make build-gpu-filter

# ── Step 2: Run CUDA binary — random data, three operations ────────────────
echo ""
echo "[2/4] Running CUDA kernels on random data (n=64)..."
./gpu_filter.exe -n 64 -p run_sh_avg  -o moving_avg -t 256 -w 5
./gpu_filter.exe -n 64 -p run_sh_rms  -o rms        -t 256 -w 5
./gpu_filter.exe -n 64 -p run_sh_diff -o diff        -t 256
echo "      Output written to output-run_sh_*.txt"

# ── Step 3: Run CUDA binary — CSV input ────────────────────────────────────
echo ""
echo "[3/4] Running CUDA moving_avg kernel on test_signal.csv..."
./gpu_filter.exe -f test_signal.csv -p run_sh_csv -o moving_avg -t 256 -w 7
echo "      Output written to output-run_sh_csv.txt"

# ── Step 4: Run Python/PyTorch GPU pipeline ────────────────────────────────
echo ""
echo "[4/4] Running Python/PyTorch GPU filters on Iris dataset..."
python iris_signal_filter.py \
    --filter all \
    --feature all \
    --window 7 \
    --epochs 100 \
    --output filter_output.csv
echo "      Results saved to filter_output.csv"

echo ""
echo "====================================================="
echo "  All done! Check output-*.txt and filter_output.csv"
echo "====================================================="
