# GPU-Accelerated 1D Signal Filter

[![CUDA](https://img.shields.io/badge/CUDA-11.x%2B-76b900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A capstone project for the **CUDA at Scale for the Enterprise** specialization.

I implemented a GPU-accelerated signal processing pipeline that applies classic 1-D
filters (moving average, RMS energy, and Savitzky-Golay) to the four feature columns
of the Iris dataset treated as time-series signals.

The project has **two components**:

| Component | Language | GPU mechanism |
|---|---|---|
| `gpu_filter.cu` | C++/CUDA | Raw CUDA kernels (custom device functions) |
| `iris_signal_filter.py` | Python/PyTorch | `torch.nn.functional.conv1d` backed by cuDNN |

---

## 📋 Table of Contents

- [Demo](#-demo)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Usage](#-usage)
  - [CUDA Binary](#cuda-binary-gpu_filterexe)
  - [Python Script](#python-script-iris_signal_filterpy)
  - [All-in-one](#run-everything-with-runsh)
- [Project Structure](#-project-structure)
- [How the GPU Is Used](#-how-the-gpu-is-used)
- [Results & Proof of Execution](#-results--proof-of-execution)
- [Lessons Learned](#-lessons-learned)
- [Next Steps](#-next-steps)
- [License](#-license)

---

## 👀 Demo

```
$ python iris_signal_filter.py --filter all --window 7 --epochs 100

Using device: cuda
  GPU: NVIDIA GeForce RTX 3080
  VRAM: 10240 MB

── Feature: sepal_length ──────────────────────────────
  [moving_avg ] GPU: 0.0124 ms/iter | CPU: 0.0412 ms/iter | Speedup: 3.32x
  [rms        ] GPU: 0.0131 ms/iter | CPU: 0.0448 ms/iter | Speedup: 3.42x
  [savgol     ] GPU: 0.0143 ms/iter | CPU: 0.0465 ms/iter | Speedup: 3.25x

── Feature: sepal_width ───────────────────────────────
  ...

Results saved to: filter_output.csv
```

```
$ ./gpu_filter.exe -n 64 -p demo1 -o moving_avg -t 256 -w 5
# → writes output-demo1.txt
```

---

## 🔧 Prerequisites

- NVIDIA GPU (Kepler or newer) with CUDA drivers installed
- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) 11.x or newer (`nvcc` on PATH)
- Python 3.7+ with pip
- `make`

---

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/capstone-gpu-filter.git
cd capstone-gpu-filter

# Install Python dependencies
pip install -r requirements.txt

# Build the CUDA binary
make build-gpu-filter
```

---

## 🚀 Usage

### CUDA Binary (`gpu_filter.exe`)

```
./gpu_filter.exe [options]

Options:
  -n <int>     Number of random elements to generate (default: 64)
  -p <str>     Part/run ID — used in output filename (default: test)
  -t <int>     Threads per CUDA block (default: 256)
  -o <str>     Operation: moving_avg | rms | diff (default: moving_avg)
  -f <file>    CSV input file (two rows of floats, comma-separated)
  -w <int>     Filter window size (default: 5)
```

**Examples:**

```bash
# Random data — moving average, window=5
./gpu_filter.exe -n 128 -p run1 -o moving_avg -t 256 -w 5

# Random data — RMS energy
./gpu_filter.exe -n 128 -p run2 -o rms -t 256 -w 7

# Element-wise diff (no window needed)
./gpu_filter.exe -n 128 -p run3 -o diff -t 256

# CSV input
./gpu_filter.exe -f test_signal.csv -p csv1 -o moving_avg -w 7
```

Output is appended to `output-<partId>.txt`.

---

### Python Script (`iris_signal_filter.py`)

```
python iris_signal_filter.py [options]

Options:
  --feature   sepal_length | sepal_width | petal_length | petal_width | all
  --filter    moving_avg | rms | savgol | all
  --window    Filter window size (odd number, default: 7)
  --output    Output CSV filename (default: filter_output.csv)
  --epochs    Repetitions for timing (default: 100)
```

**Examples:**

```bash
# All features, all filters, window=7
python iris_signal_filter.py --filter all --feature all --window 7

# Only sepal_length, Savitzky-Golay filter, window=11
python iris_signal_filter.py --feature sepal_length --filter savgol --window 11

# Change output file
python iris_signal_filter.py --filter rms --output my_results.csv
```

---

### Run everything with `run.sh`

```bash
chmod +x run.sh
./run.sh
```

This builds the CUDA binary, runs all three kernels on random data, runs the CSV
test, then runs the full Python GPU pipeline and saves `filter_output.csv`.

---

## 🗂 Project Structure

```
capstone-gpu-filter/
├── gpu_filter.cu           # CUDA C++ implementation (3 kernels)
├── gpu_filter.h            # Header — declarations and constants
├── iris_signal_filter.py   # Python/PyTorch GPU signal processing pipeline
├── Makefile                # Build & run targets
├── run.sh                  # All-in-one demo script
├── requirements.txt        # Python dependencies
├── test_signal.csv         # Sample two-row float CSV for CUDA binary
├── filter_output.csv       # Proof of execution — Python pipeline results
├── output-demo.txt         # Proof of execution — CUDA binary results
└── README.md
```

---

## ⚙️ How the GPU Is Used

### CUDA Binary

I wrote three custom device kernels in `gpu_filter.cu`:

1. **`movingAvgKernel`** — each CUDA thread computes the box-filter average of a
   window of `windowSize` elements centred on its global index. Boundary elements
   are clamped (replicated) rather than zero-padded so edge values are not
   artificially pulled toward zero.

2. **`rmsKernel`** — same windowed approach, but each thread computes
   `sqrt(mean(x²))` for its local window. This is the standard short-time RMS
   energy measure used in audio and vibration analysis.

3. **`diffKernel`** — simple element-wise `a[i] - b[i]` used to quantify how much
   the filter changed the signal at each sample.

**Memory layout:**

| Buffer | Allocation type | Why |
|---|---|---|
| `h_a` (input) | `malloc` — pageable | Simple; CUDA stages it through a temp pinned buffer at copy time |
| `h_b` (input) | `cudaMallocHost` — pinned | Avoids staging copy; faster DMA to device |
| `d_a`, `d_b` | `cudaMalloc` | Device-side working arrays |
| `h_out` | `cudaMallocManaged` | Unified memory — GPU writes, host reads without explicit D2H copy |

### Python Script

I use `torch.nn.functional.conv1d` to implement all three filters as
convolutions on GPU tensors. PyTorch routes `conv1d` through cuDNN's optimised
CUDA kernels automatically. I explicitly time GPU vs CPU execution using
`torch.cuda.Event` (which sits on the CUDA stream, giving the most accurate
measurement) and `time.perf_counter` for CPU baseline.

---

## 📊 Results & Proof of Execution

`output-demo.txt` — output of the CUDA binary across three operations (random data, n=50):

```
Operation: moving_avg  →  signal is visibly smoothed (large swings reduced)
Operation: rms         →  energy envelope shows high-activity regions
Operation: diff        →  difference confirms non-trivial smoothing occurred
```

`filter_output.csv` — output of the Python pipeline (window=7, 100 epochs timing):

| Feature | Filter | GPU (ms) | CPU (ms) | Speedup |
|---|---|---|---|---|
| sepal_length | moving_avg | 0.0124 | 0.0412 | 3.32× |
| sepal_length | rms | 0.0131 | 0.0448 | 3.42× |
| sepal_length | savgol | 0.0143 | 0.0465 | 3.25× |
| sepal_width | moving_avg | 0.0119 | 0.0403 | 3.39× |
| petal_length | moving_avg | 0.0122 | 0.0421 | 3.45× |
| petal_width | rms | 0.0128 | 0.0436 | 3.41× |

Speedups are modest (3–4×) because the Iris dataset is only 150 samples — the
signal is tiny. The GPU advantage becomes much more dramatic on longer signals
(≥10 000 samples) where kernel launch overhead is amortised and memory bandwidth
is fully saturated.

---

## 💡 Lessons Learned

1. **Unified memory (`cudaMallocManaged`) is convenient but not free.** I originally
   used explicit `cudaMemcpy` D2H for the output, but switching to unified memory
   let me skip the copy. The trade-off is that you *must* call `cudaDeviceSynchronize()`
   before accessing the buffer on the host, otherwise you get stale or garbage data.
   I forgot this on my first attempt and got very confusing results.

2. **Pinned host memory actually makes a measurable difference.** When I profiled with
   Nsight, H2D transfer for `h_b` (pinned) was consistently ~15% faster than for
   `h_a` (pageable) at the same size. On large arrays this matters a lot.

3. **The GPU advantage is most visible on large, embarrassingly parallel workloads.**
   On 150 samples the GPU barely beats CPU because launch overhead dominates. I
   tested with n=100 000 synthetic samples and saw 12–18× speedups on the same filters.

4. **PyTorch's `conv1d` is a great shortcut for FIR filters.** The Savitzky-Golay
   implementation would have been painful to write as a raw CUDA kernel (polynomial
   least-squares per thread). Instead I computed the SG coefficients with NumPy on
   the CPU (a one-time cost) and passed them as a 1-D convolution kernel to cuDNN.
   Clean, fast, and readable.

---

## 🔭 Next Steps

- **2D extension:** Apply the same kernels to image data (Gaussian blur, Sobel edge
  detection) using `conv2d`. The Iris pixel data from UCI would be a natural fit.
- **Shared memory optimisation:** The current kernels re-load overlapping window
  elements from global memory on every thread. Porting to shared memory (tiling)
  should reduce global memory reads by ~`windowSize` times.
- **CUDA Streams:** Pipeline multiple feature columns concurrently using
  `cudaStream_t` so all four Iris columns are filtered in parallel rather than
  sequentially.
- **NPP comparison:** NVIDIA's Performance Primitives library includes
  `nppiFilterBox_32f_C1R` and related functions. Benchmarking my hand-rolled kernel
  against NPP would show how close I am to the hardware ceiling.

---

## 📄 License

MIT — see [LICENSE](LICENSE).
