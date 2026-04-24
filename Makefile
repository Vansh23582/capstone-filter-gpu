# Makefile — GPU Signal Filter Capstone
#
# Usage:
#   make build-gpu-filter          — compile the CUDA binary
#   make run-gpu-filter ARGS="..." — run with custom args
#   make run-all                   — run all three operations on random data
#   make run-csv                   — run moving_avg on the bundled CSV
#   make clean                     — remove compiled binaries and output files
#
# The Python script (iris_signal_filter.py) does not need make — just run:
#   python iris_signal_filter.py --filter all --window 7

IDIR     = ./
COMPILER = nvcc
# --std c++17 needed for structured bindings (auto [a, b] = ...)
COMPILER_FLAGS = -I$(IDIR) \
                 -I/usr/local/cuda/include \
                 -I/usr/local/cuda/lib64 \
                 -lcudart -lcuda \
                 --std c++17

.PHONY: build-gpu-filter run-gpu-filter run-all run-csv clean

# ── Build ────────────────────────────────────────────────────────────────────

build-gpu-filter: gpu_filter.cu gpu_filter.h
	$(COMPILER) $(COMPILER_FLAGS) gpu_filter.cu -o gpu_filter.exe

# ── Run targets ──────────────────────────────────────────────────────────────

# Generic run — pass ARGS="..." to override
run-gpu-filter: build-gpu-filter
	./gpu_filter.exe $(ARGS)

# Run all three operations on 128 random elements
run-all: build-gpu-filter
	./gpu_filter.exe -n 128 -p demo1 -o moving_avg -t 256 -w 5
	./gpu_filter.exe -n 128 -p demo2 -o rms        -t 256 -w 5
	./gpu_filter.exe -n 128 -p demo3 -o diff        -t 256

# Run moving_avg on bundled CSV signal data
run-csv: build-gpu-filter
	./gpu_filter.exe -f test_signal.csv -p csv_run -o moving_avg -t 256 -w 7

# ── Clean ────────────────────────────────────────────────────────────────────

clean:
	rm -f *.exe output-*.txt filter_output.csv
