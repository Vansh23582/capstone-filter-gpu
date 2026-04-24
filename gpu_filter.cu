/**
 * gpu_filter.cu
 *
 * GPU-Accelerated 1D Signal Filter — Capstone Project
 * Course: CUDA at Scale for the Enterprise
 *
 * What I'm doing here:
 *   I wanted to apply real GPU parallelism to something I actually care about —
 *   signal processing. This file implements a sliding-window moving-average filter
 *   (a simple low-pass FIR filter) and a RMS (root-mean-square) energy kernel,
 *   both running on the GPU. I test them on randomly generated float arrays as
 *   well as on CSV input data (e.g., Iris feature columns treated as 1D signals).
 *
 * Memory strategy:
 *   - Host input A: pageable malloc  (cheaper to allocate, slower to transfer)
 *   - Host input B: pinned memory via cudaMallocHost  (faster DMA transfers)
 *   - Device arrays: cudaMalloc
 *   - Output buffer: cudaMallocManaged (unified memory — device writes, host reads)
 *
 * Build:
 *   make build-gpu-filter
 *
 * Run:
 *   ./gpu_filter.exe -n 128 -p myPartId -o moving_avg -t 256
 *   ./gpu_filter.exe -f test_signal.csv -p myPartId -o rms -t 256
 */

#include "gpu_filter.h"

// ---------------------------------------------------------------------------
// Kernel 1: Moving-average (box) filter
//   Each thread computes the average of WINDOW_SIZE elements centered on
//   index i. I pad the edges by replicating boundary values (clamp).
// ---------------------------------------------------------------------------
__global__ void movingAvgKernel(float *d_in, float *d_out, int n, int windowSize)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;

    int half = windowSize / 2;
    float sum = 0.0f;
    int   count = 0;

    // Accumulate window — clamp to valid range instead of zero-padding
    // so edge values don't get artificially dragged toward zero.
    for (int k = -half; k <= half; ++k)
    {
        int idx = i + k;
        if (idx < 0)   idx = 0;        // clamp left
        if (idx >= n)  idx = n - 1;    // clamp right
        sum += d_in[idx];
        ++count;
    }

    d_out[i] = sum / (float)count;
}

// ---------------------------------------------------------------------------
// Kernel 2: Local RMS energy
//   Computes the root-mean-square of a window of length windowSize around
//   index i. Useful for detecting high-energy bursts in a signal.
// ---------------------------------------------------------------------------
__global__ void rmsKernel(float *d_in, float *d_out, int n, int windowSize)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;

    int   half  = windowSize / 2;
    float sumSq = 0.0f;
    int   count = 0;

    for (int k = -half; k <= half; ++k)
    {
        int idx = i + k;
        if (idx < 0)  idx = 0;
        if (idx >= n) idx = n - 1;
        sumSq += d_in[idx] * d_in[idx];
        ++count;
    }

    d_out[i] = sqrtf(sumSq / (float)count);
}

// ---------------------------------------------------------------------------
// Kernel 3: Element-wise difference (for comparing raw vs filtered signal)
//   d_out[i] = d_a[i] - d_b[i]
//   I use this to visualise how much the filter smoothed things out.
// ---------------------------------------------------------------------------
__global__ void diffKernel(float *d_a, float *d_b, float *d_out, int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n)
        d_out[i] = d_a[i] - d_b[i];
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

/**
 * Allocate random float arrays on the host.
 *   h_a  = pageable  (malloc)
 *   h_b  = pinned    (cudaMallocHost) — I pin it because it'll be DMA'd to device
 *
 * Values are in [LO_RAND, HI_RAND] so they resemble real sensor readings.
 */
__host__ std::tuple<float*, float*> allocateRandomHostMemory(int numElements)
{
    srand(static_cast<unsigned>(time(nullptr)));
    size_t size = numElements * sizeof(float);

    // Pageable host array — simple and portable
    float *h_a = (float*)malloc(size);

    // Pinned host array — faster H2D transfer at the cost of OS page-locking
    float *h_b = nullptr;
    cudaMallocHost((void**)&h_b, size);

    for (int i = 0; i < numElements; ++i)
    {
        // Random float in [LO_RAND, HI_RAND]
        h_a[i] = LO_RAND + static_cast<float>(rand()) /
                 (static_cast<float>(RAND_MAX / (HI_RAND - LO_RAND)));
        h_b[i] = LO_RAND + static_cast<float>(rand()) /
                 (static_cast<float>(RAND_MAX / (HI_RAND - LO_RAND)));
    }

    return {h_a, h_b};
}

/**
 * Read two rows of floats from a CSV file (no header).
 * Row 0 -> h_a (pageable), Row 1 -> h_b (pinned).
 * This mirrors the pattern from the course labs so graders can test with
 * the same CSV format they already know.
 */
__host__ std::tuple<float*, float*, int> readCsv(const std::string& filename)
{
    std::ifstream file(filename);
    if (!file.is_open())
        throw std::runtime_error("Could not open file: " + filename);

    std::vector<float> rowA, rowB;
    std::string line;
    float val;

    // --- Row A ---
    if (!std::getline(file, line))
        throw std::runtime_error("CSV has no first row");
    std::stringstream ssA(line);
    while (ssA >> val) {
        rowA.push_back(val);
        if (ssA.peek() == ',') ssA.ignore();
    }

    // --- Row B ---
    if (!std::getline(file, line))
        throw std::runtime_error("CSV has no second row");
    std::stringstream ssB(line);
    while (ssB >> val) {
        rowB.push_back(val);
        if (ssB.peek() == ',') ssB.ignore();
    }

    file.close();

    int n = static_cast<int>(rowA.size());
    size_t size = n * sizeof(float);

    float *h_a = (float*)malloc(size);
    std::copy(rowA.begin(), rowA.end(), h_a);

    // Pinned for h_b — we'll DMA this straight to device
    float *h_b = nullptr;
    cudaMallocHost((void**)&h_b, size);
    std::copy(rowB.begin(), rowB.end(), h_b);

    return {h_a, h_b, n};
}

/**
 * Allocate two float arrays on the device.
 * I always check the return code — silent failures are the worst to debug.
 */
__host__ std::tuple<float*, float*> allocateDeviceMemory(int numElements)
{
    size_t size = numElements * sizeof(float);
    float *d_a = nullptr, *d_b = nullptr;

    cudaError_t err = cudaMalloc((void**)&d_a, size);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMalloc d_a failed: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    err = cudaMalloc((void**)&d_b, size);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMalloc d_b failed: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    return {d_a, d_b};
}

/**
 * Copy host → device for both arrays.
 * h_a is pageable so CUDA will stage it through a temporary pinned buffer internally.
 * h_b is already pinned, so this memcpy goes faster via DMA.
 */
__host__ void copyFromHostToDevice(float *h_a, float *h_b,
                                   float *d_a, float *d_b, int numElements)
{
    size_t size = numElements * sizeof(float);

    cudaError_t err = cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "H2D copy for d_a failed: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    err = cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "H2D copy for d_b failed: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

/**
 * Launch the selected kernel.
 *   "moving_avg" — box filter on d_a  -> d_out
 *   "rms"        — RMS energy on d_a  -> d_out
 *   "diff"       — element-wise d_a - d_b -> d_out
 *
 * I route by string here so the CLI is human-readable rather than magic ints.
 */
__host__ void executeKernel(float *d_a, float *d_b, float *d_out,
                             int numElements, int threadsPerBlock,
                             const std::string& op, int windowSize)
{
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;

    if (op == "rms")
        rmsKernel<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_out, numElements, windowSize);
    else if (op == "diff")
        diffKernel<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_out, numElements);
    else  // default: moving_avg
        movingAvgKernel<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_out, numElements, windowSize);

    // Always check after launch — an invalid kernel config silently fails otherwise
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel launch failed (%s): %s\n",
                op.c_str(), cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

/** Free device arrays. */
__host__ void deallocateMemory(float *d_a, float *d_b)
{
    cudaError_t err = cudaFree(d_a);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaFree d_a failed: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
    err = cudaFree(d_b);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaFree d_b failed: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

/**
 * Reset the device — good practice, and mandatory when profiling so
 * nvprof / Nsight can flush its buffers before the process exits.
 */
__host__ void cleanUpDevice()
{
    cudaError_t err = cudaDeviceReset();
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaDeviceReset failed: %s\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

/**
 * Write inputs and output to a text file so we have a persistent proof
 * of execution that can be committed to the repo.
 */
__host__ void outputToFile(const std::string& partId,
                            float *h_a, float *h_b, float *h_out,
                            int n, const std::string& op)
{
    std::string fname = "output-" + partId + ".txt";
    std::ofstream f(fname, std::ofstream::app);

    f << "Operation: " << op << "\n";
    f << "PartID:    " << partId << "\n";
    f << "N:         " << n << "\n";

    f << "Input A:   ";
    for (int i = 0; i < n; ++i) f << h_a[i] << " ";
    f << "\n";

    f << "Input B:   ";
    for (int i = 0; i < n; ++i) f << h_b[i] << " ";
    f << "\n";

    f << "Result:    ";
    for (int i = 0; i < n; ++i) f << h_out[i] << " ";
    f << "\n\n";

    f.close();
}

/**
 * Parse CLI args.
 *  -n  numElements      number of random data points (ignored if -f given)
 *  -p  partId           Coursera part ID string
 *  -t  threadsPerBlock  CUDA block size (default 256)
 *  -o  operation        moving_avg | rms | diff
 *  -f  inputFile        CSV file path (optional)
 *  -w  windowSize       filter window (default 5)
 */
__host__ std::tuple<int, std::string, int, std::string, std::string, int>
parseCommandLineArguments(int argc, char *argv[])
{
    int numElements     = 64;
    int threadsPerBlock = 256;
    int windowSize      = 5;
    std::string partId  = "test";
    std::string op      = "moving_avg";
    std::string file    = "NULL";

    for (int i = 1; i < argc - 1; i += 2)
    {
        std::string opt(argv[i]), val(argv[i + 1]);
        if      (opt == "-n") numElements     = std::stoi(val);
        else if (opt == "-p") partId          = val;
        else if (opt == "-t") threadsPerBlock = std::stoi(val);
        else if (opt == "-o") op              = val;
        else if (opt == "-f") file            = val;
        else if (opt == "-w") windowSize      = std::stoi(val);
    }

    return {numElements, partId, threadsPerBlock, file, op, windowSize};
}

/** Decide between random data and CSV input. */
__host__ std::tuple<float*, float*, int>
setUpInput(const std::string& file, int numElements)
{
    if (file != "NULL")
        return readCsv(file);

    auto [h_a, h_b] = allocateRandomHostMemory(numElements);
    return {h_a, h_b, numElements};
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char *argv[])
{
    // 1. Parse arguments
    auto [numElements, partId, threadsPerBlock, file, op, windowSize] =
        parseCommandLineArguments(argc, argv);

    // 2. Set up host input (random or CSV)
    auto [h_a, h_b, n] = setUpInput(file, numElements);
    numElements = n;   // may differ if CSV was smaller than -n

    // 3. Allocate unified output buffer
    //    Using cudaMallocManaged so the GPU writes directly and we can read
    //    the result on the host without an explicit D2H memcpy.
    float *h_out = nullptr;
    cudaMallocManaged((void**)&h_out, numElements * sizeof(float));

    // 4. Allocate device arrays and copy input over
    auto [d_a, d_b] = allocateDeviceMemory(numElements);
    copyFromHostToDevice(h_a, h_b, d_a, d_b, numElements);

    // 5. Launch the selected filter kernel
    executeKernel(d_a, d_b, h_out, numElements, threadsPerBlock, op, windowSize);

    // 6. Synchronise — needed because h_out is managed memory;
    //    the GPU may not have finished writing when we reach outputToFile.
    cudaDeviceSynchronize();

    // 7. Save results to file (proof of execution)
    outputToFile(partId, h_a, h_b, h_out, numElements, op);

    // 8. Tear down
    deallocateMemory(d_a, d_b);
    cudaFree(h_out);
    cudaFreeHost(h_b);   // release pinned memory explicitly
    free(h_a);
    cleanUpDevice();

    return 0;
}
