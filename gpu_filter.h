/**
 * gpu_filter.h
 *
 * Header for gpu_filter.cu — declares all host and device functions,
 * common includes, and the tuneable constants I use throughout the project.
 *
 * I keep everything in one header so the build stays simple:
 *   nvcc gpu_filter.cu -o gpu_filter.exe
 */

#ifndef GPU_FILTER_H
#define GPU_FILTER_H

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>

#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <algorithm>   // std::copy
#include <cstdio>      // fprintf, stderr

// ---------------------------------------------------------------------------
// Tunable constants
// ---------------------------------------------------------------------------

/** Random float generation range — loosely mimics normalised sensor data. */
#define LO_RAND  -50.0f
#define HI_RAND   50.0f

/** Default filter window size (used when -w is not supplied). */
#define DEFAULT_WINDOW 5

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

/**
 * movingAvgKernel
 * Each thread computes the box-filter average of windowSize elements
 * centred on its global index, clamping at boundaries.
 */
__global__ void movingAvgKernel(float *d_in, float *d_out, int n, int windowSize);

/**
 * rmsKernel
 * Each thread computes the root-mean-square energy of a local window.
 */
__global__ void rmsKernel(float *d_in, float *d_out, int n, int windowSize);

/**
 * diffKernel
 * Element-wise subtraction: d_out[i] = d_a[i] - d_b[i].
 * Handy for measuring how much smoothing the filter applied.
 */
__global__ void diffKernel(float *d_a, float *d_b, float *d_out, int n);

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

__host__ std::tuple<float*, float*>
    allocateRandomHostMemory(int numElements);

__host__ std::tuple<float*, float*, int>
    readCsv(const std::string& filename);

__host__ std::tuple<float*, float*>
    allocateDeviceMemory(int numElements);

__host__ void copyFromHostToDevice(float *h_a, float *h_b,
                                   float *d_a, float *d_b, int numElements);

__host__ void executeKernel(float *d_a, float *d_b, float *d_out,
                             int numElements, int threadsPerBlock,
                             const std::string& op, int windowSize);

__host__ void deallocateMemory(float *d_a, float *d_b);

__host__ void cleanUpDevice();

__host__ void outputToFile(const std::string& partId,
                            float *h_a, float *h_b, float *h_out,
                            int n, const std::string& op);

__host__ std::tuple<int, std::string, int, std::string, std::string, int>
    parseCommandLineArguments(int argc, char *argv[]);

__host__ std::tuple<float*, float*, int>
    setUpInput(const std::string& file, int numElements);

#endif // GPU_FILTER_H
