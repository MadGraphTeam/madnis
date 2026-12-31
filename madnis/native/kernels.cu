// CUDA kernels for the splines, compiled at runtime by native/cuda.py. MADNIS_BOUNDS contains the
// boundaries of the spline, and MADNIS_BLOCK_SIZE the number of threads per block. transforms.h is
// inserted by python. The same code is used for AMD GPUs, where it is compiled as HIP code.

#define MADNIS_FUNC __device__ inline
#define MADNIS_UNROLL _Pragma("unroll")
#ifdef __HIP__
// without the number of threads and with function calls, the compiler has not enough registers
#define MADNIS_KERNEL(threads) __global__ __launch_bounds__(threads)
#define MADNIS_NOINLINE MADNIS_FUNC
#else
#define MADNIS_KERNEL(threads) __global__
#define MADNIS_NOINLINE __device__ __noinline__
#endif

template <class T> MADNIS_FUNC T select(bool mask, T a, T b) { return mask ? a : b; }
MADNIS_FUNC float vexp(float x) { return expf(x); }
MADNIS_FUNC double vexp(double x) { return exp(x); }
MADNIS_FUNC float vlog(float x) { return logf(x); }
MADNIS_FUNC double vlog(double x) { return log(x); }
MADNIS_FUNC float vlog1p(float x) { return log1pf(x); }
MADNIS_FUNC double vlog1p(double x) { return log1p(x); }
MADNIS_FUNC float vsqrt(float x) { return sqrtf(x); }
MADNIS_FUNC double vsqrt(double x) { return sqrt(x); }
MADNIS_FUNC float vabs(float x) { return fabsf(x); }
MADNIS_FUNC double vabs(double x) { return fabs(x); }

#include "transforms.h"

template <class T> struct Array {
    T* data;
    MADNIS_FUNC T& operator()(int k) const { return data[k]; }
};
template <class T> struct Tape {
    Array<T> prob, sel;
};

template <class T> MADNIS_FUNC bool is_inside(int dims, const T* x, T low, T high) {
    bool inside = true;
    for (int j = 0; j < dims; ++j) inside = inside && x[j] >= low && x[j] <= high;
    return inside;
}

// one thread per sample
template <class T, class Spline, int BINS, bool INVERSE>
MADNIS_KERNEL(MADNIS_BLOCK_SIZE) void spline_forward(
    int n, int dims, const T* __restrict__ x, const T* __restrict__ params, T* __restrict__ out,
    T* __restrict__ logdet
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr madnis::Bounds<T> bounds = MADNIS_BOUNDS;
    constexpr int n_params = Spline::params(BINS);
    x += i * dims;
    params += i * dims * n_params;
    out += i * dims;
    const bool inside = is_inside(dims, x, bounds.low, bounds.high);
    T sum = 0;
    for (int j = 0; j < dims; ++j) {
        T prob[n_params], sel[Spline::TAPE], y, l;
        const Tape<T> tape{{prob}, {sel}};
        Spline::forward(bounds, BINS, INVERSE, x[j], Array<const T>{params + j * n_params}, tape, y, l);
        out[j] = inside ? y : x[j];
        sum += l;
    }
    logdet[i] = inside ? sum : T(0);
}

template <class T, class Spline, int BINS, bool INVERSE>
MADNIS_KERNEL(MADNIS_BLOCK_SIZE) void spline_backward(
    int n, int dims, const T* __restrict__ x, const T* __restrict__ params,
    const T* __restrict__ grad_out, const T* __restrict__ grad_logdet, T* __restrict__ grad_x,
    T* __restrict__ grad_params
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr madnis::Bounds<T> bounds = MADNIS_BOUNDS;
    constexpr int n_params = Spline::params(BINS);
    x += i * dims;
    params += i * dims * n_params;
    grad_out += i * dims;
    grad_x += i * dims;
    grad_params += i * dims * n_params;
    const bool inside = is_inside(dims, x, bounds.low, bounds.high);
    for (int j = 0; j < dims; ++j) {
        T prob[n_params], sel[Spline::TAPE], grad[n_params], y, l, gx;
        const Tape<T> tape{{prob}, {sel}};
        Spline::forward(bounds, BINS, INVERSE, x[j], Array<const T>{params + j * n_params}, tape, y, l);
        Spline::backward(bounds, BINS, INVERSE, grad_out[j], grad_logdet[i], tape, Array<T>{grad}, gx);
        grad_x[j] = inside ? gx : grad_out[j];
        for (int k = 0; k < n_params; ++k) grad_params[j * n_params + k] = inside ? grad[k] : T(0);
    }
}
