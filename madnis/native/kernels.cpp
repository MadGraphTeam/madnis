// CPU kernels for the MadNIS flow.
//
// The samples are sorted by channel and split up into chunks. Every chunk goes through all coupling
// blocks, i.e. the subnets and the splines, before the next one is evaluated, so that all
// intermediate results stay in the cache. Inside a chunk, the memory layout is (feature, sample) and
// the operations are vectorized over the samples. Only the matrix products depend on the channel, so
// everything else is evaluated for all channels of a chunk together. The backward pass uses chunks
// with one channel and evaluates them again, so that nothing has to be stored between the forward and
// the backward pass.
//
// The library does not depend on python or torch. It is compiled for several instruction sets, and
// python loads the best one.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define MADNIS_BYTES 64
#define MADNIS_ROWS 8 // rows of the matrix evaluated together, chosen to use all registers
#elif defined(__AVX__)
#define MADNIS_BYTES 32
#define MADNIS_ROWS 4
#elif defined(__aarch64__)
#define MADNIS_BYTES 16
#define MADNIS_ROWS 8
#else
#define MADNIS_BYTES 16
#define MADNIS_ROWS 4
#endif

#define INLINE inline __attribute__((always_inline))
#define MADNIS_FUNC INLINE

namespace {

template <class T> struct Simd;
template <> struct Simd<float> {
    typedef float V __attribute__((vector_size(MADNIS_BYTES)));
    typedef int32_t I __attribute__((vector_size(MADNIS_BYTES)));
};
template <> struct Simd<double> {
    typedef double V __attribute__((vector_size(MADNIS_BYTES)));
    typedef int64_t I __attribute__((vector_size(MADNIS_BYTES)));
};
using Vf = Simd<float>::V;
using Vd = Simd<double>::V;
using If = Simd<float>::I;
using Id = Simd<double>::I;

INLINE Vf select(If m, Vf a, Vf b) { return m ? a : b; }
INLINE Vd select(Id m, Vd a, Vd b) { return m ? a : b; }
template <class V> INLINE V vabs(V x) { return select(x < 0, V(-x), x); }

// sum of all elements, adds the two halves of the vector until two elements are left
template <class T, class V> INLINE T vsum(V x) {
    constexpr std::size_t half = sizeof(V) / 2;
    if constexpr (half == sizeof(T)) {
        return x[0] + x[1];
    } else {
        typedef T Half __attribute__((vector_size(half)));
        Half a, b;
        std::memcpy(&a, &x, half);
        std::memcpy(&b, reinterpret_cast<const char*>(&x) + half, half);
        return vsum<T>(Half(a + b));
    }
}

template <class T, class V> INLINE V vsqrt_impl(V x) {
    alignas(MADNIS_BYTES) T a[sizeof(V) / sizeof(T)];
    std::memcpy(a, &x, sizeof(V));
    for (std::size_t i = 0; i < sizeof(V) / sizeof(T); ++i) a[i] = std::sqrt(a[i]);
    std::memcpy(&x, a, sizeof(V));
    return x;
}
INLINE Vf vsqrt(Vf x) { return vsqrt_impl<float>(x); }
INLINE Vd vsqrt(Vd x) { return vsqrt_impl<double>(x); }

// exp(x) = 2^n exp(r) with |r| < log(2) / 2 and a Taylor series for exp(r)
INLINE Vf vexp(Vf x) {
    x = select(x < -87.0f, Vf{} - 87.0f, x);
    x = select(x > 88.0f, Vf{} + 88.0f, x);
    const Vf shift = Vf{} + 12582912.0f; // 1.5 * 2^23, rounds to integers
    const Vf t = x * 1.44269504088896341f + shift;
    const If n = (If)t - (If)shift;
    const Vf nf = t - shift;
    const Vf r = (x - nf * 0.693359375f) + nf * 2.12194440e-4f;
    Vf p = r * (1.0f / 5040) + 1.0f / 720;
    p = p * r + 1.0f / 120;
    p = p * r + 1.0f / 24;
    p = p * r + 1.0f / 6;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    return p * (Vf)((n + 127) << 23);
}
INLINE Vd vexp(Vd x) {
    x = select(x < -708.0, Vd{} - 708.0, x);
    x = select(x > 709.0, Vd{} + 709.0, x);
    const Vd shift = Vd{} + 6755399441055744.0; // 1.5 * 2^52
    const Vd t = x * 1.44269504088896340736 + shift;
    const Id n = (Id)t - (Id)shift;
    const Vd nf = t - shift;
    const Vd r = (x - nf * 6.93145751953125e-1) - nf * 1.42860682030941723212e-6;
    Vd p = r * (1.0 / 6227020800.0) + 1.0 / 479001600.0;
    for (double c : {1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0,
                     1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0})
        p = p * r + c;
    return p * (Vd)((n + 1023) << 52);
}

// log(2^e (1 + f)) = e log(2) + 2 artanh(f / (2 + f)) for f between 1/sqrt(2) - 1 and sqrt(2) - 1
INLINE Vf log_series(Vf f, Vf e) {
    const Vf s = f / (2.0f + f), z = s * s;
    Vf p = z * (1.0f / 9) + 1.0f / 7;
    p = p * z + 1.0f / 5;
    p = p * z + 1.0f / 3;
    p = p * z;
    return e * 0.693359375f + (2.0f * s + (2.0f * s * p - e * 2.12194440e-4f));
}
INLINE Vd log_series(Vd f, Vd e) {
    const Vd s = f / (2.0 + f), z = s * s;
    Vd p = z * (1.0 / 23) + 1.0 / 21;
    for (double c : {1.0 / 19, 1.0 / 17, 1.0 / 15, 1.0 / 13, 1.0 / 11, 1.0 / 9, 1.0 / 7, 1.0 / 5, 1.0 / 3})
        p = p * z + c;
    p = p * z;
    return e * 6.93145751953125e-1 + (2.0 * s + (2.0 * s * p + e * 1.42860682030941723212e-6));
}
// for positive numbers
INLINE Vf vlog(Vf x) {
    const If bits = (If)x - 0x3f3504f3; // bits of 1 / sqrt(2)
    const If e = bits >> 23;
    const Vf m = (Vf)((If)x - (e << 23));
    return select(x == x, log_series(m - 1.0f, __builtin_convertvector(e, Vf)), x);
}
INLINE Vd vlog(Vd x) {
    const Id bits = (Id)x - 0x3fe6a09e667f3bcdLL;
    const Id e = bits >> 52;
    const Vd m = (Vd)((Id)x - (e << 52));
    return select(x == x, log_series(m - 1.0, __builtin_convertvector(e, Vd)), x);
}
// for numbers between 0 and 1
template <class V> INLINE V vlog1p(V x) {
    const auto big = x > 0.41421356f;
    const V zero = x * 0;
    return log_series(select(big, V((x - 1) / 2), x), select(big, V(zero + 1), zero));
}

} // namespace

#include "transforms.h"

namespace {

constexpr int CHUNK = 256; // samples per chunk
constexpr int MIN_PART = 512; // minimal number of samples to split up a channel between threads

extern "C" typedef void (*GompParallel)(void (*)(void*), void*, unsigned, unsigned);
// matrix product from BLAS, c = alpha op(a) op(b) + beta c for arrays in column-major order
template <class T>
using Gemm = void (*)(
    const char* trans_a, const char* trans_b, const int* m, const int* n, const int* k, const T* alpha,
    const T* a, const int* lda, const T* b, const int* ldb, const T* beta, T* c, const int* ldc
);

// Calls func(i) for all i < n with several threads. If torch uses OpenMP, its threads are used.
template <class Func> void parallel(int threads, int64_t n, GompParallel gomp, const Func& func) {
    threads = int(std::min<int64_t>(threads, n));
    if (threads <= 1) {
        for (int64_t i = 0; i < n; ++i) func(i);
        return;
    }
    struct Data {
        const Func& func;
        std::atomic<int64_t> next;
        int64_t n;
    } data{func, {0}, n};
    auto run = [](void* ptr) {
        Data& d = *static_cast<Data*>(ptr);
        for (int64_t i; (i = d.next.fetch_add(1)) < d.n;) d.func(i);
    };
    if (gomp) {
        gomp(run, &data, unsigned(threads), 0);
    } else {
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(run, &data);
        run(&data);
        for (auto& thread : pool) thread.join();
    }
}

// memory that is kept by every thread and reused
struct Arena {
    std::unique_ptr<char, void (*)(void*)> data{nullptr, std::free};
    std::size_t size = 0, used = 0;
    void reset(std::size_t bytes) {
        used = 0;
        if (bytes > size) {
            size = (bytes + 4095) / 4096 * 4096;
            data.reset(static_cast<char*>(std::aligned_alloc(4096, size)));
        }
    }
    template <class T> T* get(std::size_t n) {
        T* ptr = reinterpret_cast<T*>(data.get() + used);
        // one additional cache line, otherwise different arrays use the same cache sets
        used += (n * sizeof(T) + 63) / 64 * 64 + 64;
        return ptr;
    }
};
thread_local Arena arena;

template <class T> struct Matrix {
    using V = typename Simd<T>::V;
    static constexpr int W = MADNIS_BYTES / sizeof(T);
    // distance between two features in the work arrays. For a power of two, many features would
    // use the same part of the L1 cache
    static constexpr int STRIDE = CHUNK + 64 / sizeof(T);

    static INLINE V load(const T* p) {
        V v;
        std::memcpy(&v, p, sizeof(V));
        return v;
    }
    static INLINE void store(T* p, V v) { std::memcpy(p, &v, sizeof(V)); }

    // y(o, s) = b(o) + sum_i w(o * rs + i * cs) x(i, s) for R rows o and N vectors of columns s
    template <int R, int N>
    static INLINE void multiply_block(
        int n_in, const T* w, std::ptrdiff_t rs, std::ptrdiff_t cs, const T* b, const T* x,
        std::ptrdiff_t x_stride, T* y, std::ptrdiff_t y_stride
    ) {
        V sum[R][N];
        for (int o = 0; o < R; ++o)
            for (int v = 0; v < N; ++v) sum[o][v] = V{} + (b ? b[o] : T(0));
        for (int i = 0; i < n_in; ++i) {
            V xi[N];
            for (int v = 0; v < N; ++v) xi[v] = load(x + i * x_stride + v * W);
#pragma GCC unroll 8
            for (int o = 0; o < R; ++o) {
                const V wi = V{} + w[o * rs + i * cs];
#pragma GCC unroll 4
                for (int v = 0; v < N; ++v) sum[o][v] += wi * xi[v];
            }
        }
        for (int o = 0; o < R; ++o)
            for (int v = 0; v < N; ++v) store(y + o * y_stride + v * W, sum[o][v]);
    }
    template <int N>
    static void multiply_rows(
        int n_out, int n_in, const T* w, std::ptrdiff_t rs, std::ptrdiff_t cs, const T* b, const T* x,
        std::ptrdiff_t xs, T* y, std::ptrdiff_t ys
    ) {
        int o = 0;
        for (; o + MADNIS_ROWS <= n_out; o += MADNIS_ROWS)
            multiply_block<MADNIS_ROWS, N>(n_in, w + o * rs, rs, cs, b ? b + o : b, x, xs, y + o * ys, ys);
        for (; o + 4 <= n_out; o += 4)
            multiply_block<4, N>(n_in, w + o * rs, rs, cs, b ? b + o : b, x, xs, y + o * ys, ys);
        for (; o < n_out; ++o)
            multiply_block<1, N>(n_in, w + o * rs, rs, cs, b ? b + o : b, x, xs, y + o * ys, ys);
    }
    static void multiply(
        int n_out, int n_in, int vectors, const T* w, std::ptrdiff_t rs, std::ptrdiff_t cs, const T* b,
        const T* x, std::ptrdiff_t xs, T* y, std::ptrdiff_t ys
    ) {
        int v = 0;
        for (; v + 3 <= vectors; v += 3)
            multiply_rows<3>(n_out, n_in, w, rs, cs, b, x + v * W, xs, y + v * W, ys);
        if (vectors - v == 2) multiply_rows<2>(n_out, n_in, w, rs, cs, b, x + v * W, xs, y + v * W, ys);
        if (vectors - v == 1) multiply_rows<1>(n_out, n_in, w, rs, cs, b, x + v * W, xs, y + v * W, ys);
    }

    // the same for a few samples m, vectorized over the input features
    static void multiply_few(
        int n_out, int n_in, int m, const T* w, const T* b, const T* x, std::ptrdiff_t xs, T* y, std::ptrdiff_t ys
    ) {
        constexpr int MAX = 128;
        const int full = n_in / W * W;
        for (int s = 0; s < m; ++s) {
            for (int o = 0; o < n_out; ++o) y[o * ys + s] = b[o];
            // all features fit into the array for the usual subnets
            for (int i0 = 0; i0 < n_in; i0 += MAX) {
                const int i1 = std::min(i0 + MAX, n_in), end = std::min(i1, full);
                alignas(MADNIS_BYTES) T xi[MAX];
                for (int i = i0; i < i1; ++i) xi[i - i0] = x[i * xs + s];
                int o = 0;
                for (; o + 4 <= n_out; o += 4) multiply_row<4>(w + std::ptrdiff_t(o) * n_in, n_in, i0, i1, end, xi, y + o * ys + s, ys);
                for (; o < n_out; ++o) multiply_row<1>(w + std::ptrdiff_t(o) * n_in, n_in, i0, i1, end, xi, y + o * ys + s, ys);
            }
        }
    }
    template <int R>
    static INLINE void multiply_row(const T* w, int n_in, int i0, int i1, int end, const T* x, T* y, std::ptrdiff_t ys) {
        V sums[R] = {};
        for (int i = i0; i < end; i += W) {
            const V xi = load(x + i - i0);
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r) sums[r] += load(w + std::ptrdiff_t(r) * n_in + i) * xi;
        }
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r) {
            T total = sum(sums[r]);
            for (int i = std::max(end, i0); i < i1; ++i) total += w[std::ptrdiff_t(r) * n_in + i] * x[i - i0];
            y[r * ys] += total;
        }
    }

    static INLINE T sum(V v) { return vsum<T>(v); }
    // g(o, i) += sum_s y(o, s) x(i, s). With the transposed x, this is the same as multiply, and
    // vectorized over i instead of s, so that the elements of a vector do not have to be added
    static void outer(int n_out, int n_in, int m, const T* y, const T* x, T* g, T* buffer) {
        const int columns = (n_in + W - 1) / W;
        const std::ptrdiff_t stride = columns * W;
        T *xt = buffer, *sum = buffer + m * stride;
        for (int i0 = 0; i0 < n_in; i0 += W) {
            const int i1 = std::min(i0 + W, n_in);
            for (int s = 0; s < m; ++s) {
                for (int i = i0; i < i1; ++i) xt[s * stride + i] = x[std::ptrdiff_t(i) * STRIDE + s];
                for (int i = i1; i < i0 + W; ++i) xt[s * stride + i] = 0;
            }
        }
        for (int o = 0; o < n_out; o += MADNIS_ROWS) {
            const int rows = std::min(MADNIS_ROWS, n_out - o);
            multiply(rows, m, columns, y + std::ptrdiff_t(o) * STRIDE, STRIDE, 1, nullptr, xt, stride, sum, stride);
            for (int r = 0; r < rows; ++r) {
                T* row = g + std::ptrdiff_t(o + r) * n_in;
                for (int i = 0; i < n_in; ++i) row[i] += sum[r * stride + i];
            }
        }
    }
};

} // namespace

// Description of the flow, see native/cpu.py
struct MadnisFlow {
    int32_t spline, bins, inverse, activation, dims, dims_c, blocks, layers, threads, unused;
    int64_t channels;
    double low, high, min_width, min_height, min_derivative, slope;
    const int64_t* indices;    // (blocks, dims), indices of the transformed and condition components
    const int32_t* trafo_dims; // (blocks, )
    const int32_t* units;      // (blocks, layers + 1), subnet input, hidden and output features
    const void* const* weights; // (blocks, layers), pointers to arrays (channels, n_out, n_in)
    const void* const* biases;
    void* const* grad_weights;
    void* const* grad_biases;
    GompParallel gomp;
    void* gemm;       // BLAS function sgemm_ or dgemm_, or null
    int64_t gemm_min; // minimal number of multiplications in a matrix product to use it
};

namespace {

// Operations of one layer of a fully connected network for the samples of a chunk
template <class T> struct Layers {
    using V = typename Simd<T>::V;
    using M = Matrix<T>;
    static constexpr int W = M::W, STRIDE = M::STRIDE;

    void* gemm;       // BLAS function or null, and the minimal number of multiplications to use it
    int64_t gemm_min;
    T slope_;         // of the activation function for negative numbers

    // Large matrix products are left to BLAS. For BLAS, the work arrays are matrices (sample, feature)
    bool use_gemm(int n_out, int n_in, int m) const {
        return gemm && std::min(n_out, n_in) >= 8 && int64_t(n_out) * n_in * m >= gemm_min;
    }
    // y = w x + b for the weights w(n_out, n_in) and m samples, or y = w^T x for w(n_in, n_out) and
    // transposed = true. Also writes to the elements of y that fill up the last vector
    void multiply(int n_out, int n_in, int m, const T* w, bool transposed, const T* b, const T* x, T* y) const {
        const int stride = STRIDE;
        if (m <= W / 4) {
            M::multiply_few(n_out, n_in, m, w, b, x, stride, y, stride);
            return;
        }
        if (!use_gemm(n_out, n_in, m)) {
            M::multiply(
                n_out, n_in, (m + W - 1) / W, w, transposed ? 1 : n_in, transposed ? n_out : 1, b, x, stride, y, stride
            );
            return;
        }
        if (b)
            for (int o = 0; o < n_out; ++o) std::fill_n(y + std::ptrdiff_t(o) * stride, m, b[o]);
        const T one = 1, beta = b ? 1 : 0;
        const int* ldw = transposed ? &n_out : &n_in;
        reinterpret_cast<Gemm<T>>(gemm)(
            "N", transposed ? "T" : "N", &m, &n_out, &n_in, &one, x, &stride, w, ldw, &beta, y, &stride
        );
    }
    // g += y x^T
    void outer(int n_out, int n_in, int m, const T* y, const T* x, T* g, T* buffer) const {
        const int stride = STRIDE;
        const T one = 1;
        if (use_gemm(n_out, n_in, m))
            reinterpret_cast<Gemm<T>>(gemm)(
                "T", "N", &n_in, &n_out, &m, &one, x, &stride, y, &stride, &one, g, &n_in
            );
        else
            M::outer(n_out, n_in, m, y, x, g, buffer);
    }

    INLINE void activate(int n, int vectors, T* h) const {
        const T slope = slope_; // otherwise, it is loaded again after every write to memory
        for (int i = 0; i < n; ++i)
            for (int v = 0; v < vectors; ++v) {
                T* p = h + std::ptrdiff_t(i) * STRIDE + v * W;
                const V x = M::load(p);
                M::store(p, select(x > 0, x, V(x * slope)));
            }
    }

    // adds to the gradients gw, gb of a layer with the input x, for the gradient g of its output
    void backward_parameters(
        int n_out, int n_in, int m, int vectors, const T* g, const T* x, T* gw, T* gb, T* buffer
    ) const {
        for (int o = 0; o < n_out; ++o) {
            V sum = {};
            for (int v = 0; v < vectors; ++v) sum += M::load(g + std::ptrdiff_t(o) * STRIDE + v * W);
            gb[o] += M::sum(sum);
        }
        outer(n_out, n_in, m, g, x, gw, buffer);
    }
    // gradient of the input x of a layer. If x is the output of another layer, also goes through its
    // activation function
    void backward_input(
        int n_out, int n_in, int vectors, const T* w, const T* g, const T* x, bool activated, T* gx
    ) const {
        multiply(n_in, n_out, vectors * W, w, true, nullptr, g, gx);
        if (!activated) return;
        const T slope = slope_;
        for (int i = 0; i < n_in; ++i)
            for (int v = 0; v < vectors; ++v) {
                T* p = gx + std::ptrdiff_t(i) * STRIDE + v * W;
                const V value = M::load(x + std::ptrdiff_t(i) * STRIDE + v * W), y = M::load(p);
                M::store(p, select(value > 0, y, V(y * slope)));
            }
    }
};

template <class T, class Spline> struct Evaluation : Layers<T> {
    using typename Layers<T>::V;
    using typename Layers<T>::M;
    using Layers<T>::W;
    using Layers<T>::STRIDE;

    const MadnisFlow& flow;
    const int n_params;
    const madnis::Bounds<T> bounds;

    explicit Evaluation(const MadnisFlow& f)
        : Layers<T>{f.gemm, f.gemm_min, T(f.slope)}, flow(f), n_params(Spline::params(f.bins)),
          bounds{T(f.low), T(f.high), T(f.min_width), T(f.min_height), T(f.min_derivative)} {}

    struct Rows {
        T* data;
        INLINE V& operator()(int k) const { return *reinterpret_cast<V*>(data + std::ptrdiff_t(k) * STRIDE); }
    };
    struct Tape {
        Rows prob, sel;
    };
    struct Block {
        std::vector<T*> h; // input of every layer and output of the subnet
        T *tape, *inside;
    };
    // samples begin <= s < end of a chunk that belong to one channel
    struct Segment {
        int64_t channel;
        int begin, end;
    };
    struct Buffers {
        std::vector<Block> blocks;
        std::vector<Segment> segments;
        T *x, *c, *logdet, *y, *few, *gx, *gc, *gl, *g0, *g1, *outer;
    };

    const int32_t* units(int k) const { return flow.units + k * (flow.layers + 1); }
    const int64_t* indices(int k) const { return flow.indices + k * flow.dims; }
    int step(int i) const { return flow.inverse ? flow.blocks - 1 - i : i; }

    // the memory of the blocks is shared if there is no backward pass
    Buffers buffers(bool backward) const {
        int max_units = 0;
        for (int i = 0; i < flow.blocks * (flow.layers + 1); ++i) max_units = std::max(max_units, flow.units[i]);
        const std::size_t block_rows = std::size_t(max_units) * (flow.layers + 1) + std::size_t(Spline::TAPE) * flow.dims + 1;
        const std::size_t rows = block_rows * (backward ? flow.blocks : 1) + 3 * flow.dims + 2 * flow.dims_c + 2 + 2 * max_units + n_params;
        // transposed input and result of Matrix::outer
        const std::size_t outer_size = backward ? std::size_t(max_units + W) * (CHUNK + MADNIS_ROWS) : 0;
        const std::size_t arrays = std::size_t(flow.layers + 3) * flow.blocks + 11;
        arena.reset((rows * STRIDE + outer_size) * sizeof(T) + arrays * 128);
        Buffers b;
        b.blocks.resize(flow.blocks);
        for (int k = 0; k < flow.blocks; ++k) {
            if (!backward && k > 0) {
                b.blocks[k] = b.blocks[0];
                continue;
            }
            for (int l = 0; l <= flow.layers; ++l)
                b.blocks[k].h.push_back(arena.get<T>(std::size_t(STRIDE) * (backward ? units(k)[l] : max_units)));
            b.blocks[k].tape = arena.get<T>(std::size_t(STRIDE) * Spline::TAPE * flow.dims);
            b.blocks[k].inside = arena.get<T>(STRIDE);
        }
        b.x = arena.get<T>(std::size_t(STRIDE) * flow.dims);
        b.c = arena.get<T>(std::size_t(STRIDE) * flow.dims_c);
        b.logdet = arena.get<T>(STRIDE);
        b.y = arena.get<T>(std::size_t(STRIDE) * flow.dims);
        b.few = arena.get<T>(std::size_t(STRIDE) * n_params);
        if (backward) {
            b.gx = arena.get<T>(std::size_t(STRIDE) * flow.dims);
            b.gc = arena.get<T>(std::size_t(STRIDE) * flow.dims_c);
            b.gl = arena.get<T>(STRIDE);
            b.g0 = arena.get<T>(std::size_t(STRIDE) * max_units);
            b.g1 = arena.get<T>(std::size_t(STRIDE) * max_units);
            b.outer = arena.get<T>(outer_size);
        }
        return b;
    }

    // copy samples to the layout (feature, sample) and back. The last sample is used as padding
    static void load(int n_features, int m, int vectors, const int64_t* order, const T* in, T* out) {
        for (int s = 0; s < vectors * W; ++s) {
            const T* row = in + order[std::min(s, m - 1)] * n_features;
            for (int i = 0; i < n_features; ++i) out[std::ptrdiff_t(i) * STRIDE + s] = row[i];
        }
    }
    static void save(int n_features, int m, const int64_t* order, const T* in, T* out) {
        for (int s = 0; s < m; ++s) {
            T* row = out + order[s] * n_features;
            for (int i = 0; i < n_features; ++i) row[i] = in[std::ptrdiff_t(i) * STRIDE + s];
        }
    }

    // the spline for all transformed components of a block. Samples with a component outside of the
    // spline boundaries are not changed
    void spline_forward(int n_trafo, const int64_t* trafo, int vectors, T* params, Block& block, Buffers& b) const {
        for (int v = 0; v < vectors; ++v) {
            V inside = V{} + T(1), sum = {};
            for (int j = 0; j < n_trafo; ++j) {
                const V x = M::load(b.x + trafo[j] * STRIDE + v * W);
                inside = select((x >= bounds.low) & (x <= bounds.high), inside, V{});
                const Rows prob{params + std::ptrdiff_t(j) * n_params * STRIDE + v * W};
                const Tape tape{prob, {block.tape + std::ptrdiff_t(j) * Spline::TAPE * STRIDE + v * W}};
                V y, logdet;
                Spline::forward(bounds, flow.bins, flow.inverse, x, prob, tape, y, logdet);
                M::store(b.y + std::ptrdiff_t(j) * STRIDE + v * W, y);
                sum += logdet;
            }
            for (int j = 0; j < n_trafo; ++j) {
                T* x = b.x + trafo[j] * STRIDE + v * W;
                M::store(x, select(inside > 0, M::load(b.y + std::ptrdiff_t(j) * STRIDE + v * W), M::load(x)));
            }
            T* logdet = b.logdet + v * W;
            M::store(logdet, M::load(logdet) + select(inside > 0, sum, V{}));
            M::store(block.inside + v * W, inside);
        }
    }
    // the same for less than W samples. All components are evaluated together, and nothing is stored for
    // the backward pass
    void spline_few(int n_trafo, const int64_t* trafo, int m, const T* params, Block& block, Buffers& b) const {
        const int n = n_trafo * m;
        T sum[W] = {};
        bool inside[W];
        std::fill(inside, inside + W, true);
        for (int first = 0; first < n; first += W) {
            const int lanes = std::min(W, n - first);
            alignas(MADNIS_BYTES) T x[W] = {}, logdet[W];
            for (int i = 0; i < lanes; ++i) {
                const int j = (first + i) / m, s = (first + i) % m;
                x[i] = b.x[trafo[j] * STRIDE + s];
                inside[s] = inside[s] && x[i] >= bounds.low && x[i] <= bounds.high;
                const T* p = params + std::ptrdiff_t(j) * n_params * STRIDE + s;
                for (int k = 0; k < n_params; ++k) b.few[std::ptrdiff_t(k) * STRIDE + i] = p[std::ptrdiff_t(k) * STRIDE];
            }
            const Rows prob{b.few};
            V y, l;
            Spline::forward(bounds, flow.bins, flow.inverse, M::load(x), prob, Tape{prob, {block.tape}}, y, l);
            M::store(x, y);
            M::store(logdet, l);
            for (int i = 0; i < lanes; ++i) {
                b.y[first + i] = x[i];
                sum[(first + i) % m] += logdet[i];
            }
        }
        for (int s = 0; s < m; ++s) {
            if (!inside[s]) continue;
            for (int j = 0; j < n_trafo; ++j) b.x[trafo[j] * STRIDE + s] = b.y[j * m + s];
            b.logdet[s] += sum[s];
        }
    }
    void spline_backward(int n_trafo, const int64_t* trafo, int vectors, T* params, T* grad, Block& block, Buffers& b) const {
        for (int v = 0; v < vectors; ++v) {
            const auto inside = M::load(block.inside + v * W) > 0;
            const V gl = select(inside, M::load(b.gl + v * W), V{});
            for (int j = 0; j < n_trafo; ++j) {
                T* gx = b.gx + trafo[j] * STRIDE + v * W;
                const V gy = M::load(gx);
                const std::ptrdiff_t offset = std::ptrdiff_t(j) * n_params * STRIDE + v * W;
                const Tape tape{{params + offset}, {block.tape + std::ptrdiff_t(j) * Spline::TAPE * STRIDE + v * W}};
                V g;
                Spline::backward(bounds, flow.bins, flow.inverse, select(inside, gy, V{}), gl, tape, Rows{grad + offset}, g);
                M::store(gx, select(inside, g, gy));
            }
        }
    }

    // evaluates m samples with the channels in b.segments. They are less than a full vector only if there
    // is no backward pass afterwards
    void forward(int m, Buffers& b) const {
        const int vectors = (m + W - 1) / W;
        for (int v = 0; v < vectors; ++v) M::store(b.logdet + v * W, V{});
        for (int i = 0; i < flow.blocks; ++i) {
            const int k = step(i), n_trafo = flow.trafo_dims[k], n_cond = flow.dims - n_trafo;
            Block& block = b.blocks[k];
            const int32_t* n = units(k);
            const std::size_t bytes = vectors * MADNIS_BYTES;
            T* in = block.h[0];
            for (int j = 0; j < n_cond; ++j) std::memcpy(in + std::ptrdiff_t(j) * STRIDE, b.x + indices(k)[n_trafo + j] * STRIDE, bytes);
            in += std::ptrdiff_t(n_cond) * STRIDE;
            if (flow.dims == 1) { // no condition, the input of the subnet is one
                std::fill(in, in + vectors * W, T(1));
                in += STRIDE;
            }
            for (int j = 0; j < flow.dims_c; ++j) std::memcpy(in + std::ptrdiff_t(j) * STRIDE, b.c + std::ptrdiff_t(j) * STRIDE, bytes);
            for (int l = 0; l < flow.layers; ++l) {
                // in this order, because the last vector of a segment overlaps with the next one
                for (const Segment& s : b.segments) {
                    const T* w = static_cast<const T*>(flow.weights[k * flow.layers + l]) + s.channel * n[l + 1] * n[l];
                    const T* bias = static_cast<const T*>(flow.biases[k * flow.layers + l]) + s.channel * n[l + 1];
                    this->multiply(n[l + 1], n[l], s.end - s.begin, w, false, bias, block.h[l] + s.begin, block.h[l + 1] + s.begin);
                }
                if (l < flow.layers - 1) this->activate(n[l + 1], vectors, block.h[l + 1]);
            }
            if (m < W) spline_few(n_trafo, indices(k), m, block.h[flow.layers], block, b);
            else spline_forward(n_trafo, indices(k), vectors, block.h[flow.layers], block, b);
        }
    }

    // adds to the gradients of the weights, gw and gb contain pointers for the current channel
    void backward(int64_t channel, int m, int vectors, T* const* gw, T* const* gb, bool need_input, Buffers& b) const {
        for (int i = flow.blocks - 1; i >= 0; --i) {
            const int k = step(i), n_trafo = flow.trafo_dims[k], n_cond = flow.dims - n_trafo;
            Block& block = b.blocks[k];
            const int32_t* n = units(k);
            T *g = b.g0, *next = b.g1;
            spline_backward(n_trafo, indices(k), vectors, block.h[flow.layers], g, block, b);
            for (int l = flow.layers - 1; l >= 0; --l) {
                const int i_layer = k * flow.layers + l;
                this->backward_parameters(n[l + 1], n[l], m, vectors, g, block.h[l], gw[i_layer], gb[i_layer], b.outer);
                if (l == 0 && i == 0 && !need_input) return;
                const T* w = static_cast<const T*>(flow.weights[i_layer]) + channel * n[l + 1] * n[l];
                this->backward_input(n[l + 1], n[l], vectors, w, g, block.h[l], l > 0, next);
                std::swap(g, next);
            }
            for (int j = 0; j < n_cond; ++j) add(vectors, g + std::ptrdiff_t(j) * STRIDE, b.gx + indices(k)[n_trafo + j] * STRIDE);
            const int first = std::max(n_cond, flow.dims == 1 ? 1 : 0);
            for (int j = 0; j < flow.dims_c; ++j) add(vectors, g + std::ptrdiff_t(first + j) * STRIDE, b.gc + std::ptrdiff_t(j) * STRIDE);
        }
    }
    static INLINE void add(int vectors, const T* in, T* out) {
        for (int v = 0; v < vectors; ++v) M::store(out + v * W, M::load(out + v * W) + M::load(in + v * W));
    }
};

// sorts the samples by their channel. Returns false if a channel index is not valid
bool sort_channels(int64_t n, int64_t channels, const int64_t* channel, int64_t* order, int64_t* offsets) {
    std::fill(offsets, offsets + channels + 1, 0);
    for (int64_t i = 0; i < n; ++i) {
        if (channel[i] < 0 || channel[i] >= channels) return false;
        ++offsets[channel[i] + 1];
    }
    std::partial_sum(offsets, offsets + channels + 1, offsets);
    std::vector<int64_t> next(offsets, offsets + channels);
    for (int64_t i = 0; i < n; ++i) order[next[channel[i]]++] = i;
    return true;
}

struct Task {
    int64_t channel, begin, end;
    int part;
};

template <class T, class Spline>
void run_forward(const MadnisFlow& flow, const int64_t* order, const int64_t* offsets, const T* x, const T* c, T* out, T* logdet) {
    const int64_t n = offsets[flow.channels];
    const Evaluation<T, Spline> eval(flow);
    parallel(flow.threads, (n + CHUNK - 1) / CHUNK, flow.gomp, [&](int64_t i) {
        auto b = eval.buffers(false);
        const int64_t begin = i * CHUNK, end = std::min(begin + CHUNK, n);
        const int m = int(end - begin), vectors = (m + eval.W - 1) / eval.W;
        int64_t channel = std::upper_bound(offsets, offsets + flow.channels + 1, begin) - offsets - 1;
        for (int64_t s = begin; s < end; ++channel) {
            const int64_t next = std::min(offsets[channel + 1], end);
            if (next > s) b.segments.push_back({channel, int(s - begin), int(next - begin)});
            s = next;
        }
        eval.load(flow.dims, m, vectors, order + begin, x, b.x);
        if (c) eval.load(flow.dims_c, m, vectors, order + begin, c, b.c);
        eval.forward(m, b);
        eval.save(flow.dims, m, order + begin, b.x, out);
        eval.save(1, m, order + begin, b.logdet, logdet);
    });
}

template <class T, class Spline>
void run_backward(
    const MadnisFlow& flow, const int64_t* order, const int64_t* offsets, const T* x, const T* c,
    const T* grad_out, const T* grad_logdet, T* grad_x, T* grad_c
) {
    // Large channels are split up into one part per thread. The first part writes to the gradients,
    // and the others to separate arrays that are added in a fixed order, so that the result does
    // not depend on the timing of the threads.
    std::vector<Task> tasks;
    int max_parts = 1;
    for (int64_t ch = 0; ch < flow.channels; ++ch) {
        const int64_t n = offsets[ch + 1] - offsets[ch];
        const int64_t parts = std::max<int64_t>(1, std::min<int64_t>(flow.threads, n / MIN_PART));
        const int64_t size = ((n + parts - 1) / parts + CHUNK - 1) / CHUNK * CHUNK;
        for (int part = 0; part < parts; ++part) {
            const int64_t begin = std::min(offsets[ch] + part * size, offsets[ch + 1]);
            tasks.push_back({ch, begin, std::min(begin + size, offsets[ch + 1]), part});
        }
        max_parts = std::max(max_parts, int(parts));
    }
    const int n_layers = flow.blocks * flow.layers;
    std::vector<int64_t> sizes(n_layers), starts(n_layers + 1, 0);
    for (int l = 0; l < n_layers; ++l) {
        const int32_t* n = flow.units + (l / flow.layers) * (flow.layers + 1) + l % flow.layers;
        sizes[l] = int64_t(n[0]) * n[1];
        starts[l + 1] = starts[l] + sizes[l] + n[1];
    }
    std::vector<std::vector<T>> extra(tasks.size());
    const Evaluation<T, Spline> eval(flow);
    auto pointers = [&](const Task& t, T* data, std::vector<T*>& gw, std::vector<T*>& gb) {
        for (int l = 0; l < n_layers; ++l) {
            const int64_t n_out = starts[l + 1] - starts[l] - sizes[l];
            gw.push_back(data ? data + starts[l] : static_cast<T*>(flow.grad_weights[l]) + t.channel * sizes[l]);
            gb.push_back(data ? data + starts[l] + sizes[l] : static_cast<T*>(flow.grad_biases[l]) + t.channel * n_out);
        }
    };
    parallel(flow.threads, int64_t(tasks.size()), flow.gomp, [&](int64_t i) {
        const Task& t = tasks[i];
        std::vector<T*> gw, gb;
        if (t.part > 0) extra[i].assign(starts.back(), T(0));
        pointers(t, t.part > 0 ? extra[i].data() : nullptr, gw, gb);
        if (t.part == 0)
            for (int l = 0; l < n_layers; ++l) {
                std::fill(gw[l], gw[l] + sizes[l], T(0));
                std::fill(gb[l], gb[l] + starts[l + 1] - starts[l] - sizes[l], T(0));
            }
        auto b = eval.buffers(true);
        for (int64_t s = t.begin; s < t.end; s += CHUNK) {
            const int m = int(std::min<int64_t>(CHUNK, t.end - s)), vectors = (m + eval.W - 1) / eval.W;
            eval.load(flow.dims, m, vectors, order + s, x, b.x);
            if (c) eval.load(flow.dims_c, m, vectors, order + s, c, b.c);
            b.segments = {{t.channel, 0, vectors * eval.W}};
            eval.forward(vectors * eval.W, b);
            eval.load(flow.dims, m, vectors, order + s, grad_out, b.gx);
            eval.load(1, m, vectors, order + s, grad_logdet, b.gl);
            std::fill(b.gc, b.gc + std::ptrdiff_t(flow.dims_c) * eval.STRIDE, T(0));
            for (int p = m; p < vectors * eval.W; ++p) { // no gradients for the padding
                b.gl[p] = 0;
                for (int d = 0; d < flow.dims; ++d) b.gx[std::ptrdiff_t(d) * eval.STRIDE + p] = 0;
            }
            eval.backward(t.channel, m, vectors, gw.data(), gb.data(), grad_x || grad_c, b);
            if (grad_x) eval.save(flow.dims, m, order + s, b.gx, grad_x);
            if (grad_c) eval.save(flow.dims_c, m, order + s, b.gc, grad_c);
        }
    });
    if (max_parts == 1) return;
    std::vector<std::size_t> split;
    for (std::size_t i = 0; i < tasks.size(); ++i)
        if (tasks[i].part == 1) split.push_back(i);
    parallel(flow.threads, int64_t(split.size()) * n_layers, flow.gomp, [&](int64_t i) {
        const std::size_t first = split[i / n_layers];
        const int l = int(i % n_layers);
        std::vector<T*> gw, gb;
        pointers(tasks[first], nullptr, gw, gb);
        const int64_t n_out = starts[l + 1] - starts[l] - sizes[l];
        for (std::size_t j = first; j < tasks.size() && tasks[j].part > 0; ++j) {
            const T* data = extra[j].data() + starts[l];
            for (int64_t e = 0; e < sizes[l]; ++e) gw[l][e] += data[e];
            for (int64_t e = 0; e < n_out; ++e) gb[l][e] += data[sizes[l] + e];
        }
    });
}

// one component block without subnet, where the parameters of the spline are given
template <class T, class Spline>
void run_spline(
    const MadnisFlow& flow, int64_t n, const T* x, const T* params, T* out, T* logdet, const T* grad_out,
    const T* grad_logdet, T* grad_x, T* grad_params
) {
    const Evaluation<T, Spline> eval(flow);
    const int n_params = eval.n_params * flow.dims;
    parallel(flow.threads, (n + CHUNK - 1) / CHUNK, flow.gomp, [&](int64_t i) {
        const int64_t begin = i * CHUNK;
        const int m = int(std::min<int64_t>(CHUNK, n - begin)), vectors = (m + eval.W - 1) / eval.W;
        int64_t order[CHUNK];
        std::iota(order, order + CHUNK, begin);
        auto b = eval.buffers(true);
        T* p = b.blocks[0].h[0];
        eval.load(flow.dims, m, vectors, order, x, b.x);
        eval.load(n_params, m, vectors, order, params, p);
        std::fill(b.logdet, b.logdet + CHUNK, T(0));
        eval.spline_forward(flow.dims, flow.indices, vectors, p, b.blocks[0], b);
        if (!grad_out) {
            eval.save(flow.dims, m, order, b.x, out);
            eval.save(1, m, order, b.logdet, logdet);
            return;
        }
        eval.load(flow.dims, m, vectors, order, grad_out, b.gx);
        eval.load(1, m, vectors, order, grad_logdet, b.gl);
        eval.spline_backward(flow.dims, flow.indices, vectors, p, b.g0, b.blocks[0], b);
        eval.save(flow.dims, m, order, b.gx, grad_x);
        eval.save(n_params, m, order, b.g0, grad_params);
    });
}

template <class T, class Func> void dispatch(int spline, const Func& func) {
    using V = typename Simd<T>::V;
    if (spline == 0) func(static_cast<madnis::RationalQuadratic<V, T>*>(nullptr));
    if (spline == 1) func(static_cast<madnis::Quadratic<V, T>*>(nullptr));
    if (spline == 2) func(static_cast<madnis::Affine<V, T>*>(nullptr));
}

template <class T>
int run_flow(
    const MadnisFlow& flow, int64_t n, const T* x, const T* c, const int64_t* channel, const int64_t* channel_offsets,
    T* out, T* logdet, const T* grad_out, const T* grad_logdet, T* grad_x, T* grad_c
) {
    std::vector<int64_t> order(n), offsets(flow.channels + 1);
    if (channel) {
        if (!sort_channels(n, flow.channels, channel, order.data(), offsets.data())) return 1;
    } else {
        std::iota(order.begin(), order.end(), 0);
        std::copy(channel_offsets, channel_offsets + flow.channels + 1, offsets.begin());
    }
    dispatch<T>(flow.spline, [&](auto* spline) {
        using Spline = std::remove_pointer_t<decltype(spline)>;
        if (grad_out)
            run_backward<T, Spline>(flow, order.data(), offsets.data(), x, c, grad_out, grad_logdet, grad_x, grad_c);
        else
            run_forward<T, Spline>(flow, order.data(), offsets.data(), x, c, out, logdet);
    });
    return 0;
}

} // namespace

#define MADNIS_EXPORT extern "C" __attribute__((visibility("default")))
#define MADNIS_FUNCTIONS(T, NAME)                                                                                      \
    MADNIS_EXPORT int madnis_flow_##NAME(                                                                              \
        const MadnisFlow* flow, int64_t n, const T* x, const T* c, const int64_t* channel, const int64_t* offsets,     \
        T* out, T* logdet, const T* grad_out, const T* grad_logdet, T* grad_x, T* grad_c                               \
    ) {                                                                                                                \
        return run_flow<T>(*flow, n, x, c, channel, offsets, out, logdet, grad_out, grad_logdet, grad_x, grad_c);      \
    }                                                                                                                  \
    MADNIS_EXPORT void madnis_spline_##NAME(                                                                           \
        const MadnisFlow* flow, int64_t n, const T* x, const T* params, T* out, T* logdet, const T* grad_out,          \
        const T* grad_logdet, T* grad_x, T* grad_params                                                                \
    ) {                                                                                                                \
        dispatch<T>(flow->spline, [&](auto* spline) {                                                                  \
            run_spline<T, std::remove_pointer_t<decltype(spline)>>(                                                    \
                *flow, n, x, params, out, logdet, grad_out, grad_logdet, grad_x, grad_params                           \
            );                                                                                                         \
        });                                                                                                            \
    }
MADNIS_FUNCTIONS(float, float32)
MADNIS_FUNCTIONS(double, float64)

// whether this version of the library can be used on this CPU
MADNIS_EXPORT int madnis_supported() {
#if defined(__x86_64__)
    __builtin_cpu_init();
#if MADNIS_BYTES == 64
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
#elif MADNIS_BYTES == 32
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#endif
    return 1;
}

#include "sampler.h"
#include "vegas.h"
#include "trainer.h"
