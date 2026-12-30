// CUDA kernels for all coupling blocks of a flow, i.e. for the subnets and the splines, compiled at
// runtime by native/cuda.py. The code is specialized for the shape of the flow, which is given by the
// constants in the namespace config that python inserts in front of it:
//   DIMS, DIMS_C, BLOCKS, LAYERS  dimensions of the input and the condition, blocks, layers per subnet
//   SLOPE                         slope of the activation function for negative inputs
//   TRAFO[b], INDICES[b][i]       number of transformed components, and order of the components
//   UNITS[b][l]                   number of inputs of layer l, or of outputs of layer l - 1
//   WEIGHTS[b][l], BIASES[b][l]   position of the parameters in units of the number of channels
//   ALIGNED[b][l]                 whether four weights can be loaded at once
//   HIDDEN[b][l]                  position of the inputs of layer l in the shared memory
//   SAMPLES, FEATURES, BUFFER     samples per thread block, and layout of the shared memory
//   TILE, TILE_BACKWARD, PART     see dense_tile, dense_backward_tile and weight_gradients
//
// A thread block evaluates a chunk of samples from the same channel, with one thread per sample. The
// arrays in the shared memory have the shape (feature, SAMPLES). There, "hidden" contains the inputs
// of all layers, followed by two buffers. The first one contains the output of the subnet. In the
// backward pass, the buffers contain the gradients of the outputs and inputs of a layer in turns.

// Adds the contribution of the inputs start, ..., start + WIDTH - 1 to the outputs of a layer, see dense.
// The inputs are kept in registers
template <class T, int WIDTH, int N_IN, bool ALIGNED>
MADNIS_NOINLINE void dense_tile(int n_out, int start, bool activation, const T* w, const T* b, const T* x, T* y) {
    w += start; // a multiple of TILE
    activation = activation && start + WIDTH == N_IN;
    T h[WIDTH];
    MADNIS_UNROLL for (int i = 0; i < WIDTH; ++i) h[i] = x[(start + i) * config::SAMPLES];
    int row = 0;
    for (; row + 4 <= n_out; row += 4, w += 4 * N_IN) {
        if (ALIGNED) w = (const T*)__builtin_assume_aligned(w, 4 * sizeof(T));
        T v[4];
        MADNIS_UNROLL for (int r = 0; r < 4; ++r) v[r] = start == 0 ? b[row + r] : y[(row + r) * config::SAMPLES];
        MADNIS_UNROLL for (int r = 0; r < 4; ++r) {
            MADNIS_UNROLL for (int i = 0; i < WIDTH; ++i) v[r] += w[r * N_IN + i] * h[i];
        }
        MADNIS_UNROLL for (int r = 0; r < 4; ++r) {
            if (activation && !(v[r] > T(0))) v[r] *= T(config::SLOPE);
            y[(row + r) * config::SAMPLES] = v[r];
        }
    }
    for (; row < n_out; ++row, w += N_IN) {
        T v = start == 0 ? b[row] : y[row * config::SAMPLES];
        MADNIS_UNROLL for (int i = 0; i < WIDTH; ++i) v += w[i] * h[i];
        if (activation && !(v > T(0))) v *= T(config::SLOPE);
        y[row * config::SAMPLES] = v;
    }
}

// y = w x + b, optionally followed by the activation function, for one sample
template <class T, int N_IN, bool ALIGNED>
MADNIS_FUNC void dense(int n_out, bool activation, const T* w, const T* b, const T* x, T* y) {
    constexpr int REST = N_IN % config::TILE;
    for (int start = 0; start + config::TILE <= N_IN; start += config::TILE)
        dense_tile<T, config::TILE, N_IN, ALIGNED>(n_out, start, activation, w, b, x, y);
    if constexpr (REST > 0) dense_tile<T, REST, N_IN, ALIGNED>(n_out, N_IN - REST, activation, w, b, x, y);
}

// Contribution of the outputs start, ..., start + WIDTH - 1 to the gradient of the inputs, see
// dense_backward
template <class T, int WIDTH, int N_IN, bool ALIGNED>
MADNIS_NOINLINE void dense_backward_tile(
    int n_out, int start, bool activation, const T* w, const T* gy, const T* x, T* gx
) {
    if (ALIGNED) w = (const T*)__builtin_assume_aligned(w, 4 * sizeof(T));
    activation = activation && start + WIDTH == n_out;
    w += start * N_IN;
    T g[WIDTH];
    MADNIS_UNROLL for (int o = 0; o < WIDTH; ++o) g[o] = gy[(start + o) * config::SAMPLES];
    int column = 0;
    for (; column + 4 <= N_IN; column += 4) {
        T v[4];
        MADNIS_UNROLL for (int r = 0; r < 4; ++r) v[r] = start == 0 ? T(0) : gx[(column + r) * config::SAMPLES];
        MADNIS_UNROLL for (int o = 0; o < WIDTH; ++o) {
            MADNIS_UNROLL for (int r = 0; r < 4; ++r) v[r] += w[o * N_IN + column + r] * g[o];
        }
        MADNIS_UNROLL for (int r = 0; r < 4; ++r) {
            const int i = (column + r) * config::SAMPLES;
            if (activation && !(x[i] > T(0))) v[r] *= T(config::SLOPE);
            gx[i] = v[r];
        }
    }
    for (; column < N_IN; ++column) {
        const int i = column * config::SAMPLES;
        T v = start == 0 ? T(0) : gx[i];
        MADNIS_UNROLL for (int o = 0; o < WIDTH; ++o) v += w[o * N_IN + column] * g[o];
        if (activation && !(x[i] > T(0))) v *= T(config::SLOPE);
        gx[i] = v;
    }
}

// Gradient of the input x of a layer from the gradient gy of its output before the activation function.
// If activation is true, x is the output of an activation function, and gx the gradient of its input
template <class T, int N_OUT, int N_IN, bool ALIGNED>
MADNIS_FUNC void dense_backward(bool activation, const T* w, const T* gy, const T* x, T* gx) {
    constexpr int REST = N_OUT % config::TILE_BACKWARD;
    for (int start = 0; start + config::TILE_BACKWARD <= N_OUT; start += config::TILE_BACKWARD)
        dense_backward_tile<T, config::TILE_BACKWARD, N_IN, ALIGNED>(N_OUT, start, activation, w, gy, x, gx);
    if constexpr (REST > 0)
        dense_backward_tile<T, REST, N_IN, ALIGNED>(N_OUT, N_OUT - REST, activation, w, gy, x, gx);
}

// Gradients of the weights and biases, summed over the samples of the chunk. Here, the threads share
// the work differently: each one computes 4 x 4 weights at a time for PART samples
template <class T>
MADNIS_NOINLINE void weight_gradients(
    int n_out, int n_in, int thread, int count, const T* gy, const T* x, T* grad_w, T* grad_b
) {
    constexpr int PARTS = (config::SAMPLES + config::PART - 1) / config::PART;
    const int tiles_in = (n_in + 3) / 4, tiles = (n_out + 3) / 4 * tiles_in;
    for (int unit = thread; unit < tiles * PARTS; unit += config::SAMPLES) {
        const int tile = unit / PARTS, first = unit % PARTS * config::PART;
        const int row = tile / tiles_in * 4, column = tile % tiles_in * 4;
        const int last = first + config::PART < count ? first + config::PART : count;
        if (first >= last) continue;
        T sum[4][4];
        MADNIS_UNROLL for (int k = 0; k < 16; ++k) sum[k / 4][k % 4] = T(0);
        for (int s = first; s < last; ++s) {
            T g[4], h[4];
            MADNIS_UNROLL for (int r = 0; r < 4; ++r) {
                g[r] = row + r < n_out ? gy[(row + r) * config::SAMPLES + s] : T(0);
                h[r] = column + r < n_in ? x[(column + r) * config::SAMPLES + s] : T(0);
            }
            MADNIS_UNROLL for (int k = 0; k < 16; ++k) sum[k / 4][k % 4] += g[k / 4] * h[k % 4];
        }
        for (int o = 0; o < 4 && row + o < n_out; ++o) {
            MADNIS_UNROLL for (int i = 0; i < 4; ++i)
                if (column + i < n_in) atomicAdd(grad_w + (row + o) * n_in + column + i, sum[o][i]);
        }
    }
    for (int o = thread; o < n_out; o += config::SAMPLES) {
        T sum = 0;
        for (int s = 0; s < count; ++s) sum += gy[o * config::SAMPLES + s];
        atomicAdd(grad_b + o, sum);
    }
}

template <class T> struct Column {
    T* data;
    MADNIS_FUNC T& operator()(int k) const { return data[k * config::SAMPLES]; }
};

// Replaces x by the output of the spline with the parameters p and returns the log derivative
template <class T, class Spline, int BINS, bool INVERSE>
MADNIS_NOINLINE T transform_component(T* x, T* p) {
    constexpr madnis::Bounds<T> bounds = MADNIS_BOUNDS;
    T prob[Spline::params(BINS)], sel[Spline::TAPE], y, logdet;
    const Tape<T> tape{{prob}, {sel}};
    Spline::forward(bounds, BINS, INVERSE, *x, Column<T>{p}, tape, y, logdet);
    *x = y;
    return logdet;
}

// Replaces the gradient g of the output of the spline by the one of its input x, and the parameters p by
// their gradients
template <class T, class Spline, int BINS, bool INVERSE>
MADNIS_NOINLINE void transform_component_backward(T x, T* g, T grad_logdet, T* p) {
    constexpr madnis::Bounds<T> bounds = MADNIS_BOUNDS;
    T prob[Spline::params(BINS)], sel[Spline::TAPE], grad[Spline::params(BINS)], y, logdet, gx;
    const Tape<T> tape{{prob}, {sel}};
    Spline::forward(bounds, BINS, INVERSE, x, Column<T>{p}, tape, y, logdet);
    Spline::backward(bounds, BINS, INVERSE, *g, grad_logdet, tape, Array<T>{grad}, gx);
    *g = gx;
    MADNIS_UNROLL for (int k = 0; k < Spline::params(BINS); ++k) p[k * config::SAMPLES] = grad[k];
}

// State of one thread
template <class T, class Spline, int BINS, bool INVERSE> struct Evaluation {
    static constexpr int N_PARAMS = Spline::params(BINS);

    int thread, count, channels, channel;
    const T *params, *c;
    T *grad_params, *hidden, *buffers[2];

    template <int B, int L> MADNIS_FUNC long long weight_index() const {
        constexpr int SIZE = config::UNITS[B][L + 1] * config::UNITS[B][L];
        return (long long)channels * config::WEIGHTS[B][L] + (long long)channel * SIZE;
    }
    template <int B, int L> MADNIS_FUNC long long bias_index() const {
        return (long long)channels * config::BIASES[B][L] + (long long)channel * config::UNITS[B][L + 1];
    }

    template <int B, int L = 0> MADNIS_FUNC void layers() {
        constexpr bool LAST = L == config::LAYERS - 1;
        T* out = LAST ? buffers[0] : hidden + config::HIDDEN[B][LAST ? 0 : L + 1] * config::SAMPLES;
        dense<T, config::UNITS[B][L], config::ALIGNED[B][L]>(
            config::UNITS[B][L + 1], !LAST, params + weight_index<B, L>(), params + bias_index<B, L>(),
            hidden + config::HIDDEN[B][L] * config::SAMPLES + thread, out + thread
        );
        if constexpr (!LAST) layers<B, L + 1>();
    }

    // subnet output for a transformed component
    MADNIS_FUNC T* spline_params(int j) const { return buffers[0] + j * N_PARAMS * config::SAMPLES + thread; }

    // evaluates the subnet of a block
    template <int B> MADNIS_FUNC void subnet(const T* x) {
        constexpr int COND = config::DIMS - config::TRAFO[B], INPUTS = config::DIMS > 1 ? COND : 1;
        const Column<T> h{hidden + thread};
        if (config::DIMS == 1) h(0) = T(1);
        MADNIS_UNROLL for (int i = 0; i < COND; ++i) h(i) = x[config::INDICES[B][config::TRAFO[B] + i]];
        MADNIS_UNROLL for (int i = 0; i < config::DIMS_C; ++i) h(INPUTS + i) = c[i];
        layers<B>();
    }

    template <int B> MADNIS_FUNC bool is_inside(const T* x) const {
        constexpr madnis::Bounds<T> bounds = MADNIS_BOUNDS;
        bool inside = true;
        MADNIS_UNROLL for (int j = 0; j < config::TRAFO[B]; ++j) {
            const T v = x[config::INDICES[B][j]];
            inside = inside && v >= bounds.low && v <= bounds.high;
        }
        return inside;
    }

    // transforms x and returns the log Jacobian determinant
    template <int B> MADNIS_FUNC T transform(T* x) {
        subnet<B>(x);
        if (!is_inside<B>(x)) return T(0);
        T logdet = 0;
        for (int j = 0; j < config::TRAFO[B]; ++j)
            logdet += transform_component<T, Spline, BINS, INVERSE>(x + config::INDICES[B][j], spline_params(j));
        return logdet;
    }

    // block that is evaluated in step I
    static constexpr MADNIS_FUNC int step(int i) { return INVERSE ? config::BLOCKS - 1 - i : i; }

    // Evaluates the first END blocks. The input of all blocks is stored in inputs, if given
    template <int END, int I = 0> MADNIS_FUNC T transform_blocks(T* x, T (*inputs)[config::DIMS]) {
        if constexpr (I == END) {
            return T(0);
        } else {
            if (inputs) {
                MADNIS_UNROLL for (int i = 0; i < config::DIMS; ++i) inputs[I][i] = x[i];
            }
            const T logdet = transform<step(I)>(x);
            return logdet + transform_blocks<END, I + 1>(x, inputs);
        }
    }

    // replaces the gradients of the output x of the splines by the ones of their input
    template <int B> MADNIS_FUNC void spline_backward(const T* x, T* grad_x, T grad_logdet) {
        const bool inside = is_inside<B>(x);
        for (int j = 0; j < config::TRAFO[B]; ++j) {
            const int k = config::INDICES[B][j];
            T* p = spline_params(j);
            if (inside) {
                transform_component_backward<T, Spline, BINS, INVERSE>(x[k], grad_x + k, grad_logdet, p);
            } else {
                MADNIS_UNROLL for (int k = 0; k < N_PARAMS; ++k) p[k * config::SAMPLES] = T(0);
            }
        }
    }

    template <int B, int L = config::LAYERS - 1> MADNIS_FUNC void layers_backward() {
        constexpr int N_OUT = config::UNITS[B][L + 1], N_IN = config::UNITS[B][L];
        const T *gy = buffers[(config::LAYERS - 1 - L) % 2], *x = hidden + config::HIDDEN[B][L] * config::SAMPLES;
        weight_gradients<T>(
            N_OUT, N_IN, thread, count, gy, x, grad_params + weight_index<B, L>(), grad_params + bias_index<B, L>()
        );
        if (thread < count)
            dense_backward<T, N_OUT, N_IN, config::ALIGNED[B][L]>(
                L > 0, params + weight_index<B, L>(), gy + thread, x + thread, buffers[(config::LAYERS - L) % 2] + thread
            );
        __syncthreads();
        if constexpr (L > 0) layers_backward<B, L - 1>();
    }

    // Backward pass of the blocks in the steps I, ..., 0. The gradients of the output of block I are
    // replaced by the ones of the input of block 0
    template <int I>
    MADNIS_FUNC void backward(const T (*inputs)[config::DIMS], T* grad_x, T* grad_c, T grad_logdet) {
        constexpr int B = step(I), COND = config::DIMS - config::TRAFO[B], INPUTS = config::DIMS > 1 ? COND : 1;
        if (thread < count) {
            subnet<B>(inputs[I]);
            spline_backward<B>(inputs[I], grad_x, grad_logdet);
        }
        __syncthreads();
        layers_backward<B>();
        if (thread < count) {
            const Column<T> g{buffers[config::LAYERS % 2] + thread};
            MADNIS_UNROLL for (int i = 0; i < COND; ++i) grad_x[config::INDICES[B][config::TRAFO[B] + i]] += g(i);
            MADNIS_UNROLL for (int i = 0; i < config::DIMS_C; ++i) grad_c[i] += g(INPUTS + i);
        }
        if constexpr (I > 0) backward<I - 1>(inputs, grad_x, grad_c, grad_logdet);
    }
};

// chunks contains the first sample, the number of samples and the channel of every thread block. If
// sorted is false, order contains the indices of the samples
#define MADNIS_SETUP                                                                                        \
    extern __shared__ T shared[];                                                                           \
    const int thread = threadIdx.x, *chunk = chunks + 3 * blockIdx.x;                                       \
    const bool active = thread < chunk[1];                                                                  \
    const long long i = !active ? 0 : (sorted ? chunk[0] + thread : order[chunk[0] + thread]);              \
    x += i * config::DIMS;                                                                                  \
    c += i * config::DIMS_C;                                                                                \
    Evaluation<T, Spline, BINS, INVERSE> evaluation{                                                        \
        thread, chunk[1], channels, chunk[2], params, c, nullptr, shared,                                   \
        {shared + config::FEATURES * config::SAMPLES,                                                       \
         shared + (config::FEATURES + config::BUFFER) * config::SAMPLES}                                    \
    };

template <class T, class Spline, int BINS, bool INVERSE>
__global__ void flow_forward(
    const int* chunks, int sorted, const long long* order, int channels, const T* __restrict__ params,
    const T* __restrict__ x, const T* __restrict__ c, T* __restrict__ out, T* __restrict__ logdet
) {
    MADNIS_SETUP
    if (!active) return;
    T y[config::DIMS];
    MADNIS_UNROLL for (int k = 0; k < config::DIMS; ++k) y[k] = x[k];
    logdet[i] = evaluation.template transform_blocks<config::BLOCKS>(y, nullptr);
    MADNIS_UNROLL for (int k = 0; k < config::DIMS; ++k) out[i * config::DIMS + k] = y[k];
}

// adds the gradients of the parameters to grad_params
template <class T, class Spline, int BINS, bool INVERSE>
__global__ void flow_backward(
    const int* chunks, int sorted, const long long* order, int channels, const T* __restrict__ params,
    const T* __restrict__ x, const T* __restrict__ c, const T* __restrict__ grad_out,
    const T* __restrict__ grad_logdet, T* __restrict__ grad_x, T* __restrict__ grad_c, T* grad_params
) {
    MADNIS_SETUP
    evaluation.grad_params = grad_params;
    T inputs[config::BLOCKS][config::DIMS], y[config::DIMS], gx[config::DIMS], gc[config::DIMS_C + 1], gl = 0;
    if (active) {
        MADNIS_UNROLL for (int k = 0; k < config::DIMS; ++k) y[k] = x[k];
        evaluation.template transform_blocks<config::BLOCKS - 1>(y, inputs);
        MADNIS_UNROLL for (int k = 0; k < config::DIMS; ++k) inputs[config::BLOCKS - 1][k] = y[k];
        MADNIS_UNROLL for (int k = 0; k < config::DIMS; ++k) gx[k] = grad_out[i * config::DIMS + k];
        MADNIS_UNROLL for (int k = 0; k < config::DIMS_C; ++k) gc[k] = T(0);
        gl = grad_logdet[i];
    }
    evaluation.template backward<config::BLOCKS - 1>(inputs, gx, gc, gl);
    if (active) {
        MADNIS_UNROLL for (int k = 0; k < config::DIMS; ++k) grad_x[i * config::DIMS + k] = gx[k];
        MADNIS_UNROLL for (int k = 0; k < config::DIMS_C; ++k) grad_c[i * config::DIMS_C + k] = gc[k];
    }
}
