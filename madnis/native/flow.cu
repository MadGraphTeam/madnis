// CUDA kernels for all coupling blocks of a flow, i.e. for the subnets and the splines, compiled at
// runtime by native/cuda.py. The shape of the flow is given by the constants in the namespace config
// that python inserts in front of this file:
//   DIMS, DIMS_C, BLOCKS, LAYERS   dimensions of the input and the condition, blocks, layers per subnet
//   SLOPE                          slope of the activation function for negative inputs
//   TRAFO[b], INDICES[b][i]        number of transformed components, and order of the components
//   UNITS[b][l]                    number of inputs of layer l, or of outputs of layer l - 1
//   WEIGHTS[b][l], BIASES[b][l]    position of the parameters for one channel
//   PARAMS                         number of parameters for one channel
//   SAMPLES, THREADS, GROUP        samples and threads per thread block, components per spline step
//   TILE_ROWS, TILE_STEPS          size of the part of a weight matrix in the shared memory
//   HIDDEN[l], OUTPUT, GRADIENT,   position of the arrays in the shared memory in units of SAMPLES: inputs
//   X, GRAD_X, GRAD_C, LOGDET,     of the layers, parameters of the splines, gradient of the inputs of the
//   INSIDE, TILE                   last layer, and see below
//
// A thread block evaluates up to SAMPLES samples from the same channel at once. All intermediate results
// are in the shared memory, with the shape (feature, SAMPLES). In every step, the work is distributed
// evenly between the threads, see MADNIS_SHARE, followed by a synchronization.

// loop in which every thread does its part of the work
#define MADNIS_SHARE(index, size) for (int index = thread; index < (size); index += config::THREADS)

template <class T> MADNIS_FUNC void load4(const T* data, T* out) {
    data = (const T*)__builtin_assume_aligned(data, 16);
    MADNIS_UNROLL for (int i = 0; i < 4; ++i) out[i] = data[i];
}

MADNIS_FUNC int smaller(int a, int b) { return a < b ? a : b; }

// Matrix product y(row, sample) = b(row) + sum_k a(row, k) x(k, sample) for the shared arrays x and y,
// optionally followed by the activation function. The matrix a in the global memory is w(row, k) with
// "stride" columns or, if transposed is true, w(k, row). With add, the result is added to y. Parts of a are
// copied to the shared memory. Then, every thread computes 4 x 4 numbers at a time
template <class T>
MADNIS_NOINLINE void multiply(
    int thread, int samples, int rows, int steps, const T* w, int stride, bool transposed, const T* b,
    bool add, bool activation, const T* x, T* y, T* tile
) {
    constexpr int R = config::TILE_ROWS, S = config::SAMPLES;
    for (int first_row = 0; first_row < rows; first_row += R) {
        const int n_rows = smaller(R, rows - first_row), tiles = (n_rows + 3) / 4;
        for (int first = 0; first < steps; first += config::TILE_STEPS) {
            const int n_steps = smaller(config::TILE_STEPS, steps - first), parts = (n_steps + 3) / 4;
            const bool last = first + n_steps == steps;
            __syncthreads();
            if (transposed) {
                MADNIS_SHARE(i, n_steps * tiles) {
                    const int k = i / tiles, row = i % tiles * 4;
                    const T* data = w + (long long)(first + k) * stride + first_row + row;
                    MADNIS_UNROLL for (int j = 0; j < 4; ++j)
                        if (row + j < n_rows) tile[k * R + row + j] = data[j];
                }
            } else {
                MADNIS_SHARE(i, n_rows * parts) {
                    const int row = i / parts, k = i % parts * 4;
                    const T* data = w + (long long)(first_row + row) * stride + first + k;
                    MADNIS_UNROLL for (int j = 0; j < 4; ++j)
                        if (k + j < n_steps) tile[(k + j) * R + row] = data[j];
                }
            }
            __syncthreads();
            MADNIS_SHARE(i, tiles * (samples / 4)) {
                const int row = i / (samples / 4) * 4, sample = i % (samples / 4) * 4;
                T v[16];
                MADNIS_UNROLL for (int j = 0; j < 16; ++j) v[j] = T(0);
                for (int k = 0; k < n_steps; ++k) {
                    T a[4], h[4];
                    load4(tile + k * R + row, a);
                    load4(x + (first + k) * S + sample, h);
                    MADNIS_UNROLL for (int j = 0; j < 16; ++j) v[j] += a[j / 4] * h[j % 4];
                }
                MADNIS_UNROLL for (int r = 0; r < 4; ++r) {
                    if (row + r >= n_rows) continue;
                    T* out = y + (first_row + row + r) * S + sample;
                    const T start = b ? b[first_row + row + r] : T(0);
                    MADNIS_UNROLL for (int j = 0; j < 4; ++j) {
                        T value = v[r * 4 + j] + (first == 0 && !add ? start : out[j]);
                        if (activation && last && !(value > T(0))) value *= T(config::SLOPE);
                        out[j] = value;
                    }
                }
            }
        }
    }
    __syncthreads();
}

// Gradients of the weights and biases of a layer, summed over the samples, from the gradient g of its
// output and its input x. If first is true, they replace the content of grad_w and grad_b
template <class T>
MADNIS_NOINLINE void weight_gradients(
    int thread, int samples, int n_out, int n_in, bool first, const T* g, const T* x, T* grad_w, T* grad_b
) {
    constexpr int S = config::SAMPLES;
    const int tiles = (n_in + 3) / 4;
    MADNIS_SHARE(i, (n_out + 3) / 4 * tiles) {
        const int row = i / tiles * 4, column = i % tiles * 4;
        T sum[16];
        MADNIS_UNROLL for (int j = 0; j < 16; ++j) sum[j] = T(0);
        for (int s = 0; s < samples; s += 4) {
            T a[16], h[16];
            MADNIS_UNROLL for (int j = 0; j < 4; ++j) {
                load4(g + (row + j) * S + s, a + 4 * j);
                load4(x + (column + j) * S + s, h + 4 * j);
            }
            MADNIS_UNROLL for (int j = 0; j < 64; ++j) sum[j / 4] += a[j / 16 * 4 + j % 4] * h[j / 4 % 4 * 4 + j % 4];
        }
        MADNIS_UNROLL for (int j = 0; j < 16; ++j) {
            const int o = row + j / 4, k = column + j % 4;
            if (o >= n_out || k >= n_in) continue;
            T& total = grad_w[o * n_in + k];
            total = first ? sum[j] : total + sum[j];
        }
    }
    MADNIS_SHARE(o, n_out) {
        T sum = 0;
        for (int s = 0; s < samples; ++s) sum += g[o * S + s];
        grad_b[o] = first ? sum : grad_b[o] + sum;
    }
}

template <class T> struct Column {
    T* data;
    MADNIS_FUNC T& operator()(int k) const { return data[k * config::SAMPLES]; }
};

// Replaces x by the output of the spline with the parameters p and returns the log derivative
template <class T, class Spline, int BINS, bool INVERSE> MADNIS_NOINLINE T transform_component(T* x, T* p) {
    constexpr madnis::Bounds<T> bounds = MADNIS_BOUNDS;
    T prob[Spline::params(BINS)], sel[Spline::TAPE], y, logdet;
    const Tape<T> tape{{prob}, {sel}};
    Spline::forward(bounds, BINS, INVERSE, *x, Column<T>{p}, tape, y, logdet);
    *x = y;
    return logdet;
}

// Returns the gradient of the input x of the spline from the gradient g of its output, and replaces the
// parameters p by their gradients
template <class T, class Spline, int BINS, bool INVERSE>
MADNIS_NOINLINE T transform_component_backward(T x, T g, T grad_logdet, T* p) {
    constexpr madnis::Bounds<T> bounds = MADNIS_BOUNDS;
    T prob[Spline::params(BINS)], sel[Spline::TAPE], grad[Spline::params(BINS)], y, logdet, grad_x;
    const Tape<T> tape{{prob}, {sel}};
    Spline::forward(bounds, BINS, INVERSE, x, Column<T>{p}, tape, y, logdet);
    Spline::backward(bounds, BINS, INVERSE, g, grad_logdet, tape, Array<T>{grad}, grad_x);
    MADNIS_UNROLL for (int k = 0; k < Spline::params(BINS); ++k) p[k * config::SAMPLES] = grad[k];
    return grad_x;
}

// One thread of a thread block, with the functions for the individual steps. The arguments b and step are
// the index of a coupling block and its position in the order of the evaluation
template <class T, class Spline, int BINS, bool INVERSE> struct Worker {
    static constexpr int S = config::SAMPLES, N_PARAMS = Spline::params(BINS);

    int thread, channels, channel;
    const T *params, *c;
    T* shared;
    const long long* order;
    // position of the current samples, their number, and the same rounded up to a multiple of 4. The
    // additional samples are zero, and so are their gradients
    int begin, count, samples;

    MADNIS_FUNC T* array(int position) const { return shared + position * S; }
    MADNIS_FUNC long long index(int s) const { return order ? order[begin + s] : begin + s; }
    static MADNIS_FUNC int block(int step) { return INVERSE ? config::BLOCKS - 1 - step : step; }
    MADNIS_FUNC const T* weights(int b, int l) const {
        const long long size = config::UNITS[b][l + 1] * config::UNITS[b][l];
        return params + (long long)channels * config::WEIGHTS[b][l] + channel * size;
    }
    MADNIS_FUNC const T* biases(int b, int l) const {
        return params + (long long)channels * config::BIASES[b][l] + (long long)channel * config::UNITS[b][l + 1];
    }

    MADNIS_FUNC void select(int first, int end) {
        begin = first;
        count = smaller(S, end - first);
        samples = (count + 3) / 4 * 4;
    }

    // copies numbers for all samples to the shared memory, or back
    MADNIS_FUNC void load(int size, const T* data, int stride, T* out) const {
        MADNIS_SHARE(i, size * samples) {
            const int s = i % samples, k = i / samples;
            out[k * S + s] = s < count ? data[index(s) * stride + k] : T(0);
        }
    }
    MADNIS_FUNC void store(int size, const T* in, T* data, int stride) const {
        MADNIS_SHARE(i, size * samples) {
            const int s = i % samples, k = i / samples;
            if (s < count) data[index(s) * stride + k] = in[k * S + s];
        }
    }

    // evaluates all layers of the subnet but the last one, for the inputs in the array X
    MADNIS_FUNC void hidden_layers(int b) const {
        const int trafo = config::TRAFO[b], condition = config::DIMS > 1 ? config::DIMS - trafo : 1;
        constexpr madnis::Bounds<T> bounds = MADNIS_BOUNDS;
        const T* x = array(config::X);
        T* h = array(config::HIDDEN[0]);
        MADNIS_SHARE(s, samples) {
            bool inside = true;
            for (int j = 0; j < trafo; ++j) {
                const T v = x[config::INDICES[b][j] * S + s];
                inside = inside && v >= bounds.low && v <= bounds.high;
            }
            array(config::INSIDE)[s] = T(inside);
        }
        MADNIS_SHARE(i, condition * samples) {
            const int s = i % samples, k = i / samples;
            h[k * S + s] = config::DIMS > 1 ? x[config::INDICES[b][trafo + k] * S + s] : T(1);
        }
        load(config::DIMS_C, c, config::DIMS_C, h + condition * S);
        for (int l = 0; l < config::LAYERS - 1; ++l)
            multiply<T>(
                thread, samples, config::UNITS[b][l + 1], config::UNITS[b][l], weights(b, l), config::UNITS[b][l],
                false, biases(b, l), false, true, array(config::HIDDEN[l]), array(config::HIDDEN[l + 1]),
                array(config::TILE)
            );
    }

    // evaluates the last layer for the parameters of n splines
    MADNIS_FUNC void last_layer(int b, int first, int n) const {
        constexpr int L = config::LAYERS - 1;
        const int n_in = config::UNITS[b][L], row = first * N_PARAMS;
        multiply<T>(
            thread, samples, n * N_PARAMS, n_in, weights(b, L) + row * n_in, n_in, false, biases(b, L) + row,
            false, false, array(config::HIDDEN[L]), array(config::OUTPUT), array(config::TILE)
        );
    }

    // transforms the components in the array X, and adds the log derivatives to the array LOGDET
    MADNIS_FUNC void transform(int b) const {
        hidden_layers(b);
        for (int first = 0; first < config::TRAFO[b]; first += config::GROUP) {
            const int n = smaller(config::GROUP, config::TRAFO[b] - first);
            last_layer(b, first, n);
            MADNIS_SHARE(i, n * samples) {
                const int s = i % samples, j = i / samples;
                if (array(config::INSIDE)[s] == T(0)) continue;
                T* x = array(config::X) + config::INDICES[b][first + j] * S + s;
                array(config::LOGDET)[(first + j) * S + s] += transform_component<T, Spline, BINS, INVERSE>(
                    x, array(config::OUTPUT) + j * N_PARAMS * S + s
                );
            }
        }
        __syncthreads();
    }

    // Replaces the gradients of the output of a block in the array GRAD_X by the ones of its input, which
    // is in the array X, and computes the gradients of the parameters
    MADNIS_FUNC void backward(int b, bool replace, T* grads) const {
        constexpr int L = config::LAYERS - 1;
        const int trafo = config::TRAFO[b], n_last = config::UNITS[b][L];
        T *grad_x = array(config::GRAD_X), *output = array(config::OUTPUT), *g = array(config::GRADIENT);
        hidden_layers(b);
        for (int first = 0; first < trafo; first += config::GROUP) {
            const int n = smaller(config::GROUP, trafo - first), row = first * N_PARAMS;
            last_layer(b, first, n);
            MADNIS_SHARE(i, n * samples) {
                const int s = i % samples, j = i / samples, k = config::INDICES[b][first + j] * S + s;
                T* p = output + j * N_PARAMS * S + s;
                if (s < count && array(config::INSIDE)[s] != T(0)) {
                    grad_x[k] = transform_component_backward<T, Spline, BINS, INVERSE>(
                        array(config::X)[k], grad_x[k], array(config::LOGDET)[s], p
                    );
                } else {
                    MADNIS_UNROLL for (int m = 0; m < N_PARAMS; ++m) p[m * S] = T(0);
                }
            }
            __syncthreads();
            weight_gradients<T>(
                thread, samples, n * N_PARAMS, n_last, replace, output, array(config::HIDDEN[L]),
                grads + config::WEIGHTS[b][L] + row * n_last, grads + config::BIASES[b][L] + row
            );
            multiply<T>(
                thread, samples, n_last, n * N_PARAMS, weights(b, L) + row * n_last, n_last, true, nullptr,
                first > 0, false, output, g, array(config::TILE)
            );
        }
        for (int l = L - 1; l >= 0; --l) {
            // g is the gradient of the input of layer l + 1. The array with this input is not needed
            // anymore after the first step, so it is used for the next gradient
            const int n_in = config::UNITS[b][l], n_out = config::UNITS[b][l + 1];
            T* h = array(config::HIDDEN[l + 1]);
            MADNIS_SHARE(i, n_out * samples) {
                const int k = i / samples * S + i % samples;
                if (!(h[k] > T(0))) g[k] *= T(config::SLOPE);
            }
            __syncthreads();
            weight_gradients<T>(
                thread, samples, n_out, n_in, replace, g, array(config::HIDDEN[l]),
                grads + config::WEIGHTS[b][l], grads + config::BIASES[b][l]
            );
            multiply<T>(
                thread, samples, n_in, n_out, weights(b, l), n_in, true, nullptr, false, false, g, h,
                array(config::TILE)
            );
            g = h;
        }
        const int condition = config::DIMS > 1 ? config::DIMS - trafo : 1;
        MADNIS_SHARE(i, (config::DIMS - trafo) * samples) {
            const int s = i % samples, k = i / samples;
            grad_x[config::INDICES[b][trafo + k] * S + s] += g[k * S + s];
        }
        MADNIS_SHARE(i, config::DIMS_C * samples) {
            const int k = i / samples * S + i % samples;
            array(config::GRAD_C)[k] += g[condition * S + k];
        }
        __syncthreads();
    }
};

// chunks contains the first sample, the number of samples and the channel of every thread block. If
// sorted is false, order contains the indices of the samples. If save is not zero, the inputs of all blocks
// are stored in the array inputs with the shape (n, BLOCKS, DIMS)
template <class T, class Spline, int BINS, bool INVERSE>
__global__ void flow_forward(
    const int* chunks, int sorted, const long long* order, int channels, const T* params, const T* x, const T* c,
    T* out, T* logdet, int save, T* inputs
) {
    extern __shared__ T shared[];
    const int thread = threadIdx.x, *chunk = chunks + 3 * blockIdx.x;
    Worker<T, Spline, BINS, INVERSE> worker{thread, channels, chunk[2], params, c, shared, sorted ? nullptr : order};
    worker.select(chunk[0], chunk[0] + chunk[1]);
    T *state = worker.array(config::X), *terms = worker.array(config::LOGDET);
    worker.load(config::DIMS, x, config::DIMS, state);
    MADNIS_SHARE(i, config::DIMS * config::SAMPLES) terms[i] = T(0);
    __syncthreads();
    for (int step = 0; step < config::BLOCKS; ++step) {
        if (save) worker.store(config::DIMS, state, inputs + step * config::DIMS, config::BLOCKS * config::DIMS);
        worker.transform(worker.block(step));
    }
    worker.store(config::DIMS, state, out, config::DIMS);
    MADNIS_SHARE(s, worker.count) {
        T sum = 0;
        for (int k = 0; k < config::DIMS; ++k) sum += terms[k * config::SAMPLES + s];
        logdet[worker.index(s)] = sum;
    }
}

// Every thread block evaluates several chunks, and stores the sum of the gradients of the parameters in its
// own part of grads, with the shape (thread blocks, PARAMS)
template <class T, class Spline, int BINS, bool INVERSE>
__global__ void flow_backward(
    const int* chunks, int sorted, const long long* order, int channels, const T* params, const T* inputs,
    const T* c, const T* grad_out, const T* grad_logdet, T* grad_x, T* grad_c, T* grads
) {
    extern __shared__ T shared[];
    const int thread = threadIdx.x, *chunk = chunks + 3 * blockIdx.x, end = chunk[0] + chunk[1];
    Worker<T, Spline, BINS, INVERSE> worker{thread, channels, chunk[2], params, c, shared, sorted ? nullptr : order};
    grads += (long long)blockIdx.x * config::PARAMS;
    for (int begin = chunk[0]; begin < end; begin += config::SAMPLES) {
        worker.select(begin, end);
        worker.load(config::DIMS, grad_out, config::DIMS, worker.array(config::GRAD_X));
        worker.load(1, grad_logdet, 1, worker.array(config::LOGDET));
        MADNIS_SHARE(i, config::DIMS_C * config::SAMPLES) worker.array(config::GRAD_C)[i] = T(0);
        for (int step = config::BLOCKS - 1; step >= 0; --step) {
            const T* data = inputs + step * config::DIMS;
            worker.load(config::DIMS, data, config::BLOCKS * config::DIMS, worker.array(config::X));
            __syncthreads();
            worker.backward(worker.block(step), begin == chunk[0], grads);
        }
        worker.store(config::DIMS, worker.array(config::GRAD_X), grad_x, config::DIMS);
        worker.store(config::DIMS_C, worker.array(config::GRAD_C), grad_c, config::DIMS_C);
        __syncthreads();
    }
}

// Sums the gradients from flow_backward over the thread blocks first[channel], ..., first[channel + 1] - 1
// for every channel. The result has the same order as the parameters, with one thread per number
template <class T> __global__ void flow_reduce(int size, int channels, const int* first, const T* grads, T* out) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int k = 0;
    while (i >= (long long)channels * config::OFFSETS[k + 1]) ++k;
    const long long position = i - (long long)channels * config::OFFSETS[k];
    const int n = config::OFFSETS[k + 1] - config::OFFSETS[k];
    const int channel = position / n, parameter = config::OFFSETS[k] + position % n;
    T sum = 0;
    for (int j = first[channel]; j < first[channel + 1]; ++j) sum += grads[(long long)j * config::PARAMS + parameter];
    out[i] = sum;
}
