// Implementation of the sampler in madnis.h: reads a flow from a file and evaluates it. This file is
// included at the end of kernels.cpp.

#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

#ifdef __APPLE__
#include <dlfcn.h>
#endif

#include "madnis.h"

namespace madnis {

// Reads numbers from the content of a file. The files only contain int64 and double
class Reader {
public:
    explicit Reader(const std::string& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) throw std::runtime_error("Could not open " + path);
        data_.resize(std::size_t(file.tellg()));
        file.seekg(0);
        file.read(data_.data(), std::streamsize(data_.size()));
        if (!file) throw std::runtime_error("Could not read " + path);
    }
    std::string text(std::size_t n) {
        const char* begin = take(1, n);
        return std::string(begin, n);
    }
    template <class T> std::vector<T> get(std::size_t n) {
        const char* begin = take(sizeof(T), n);
        std::vector<T> values(n);
        if (n > 0) std::memcpy(values.data(), begin, n * sizeof(T));
        return values;
    }
    // an integer between low and high
    int64_t integer(int64_t low, int64_t high) {
        const int64_t value = get<int64_t>(1)[0];
        check(value >= low && value <= high);
        return value;
    }
    bool finished() const { return used_ == data_.size(); }
    static void check(bool valid) {
        if (!valid) throw std::runtime_error("The file is damaged");
    }

private:
    const char* take(std::size_t size, std::size_t n) {
        check(n <= (data_.size() - used_) / size);
        const char* begin = data_.data() + used_;
        used_ += n * size;
        return begin;
    }
    std::vector<char> data_;
    std::size_t used_ = 0;
};

// writes numbers in the same format
class Writer {
public:
    explicit Writer(const std::string& path) : path_(path), file_(path, std::ios::binary) {}
    void text(const std::string& value) { file_.write(value.data(), std::streamsize(value.size())); }
    void integers(const std::vector<int64_t>& values) { put(values); }
    template <class T> void numbers(const std::vector<T>& values) {
        put(std::vector<double>(values.begin(), values.end()));
    }
    void finish() {
        file_.close();
        if (!file_) throw std::runtime_error("Could not write " + path_);
    }

private:
    template <class T> void put(const std::vector<T>& values) {
        file_.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(T)));
    }
    std::string path_;
    std::ofstream file_;
};

// weights and biases of several layers in single and double precision
struct Parameters {
    std::vector<std::vector<double>> values64;
    std::vector<std::vector<float>> values32;
    std::vector<const void*> pointers64, pointers32;

    void add(std::vector<double> values) {
        values32.emplace_back(values.begin(), values.end());
        values64.push_back(std::move(values));
    }
    template <class T> std::vector<std::vector<T>>& values() {
        if constexpr (std::is_same<T, double>::value) return values64;
        else return values32;
    }
    // the values in one precision were changed, so the other ones are set to the same numbers
    template <class T> void update() {
        using Other = std::conditional_t<std::is_same<T, double>::value, float, double>;
        for (std::size_t l = 0; l < values64.size(); ++l)
            std::copy(values<T>()[l].begin(), values<T>()[l].end(), values<Other>()[l].begin());
    }
    void link() {
        pointers64.clear();
        pointers32.clear();
        for (const auto& values : values64) pointers64.push_back(values.data());
        for (const auto& values : values32) pointers32.push_back(values.data());
    }
    template <class T> const void* const* pointers() const {
        return std::is_same<T, double>::value ? pointers64.data() : pointers32.data();
    }
    template <class T> const T* layer(int l) const { return static_cast<const T*>(pointers<T>()[l]); }
};

} // namespace madnis

namespace {

// BLAS is much faster than the own matrix product on Apple chips, see native/cpu.py
template <class T> void* find_gemm() {
#ifdef __APPLE__
    static void* const function = [] {
        void* library = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY);
        return library ? dlsym(library, std::is_same<T, double>::value ? "dgemm_" : "sgemm_") : nullptr;
    }();
    return function;
#else
    return nullptr;
#endif
}

} // namespace

namespace madnis {

// Flow and channel weight network
struct Model {
    MadnisFlow flow{};
    int channels = 0;
    std::vector<int64_t> indices, flow_channel;
    std::vector<int32_t> trafo_dims, units;
    Parameters weights, biases;
    std::vector<double> channel_probs; // not normalized
    // channel weight network
    int weight_layers = 0;
    double weight_slope = 0;
    std::vector<int64_t> weight_units;
    std::vector<double> active; // one for channels that are used, zero for dropped channels
    Parameters cw_weights, cw_biases;

    int params() const {
        int params = 0;
        dispatch<float>(flow.spline, [&](auto* spline) {
            params = std::remove_pointer_t<decltype(spline)>::params(flow.bins);
        });
        return params;
    }
    // input features of the subnet of block k
    int subnet_inputs(int k) const { return flow.dims - trafo_dims[k] + (flow.dims == 1) + flow.dims_c; }
    // number of weights and biases of layer l of the subnet of block k
    std::pair<std::size_t, std::size_t> layer_size(int k, int l) const {
        const int32_t* n = units.data() + k * (flow.layers + 1) + l;
        const std::size_t n_out = std::size_t(flow.channels) * n[1];
        return {n_out * n[0], n_out};
    }

    explicit Model(const std::string& path) {
        Reader reader(path);
        if (reader.text(8) != "MADNIS01")
            throw std::runtime_error(path + " was not written by this version of MadNIS");
        const int64_t big = 1 << 20;
        flow.spline = int32_t(reader.integer(0, 2));
        flow.bins = int32_t(reader.integer(1, big));
        flow.dims = int32_t(reader.integer(1, big));
        flow.dims_c = int32_t(reader.integer(0, big));
        flow.blocks = int32_t(reader.integer(1, big));
        flow.layers = int32_t(reader.integer(1, big));
        flow.channels = reader.integer(1, big);
        channels = int(reader.integer(1, big));
        weight_layers = int(reader.integer(0, big));
        const auto numbers = reader.get<double>(7);
        std::tie(flow.low, flow.high, flow.min_width, flow.min_height, flow.min_derivative) =
            std::make_tuple(numbers[0], numbers[1], numbers[2], numbers[3], numbers[4]);
        flow.slope = numbers[5];
        weight_slope = numbers[6];

        const int layers = flow.layers, dims = flow.dims;
        indices = reader.get<int64_t>(std::size_t(flow.blocks) * dims);
        for (int64_t i : indices) Reader::check(i >= 0 && i < dims);
        for (int k = 0; k < flow.blocks; ++k) trafo_dims.push_back(int32_t(reader.integer(0, dims)));
        for (int k = 0; k < flow.blocks; ++k) {
            for (int l = 0; l <= layers; ++l) units.push_back(int32_t(reader.integer(0, big)));
            Reader::check(units[k * (layers + 1)] == subnet_inputs(k));
            Reader::check(units.back() == int64_t(trafo_dims[k]) * params());
        }
        for (int i = 0; i < channels; ++i) flow_channel.push_back(reader.integer(0, flow.channels - 1));
        channel_probs = reader.get<double>(channels);
        for (double p : channel_probs) Reader::check(p >= 0 && std::isfinite(p));
        for (int k = 0; k < flow.blocks; ++k)
            for (int l = 0; l < layers; ++l) {
                const auto size = layer_size(k, l);
                weights.add(reader.get<double>(size.first));
                biases.add(reader.get<double>(size.second));
            }
        if (weight_layers > 0) {
            for (int l = 0; l <= weight_layers; ++l) weight_units.push_back(reader.integer(1, big));
            Reader::check(weight_units.back() == channels);
            active = reader.get<double>(channels);
            for (int l = 0; l < weight_layers; ++l) {
                cw_weights.add(reader.get<double>(std::size_t(weight_units[l + 1]) * weight_units[l]));
                cw_biases.add(reader.get<double>(std::size_t(weight_units[l + 1])));
            }
        }
        Reader::check(reader.finished());
        link();
    }
    // the same format as in export.py
    void save(const std::string& path) const {
        Writer writer(path);
        writer.text("MADNIS01");
        writer.integers({flow.spline, flow.bins, flow.dims, flow.dims_c, flow.blocks, flow.layers});
        writer.integers({flow.channels, channels, weight_layers});
        writer.numbers<double>({flow.low, flow.high, flow.min_width, flow.min_height, flow.min_derivative});
        writer.numbers<double>({flow.slope, weight_slope});
        writer.integers(indices);
        writer.integers({trafo_dims.begin(), trafo_dims.end()});
        writer.integers({units.begin(), units.end()});
        writer.integers(flow_channel);
        writer.numbers(channel_probs);
        for (std::size_t l = 0; l < weights.values64.size(); ++l) {
            writer.numbers(weights.values64[l]);
            writer.numbers(biases.values64[l]);
        }
        if (weight_layers > 0) {
            writer.integers(weight_units);
            writer.numbers(active);
            for (int l = 0; l < weight_layers; ++l) {
                writer.numbers(cw_weights.values64[l]);
                writer.numbers(cw_biases.values64[l]);
            }
        }
        writer.finish();
    }
    Model() = default;
    Model(const Model& other) {
        *this = other;
        link();
    }

    // sets all pointers
    void link() {
        weights.link();
        biases.link();
        cw_weights.link();
        cw_biases.link();
        flow.indices = indices.data();
        flow.trafo_dims = trafo_dims.data();
        flow.units = units.data();
        flow.gemm_min = 1 << 15;
        flow.threads = std::max(flow.threads, 1);
    }

private:
    Model& operator=(const Model&) = default;
};

} // namespace madnis

struct madnis_sampler : madnis::Model {
    std::vector<double> cumulative_probs;

    explicit madnis_sampler(const madnis::Model& model) : Model(model) {
        // all variances are zero if the integrand is constant
        const bool valid = *std::max_element(channel_probs.begin(), channel_probs.end()) > 0;
        if (!valid) std::fill(channel_probs.begin(), channel_probs.end(), 1.0);
        cumulative_probs.resize(channels);
        std::partial_sum(channel_probs.begin(), channel_probs.end(), cumulative_probs.begin());
    }
};

namespace {

thread_local std::string last_error;

// runs a function and translates exceptions to an error code
template <class Func> int guard(const Func& func) {
    try {
        func();
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

template <class T>
void evaluate(
    const madnis_sampler& s, int64_t n, const T* in, const int64_t* channel, const T* c, bool inverse, T* out, T* prob
) {
    if (!channel && s.channels > 1) throw std::runtime_error("The channels of the samples are missing");
    if (!c && s.flow.dims_c > 0) throw std::runtime_error("The condition is missing");
    if (n <= 0) return;
    MadnisFlow flow = s.flow;
    flow.inverse = inverse;
    flow.weights = s.weights.pointers<T>();
    flow.biases = s.biases.pointers<T>();
    flow.gemm = find_gemm<T>();
    std::vector<int64_t> flow_channel(channel || flow.channels > 1 ? std::size_t(n) : 0, s.flow_channel[0]);
    for (int64_t i = 0; channel && i < n; ++i) {
        if (channel[i] < 0 || channel[i] >= s.channels)
            throw std::runtime_error("There is no channel " + std::to_string(channel[i]));
        flow_channel[i] = s.flow_channel[channel[i]];
    }
    const int64_t offsets[] = {0, n};
    const int64_t* sorted_by = flow.channels > 1 ? flow_channel.data() : nullptr;
    run_flow<T>(flow, n, in, c, sorted_by, offsets, out, prob, nullptr, nullptr, nullptr, nullptr);
    // the latent space is uniform, so the density is the Jacobian determinant from x to r
    const T sign = inverse ? T(-1) : T(1);
    for (int64_t i = 0; i < n; ++i) prob[i] = std::exp(sign * prob[i]);
}

// Channel weight network for chunks of samples, with the same memory layout as the flow
template <class T> struct WeightNetwork : Layers<T> {
    using typename Layers<T>::V;
    using typename Layers<T>::M;
    using Layers<T>::W;
    using Layers<T>::STRIDE;

    const madnis::Model& model;
    explicit WeightNetwork(const madnis::Model& m) : Layers<T>{find_gemm<T>(), 1 << 15, T(m.weight_slope)}, model(m) {}

    struct Buffers {
        std::vector<T*> h; // input of every layer, and the normalized channel weights
        T *scale, *g, *next, *outer;
        int m, vectors;
    };
    int units(int l) const { return int(model.weight_units[l]); }

    // evaluates m samples. y and the prior channel weights start at the first one
    Buffers forward(int m, const T* y, const T* prior) const {
        const int layers = model.weight_layers, channels = model.channels;
        const int64_t* n = model.weight_units.data();
        const int64_t rows = std::accumulate(n, n + layers + 1, int64_t(0));
        const int64_t max_units = *std::max_element(n, n + layers + 1);
        const std::size_t outer_size = std::size_t(max_units + W) * (CHUNK + MADNIS_ROWS);
        arena.reset(((rows + 2 * max_units + 1) * STRIDE + outer_size) * sizeof(T) + std::size_t(layers + 5) * 128);
        Buffers b;
        b.m = m;
        b.vectors = (m + W - 1) / W;
        for (int l = 0; l <= layers; ++l) b.h.push_back(arena.get<T>(std::size_t(STRIDE) * units(l)));
        b.scale = arena.get<T>(STRIDE);
        b.g = arena.get<T>(std::size_t(STRIDE) * max_units);
        b.next = arena.get<T>(std::size_t(STRIDE) * max_units);
        b.outer = arena.get<T>(outer_size);

        // the last sample is used as padding
        const int padded = b.vectors * W;
        for (int k = 0; k < padded; ++k) {
            const T* row = y + std::ptrdiff_t(std::min(k, m - 1)) * units(0);
            for (int j = 0; j < units(0); ++j) b.h[0][std::ptrdiff_t(j) * STRIDE + k] = row[j];
        }
        for (int l = 0; l < layers; ++l) {
            const T *w = model.cw_weights.layer<T>(l), *bias = model.cw_biases.layer<T>(l);
            this->multiply(units(l + 1), units(l), padded, w, false, bias, b.h[l], b.h[l + 1]);
            if (l < layers - 1) this->activate(units(l + 1), b.vectors, b.h[l + 1]);
        }

        // softmax including the prior channel weights
        T* alpha = b.h[layers];
        for (int v = 0; v < b.vectors; ++v) {
            V max = M::load(alpha + v * W);
            for (int j = 1; j < channels; ++j) {
                const V value = M::load(alpha + std::ptrdiff_t(j) * STRIDE + v * W);
                max = select(value > max, value, max);
            }
            for (int j = 0; j < channels; ++j) {
                T* p = alpha + std::ptrdiff_t(j) * STRIDE + v * W;
                M::store(p, vexp(V(M::load(p) - max)) * T(model.active[j]));
            }
        }
        for (int k = 0; prior && k < padded; ++k) {
            const T* row = prior + std::ptrdiff_t(std::min(k, m - 1)) * channels;
            for (int j = 0; j < channels; ++j) alpha[std::ptrdiff_t(j) * STRIDE + k] *= row[j];
        }
        for (int v = 0; v < b.vectors; ++v) {
            V sum = {};
            for (int j = 0; j < channels; ++j) sum += M::load(alpha + std::ptrdiff_t(j) * STRIDE + v * W);
            const V norm = T(1) / select(sum > 0, sum, V(V{} + T(1)));
            for (int j = 0; j < channels; ++j) {
                T* p = alpha + std::ptrdiff_t(j) * STRIDE + v * W;
                M::store(p, M::load(p) * norm);
            }
        }
        return b;
    }

    // adds to the gradients of the weights, for the gradients grad of the weight of the given channel
    void backward(const Buffers& b, const int64_t* channel, const T* grad, T* const* gw, T* const* gb) const {
        const int layers = model.weight_layers, channels = model.channels;
        const T* alpha = b.h[layers];
        T *g = b.g, *next = b.next;
        std::fill(b.scale, b.scale + STRIDE, T(0));
        for (int k = 0; k < b.m; ++k) b.scale[k] = grad[k] * alpha[channel[k] * STRIDE + k];
        for (int j = 0; j < channels; ++j)
            for (int v = 0; v < b.vectors; ++v) {
                const std::ptrdiff_t i = std::ptrdiff_t(j) * STRIDE + v * W;
                M::store(g + i, -M::load(alpha + i) * M::load(b.scale + v * W));
            }
        for (int k = 0; k < b.m; ++k) g[channel[k] * STRIDE + k] += b.scale[k];
        for (int l = layers - 1; l >= 0; --l) {
            this->backward_parameters(units(l + 1), units(l), b.m, b.vectors, g, b.h[l], gw[l], gb[l], b.outer);
            if (l == 0) break;
            this->backward_input(units(l + 1), units(l), b.vectors, model.cw_weights.layer<T>(l), g, b.h[l], true, next);
            std::swap(g, next);
        }
    }
};

template <class T>
void channel_weights(const madnis::Model& model, int64_t n, const T* y, const T* prior, T* alpha) {
    const int channels = model.channels, layers = model.weight_layers;
    if (layers == 0) {
        if (prior) std::copy(prior, prior + n * channels, alpha);
        else std::fill(alpha, alpha + n * channels, T(1) / T(channels));
        return;
    }
    const WeightNetwork<T> network(model);
    parallel(model.flow.threads, (n + CHUNK - 1) / CHUNK, nullptr, [&](int64_t i) {
        const int64_t begin = i * CHUNK;
        const int m = int(std::min<int64_t>(CHUNK, n - begin));
        const auto b = network.forward(m, y + begin * network.units(0), prior ? prior + begin * channels : nullptr);
        for (int k = 0; k < m; ++k)
            for (int j = 0; j < channels; ++j)
                alpha[(begin + k) * channels + j] = b.h[layers][std::ptrdiff_t(j) * network.STRIDE + k];
    });
}

} // namespace

extern "C" {

int madnis_load(const char* path, madnis_sampler** sampler) {
    *sampler = nullptr;
    return guard([&] { *sampler = new madnis_sampler(madnis::Model(path)); });
}
void madnis_free(madnis_sampler* sampler) { delete sampler; }
const char* madnis_error(void) { return last_error.c_str(); }
void madnis_set_threads(madnis_sampler* sampler, int threads) { sampler->flow.threads = std::max(threads, 1); }
int madnis_dims(const madnis_sampler* sampler) { return sampler->flow.dims; }
int madnis_condition_dims(const madnis_sampler* sampler) { return sampler->flow.dims_c; }
int madnis_channels(const madnis_sampler* sampler) { return sampler->channels; }
int madnis_weight_dims(const madnis_sampler* sampler) {
    return sampler->weight_layers > 0 ? int(sampler->weight_units[0]) : 0;
}

void madnis_channel_probs(const madnis_sampler* sampler, double* probs) {
    for (int i = 0; i < sampler->channels; ++i) probs[i] = sampler->channel_probs[i] / sampler->cumulative_probs.back();
}
int madnis_select_channels(const madnis_sampler* sampler, int64_t n, const double* r, int64_t* channel) {
    return guard([&] {
        const auto& sums = sampler->cumulative_probs;
        for (int64_t i = 0; i < n; ++i) {
            if (!(r[i] >= 0 && r[i] <= 1)) throw std::runtime_error("The random numbers must be between 0 and 1");
            // channels without probability are never selected, also not for r = 1
            auto found = std::upper_bound(sums.begin(), sums.end(), r[i] * sums.back());
            if (found == sums.end()) found = std::lower_bound(sums.begin(), sums.end(), sums.back());
            channel[i] = found - sums.begin();
        }
    });
}

#define MADNIS_SAMPLER(T, SUFFIX)                                                                                      \
    int madnis_sample##SUFFIX(                                                                                         \
        const madnis_sampler* sampler, int64_t n, const T* r, const int64_t* channel, const T* c, T* x, T* prob        \
    ) {                                                                                                                \
        return guard([&] { evaluate<T>(*sampler, n, r, channel, c, true, x, prob); });                                 \
    }                                                                                                                  \
    int madnis_prob##SUFFIX(                                                                                           \
        const madnis_sampler* sampler, int64_t n, const T* x, const int64_t* channel, const T* c, T* r, T* prob        \
    ) {                                                                                                                \
        return guard([&] { evaluate<T>(*sampler, n, x, channel, c, false, r, prob); });                                \
    }                                                                                                                  \
    int madnis_channel_weights##SUFFIX(                                                                                \
        const madnis_sampler* sampler, int64_t n, const T* y, const T* prior, T* alpha                                 \
    ) {                                                                                                                \
        return guard([&] { channel_weights<T>(*sampler, n, y, prior, alpha); });                                       \
    }
MADNIS_SAMPLER(double, )
MADNIS_SAMPLER(float, _f32)

} // extern "C"
