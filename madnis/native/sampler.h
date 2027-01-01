// Implementation of the interface in madnis.h: reads a trained flow from a file and evaluates it. This
// file is included at the end of kernels.cpp.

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

// weights and biases of several layers in single and double precision
struct Parameters {
    std::vector<std::vector<double>> values64;
    std::vector<std::vector<float>> values32;
    std::vector<const void*> pointers64, pointers32;

    void read(Reader& reader, std::size_t n) { values64.push_back(reader.get<double>(n)); }
    void finish() {
        for (const auto& values : values64) values32.emplace_back(values.begin(), values.end());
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

struct madnis_sampler {
    MadnisFlow flow{};
    int channels;
    std::vector<int64_t> indices, flow_channel;
    std::vector<int32_t> trafo_dims, units;
    madnis::Parameters weights, biases;
    std::vector<double> channel_probs, cumulative_probs;
    // channel weight network
    int weight_layers;
    double weight_slope;
    std::vector<int64_t> weight_units;
    std::vector<double> active; // one for channels that are used, zero for dropped channels
    madnis::Parameters cw_weights, cw_biases;

    explicit madnis_sampler(const std::string& path) {
        using madnis::Reader;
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
        flow.threads = 1;
        const auto numbers = reader.get<double>(7);
        std::tie(flow.low, flow.high, flow.min_width, flow.min_height, flow.min_derivative) =
            std::make_tuple(numbers[0], numbers[1], numbers[2], numbers[3], numbers[4]);
        flow.slope = numbers[5];
        weight_slope = numbers[6];

        const int layers = flow.layers, dims = flow.dims;
        int params = 0;
        dispatch<float>(flow.spline, [&](auto* spline) {
            params = std::remove_pointer_t<decltype(spline)>::params(flow.bins);
        });
        indices = reader.get<int64_t>(std::size_t(flow.blocks) * dims);
        for (int64_t i : indices) Reader::check(i >= 0 && i < dims);
        for (int k = 0; k < flow.blocks; ++k) trafo_dims.push_back(int32_t(reader.integer(0, dims)));
        for (int k = 0; k < flow.blocks; ++k) {
            for (int l = 0; l <= layers; ++l) units.push_back(int32_t(reader.integer(0, big)));
            const int n_in = dims - trafo_dims[k] + (dims == 1) + flow.dims_c;
            Reader::check(units[k * (layers + 1)] == n_in && units.back() == int64_t(trafo_dims[k]) * params);
        }
        for (int i = 0; i < channels; ++i) flow_channel.push_back(reader.integer(0, flow.channels - 1));
        channel_probs = reader.get<double>(channels);
        double sum = 0;
        for (double p : channel_probs) {
            Reader::check(p >= 0);
            cumulative_probs.push_back(sum += p);
        }
        Reader::check(sum > 0);
        for (int k = 0; k < flow.blocks; ++k)
            for (int l = 0; l < layers; ++l) {
                const int32_t* n = units.data() + k * (layers + 1) + l;
                weights.read(reader, std::size_t(flow.channels) * n[1] * n[0]);
                biases.read(reader, std::size_t(flow.channels) * n[1]);
            }
        weights.finish();
        biases.finish();
        if (weight_layers > 0) {
            for (int l = 0; l <= weight_layers; ++l) weight_units.push_back(reader.integer(1, big));
            Reader::check(weight_units.back() == channels);
            active = reader.get<double>(channels);
            for (int l = 0; l < weight_layers; ++l) {
                cw_weights.read(reader, std::size_t(weight_units[l + 1]) * weight_units[l]);
                cw_biases.read(reader, std::size_t(weight_units[l + 1]));
            }
            cw_weights.finish();
            cw_biases.finish();
        }
        Reader::check(reader.finished());
        flow.indices = indices.data();
        flow.trafo_dims = trafo_dims.data();
        flow.units = units.data();
        flow.gemm_min = 1 << 15;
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

template <class T>
void channel_weights(const madnis_sampler& s, int64_t n, const T* y, const T* prior, T* alpha) {
    const int channels = s.channels, layers = s.weight_layers;
    if (layers == 0) {
        if (prior) std::copy(prior, prior + n * channels, alpha);
        else std::fill(alpha, alpha + n * channels, T(1) / T(channels));
        return;
    }
    using M = Matrix<T>;
    using V = typename Simd<T>::V;
    const int64_t* units = s.weight_units.data();
    const int64_t max_units = *std::max_element(units, units + layers + 1);
    parallel(s.flow.threads, (n + CHUNK - 1) / CHUNK, nullptr, [&](int64_t i) {
        const int64_t begin = i * CHUNK;
        const int m = int(std::min<int64_t>(CHUNK, n - begin)), vectors = (m + M::W - 1) / M::W;
        arena.reset(std::size_t(2 * max_units + 2) * M::STRIDE * sizeof(T) + 512);
        T *h = arena.get<T>(std::size_t(max_units) * M::STRIDE), *next = arena.get<T>(std::size_t(max_units) * M::STRIDE);
        for (int j = 0; j < units[0]; ++j)
            for (int k = 0; k < vectors * M::W; ++k)
                h[std::ptrdiff_t(j) * M::STRIDE + k] = y[(begin + std::min(k, m - 1)) * units[0] + j];
        const T slope = T(s.weight_slope);
        for (int l = 0; l < layers; ++l) {
            const int n_in = int(units[l]), n_out = int(units[l + 1]);
            M::multiply(
                n_out, n_in, vectors, s.cw_weights.layer<T>(l), n_in, 1, s.cw_biases.layer<T>(l), h, M::STRIDE, next, M::STRIDE
            );
            std::swap(h, next);
            if (l == layers - 1) break;
            for (int j = 0; j < n_out; ++j)
                for (int v = 0; v < vectors; ++v) {
                    T* p = h + std::ptrdiff_t(j) * M::STRIDE + v * M::W;
                    const V value = M::load(p);
                    M::store(p, select(value > 0, value, V(value * slope)));
                }
        }
        // softmax including the prior channel weights
        for (int v = 0; v < vectors; ++v) {
            V max = M::load(h + v * M::W);
            for (int j = 1; j < channels; ++j) {
                const V value = M::load(h + std::ptrdiff_t(j) * M::STRIDE + v * M::W);
                max = select(value > max, value, max);
            }
            for (int j = 0; j < channels; ++j) {
                T* p = h + std::ptrdiff_t(j) * M::STRIDE + v * M::W;
                M::store(p, vexp(V(M::load(p) - max)));
            }
        }
        for (int k = 0; k < m; ++k) {
            const T* a = prior ? prior + (begin + k) * channels : nullptr;
            T* out = alpha + (begin + k) * channels;
            T sum = 0;
            for (int j = 0; j < channels; ++j)
                sum += out[j] = h[std::ptrdiff_t(j) * M::STRIDE + k] * T(s.active[j]) * (a ? a[j] : T(1));
            if (sum > 0)
                for (int j = 0; j < channels; ++j) out[j] /= sum;
        }
    });
}

} // namespace

extern "C" {

int madnis_load(const char* path, madnis_sampler** sampler) {
    *sampler = nullptr;
    return guard([&] { *sampler = new madnis_sampler(path); });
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
