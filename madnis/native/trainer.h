// Implementation of the training in madnis.h. This file is included at the end of kernels.cpp.
//
// The program asks for points, evaluates its function, and returns the values. The training step is the
// same as in Integrator.train_step: gradient of the loss, and one step of the Adam optimizer. Before, the
// flow can be initialized with a VEGAS grid, as with the class VegasPreTraining.

#include <cstdio>
#include <deque>
#include <limits>
#include <locale>
#include <map>
#include <random>
#include <sstream>

namespace madnis {

// options in the form "units=64 learning_rate=3e-4"
class Options {
public:
    explicit Options(const char* options) {
        std::string text = options ? options : "";
        std::replace(text.begin(), text.end(), ',', ' ');
        std::istringstream stream(text);
        for (std::string item; stream >> item;) {
            const auto equal = item.find('=');
            if (equal == std::string::npos)
                throw std::runtime_error("Expected name=value in the options, but got " + item);
            values_[item.substr(0, equal)] = item.substr(equal + 1);
        }
    }
    // index of the value in a list
    int choice(const std::string& name, const std::vector<std::string>& choices, int standard = 0) {
        const auto value = take(name);
        if (!value.first) return standard;
        const auto found = std::find(choices.begin(), choices.end(), value.second);
        if (found == choices.end()) invalid(name, value.second);
        return int(found - choices.begin());
    }
    double number(const std::string& name, double standard, double low, double high) {
        const auto value = take(name);
        if (!value.first) return standard;
        std::istringstream stream(value.second);
        stream.imbue(std::locale::classic());
        double number;
        if (!(stream >> number) || stream.peek() != EOF || !(number >= low && number <= high))
            invalid(name, value.second);
        return number;
    }
    int64_t integer(const std::string& name, int64_t standard, int64_t low, int64_t high) {
        const double value = number(name, double(standard), double(low), double(high));
        if (value != std::floor(value)) invalid(name, std::to_string(value));
        return int64_t(value);
    }
    void finish(bool loaded) const {
        if (values_.empty()) return;
        const std::string name = values_.begin()->first;
        throw std::runtime_error(
            "There is no option " + name + (loaded ? ", or it cannot be changed for an existing flow" : "")
        );
    }

private:
    std::pair<bool, std::string> take(const std::string& name) {
        const auto found = values_.find(name);
        if (found == values_.end()) return {false, ""};
        const std::string value = found->second;
        values_.erase(found);
        return {true, value};
    }
    [[noreturn]] static void invalid(const std::string& name, const std::string& value) {
        throw std::runtime_error("The option " + name + " cannot be " + value);
    }
    std::map<std::string, std::string> values_;
};

using Random = std::mt19937_64;
// uniform random number between 0 and 1, which are never returned
template <class T> INLINE T uniform(Random& random) {
    constexpr int bits = std::numeric_limits<T>::digits - 1;
    return (T(random() >> (64 - bits)) + T(0.5)) / T(uint64_t(1) << bits);
}

// Threads that wait for the next loop. Starting new ones takes too long for small training steps
class Pool {
public:
    explicit Pool(int threads) {
        for (int i = 1; i < threads; ++i) threads_.emplace_back([this] { work(); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            ++step_;
        }
        start_.notify_all();
        for (auto& thread : threads_) thread.join();
    }
    // while this object exists, the loops of this thread can use the pool
    struct Use {
        explicit Use(Pool& pool) { current() = &pool; }
        ~Use() { current() = nullptr; }
    };
    // the same arguments as the function of OpenMP
    static void run(void (*func)(void*), void* data, unsigned, unsigned) {
        Pool& pool = *current();
        {
            std::lock_guard<std::mutex> lock(pool.mutex_);
            pool.func_ = func;
            pool.data_ = data;
            pool.running_.store(int(pool.threads_.size()));
            ++pool.step_;
        }
        pool.start_.notify_all();
        func(data);
        wait(pool, pool.done_, [&] { return pool.running_.load() == 0; });
    }

private:
    static Pool*& current() {
        static thread_local Pool* pool = nullptr;
        return pool;
    }
    // the next loop often starts soon, so that it is faster to try for a short time before sleeping
    template <class Ready> static void wait(Pool& pool, std::condition_variable& condition, const Ready& ready) {
        for (int i = 0; i < 2000; ++i) {
            if (ready()) return;
            if (i % 50 == 49) std::this_thread::yield();
        }
        std::unique_lock<std::mutex> lock(pool.mutex_);
        condition.wait(lock, ready);
    }
    void work() {
        for (int64_t last = 0;;) {
            wait(*this, start_, [&] { return step_.load() != last; });
            last = step_.load();
            if (stop_) return;
            func_(data_);
            if (running_.fetch_sub(1) == 1) {
                std::lock_guard<std::mutex> lock(mutex_);
                done_.notify_one();
            }
        }
    }
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::atomic<int64_t> step_{0};
    std::atomic<int> running_{0};
    std::atomic<bool> stop_{false};
    void (*func_)(void*) = nullptr;
    void* data_ = nullptr;
};

// untrained flow with the same architecture and initialization as in python
inline Model new_model(int dims, int channels, Options& options, Random& random) {
    if (dims < 1 || channels < 1) throw std::runtime_error("The numbers of dimensions and channels must be positive");
    Model model;
    MadnisFlow& flow = model.flow;
    const int64_t big = 1 << 16;
    flow.spline = options.choice("spline", {"rqs", "quadratic", "affine"});
    flow.bins = int32_t(options.integer("bins", 10, 1, 500));
    flow.dims = dims;
    flow.layers = int32_t(options.integer("layers", 3, 1, 1000));
    flow.channels = model.channels = channels;
    flow.low = 0;
    flow.high = 1;
    flow.min_width = flow.min_height = flow.min_derivative = 1e-3;
    const int32_t units = int32_t(options.integer("units", 32, 1, big));

    // every component is transformed depending on every other one. In block 2p, the components with bit p
    // are the condition, and in block 2p + 1 the other ones. One dimension does not have a condition
    for (int bit = 0; bit == 0 || (1 << bit) < dims; ++bit)
        for (int condition : {1, 0}) {
            std::vector<int64_t> order[2];
            for (int i = 0; i < dims; ++i) order[dims > 1 && (i >> bit & 1) == condition].push_back(i);
            for (const auto& list : order) model.indices.insert(model.indices.end(), list.begin(), list.end());
            model.trafo_dims.push_back(int32_t(order[0].size()));
        }
    flow.blocks = int32_t(model.trafo_dims.size());

    // all layers start with uniform random numbers between -1 / sqrt(n_in) and 1 / sqrt(n_in), except for
    // the last one, which is zero
    auto add_layer = [&](Parameters& weights, Parameters& biases, std::size_t n_weights, std::size_t n_biases, bool last) {
        const double bound = 1 / std::sqrt(double(n_weights / n_biases));
        std::vector<double> w(n_weights), b(n_biases);
        for (auto* values : {&w, &b})
            for (double& value : *values) value = last ? 0 : bound * (2 * uniform<double>(random) - 1);
        weights.add(std::move(w));
        biases.add(std::move(b));
    };
    for (int k = 0; k < flow.blocks; ++k) {
        model.units.push_back(model.subnet_inputs(k));
        model.units.insert(model.units.end(), flow.layers - 1, units);
        model.units.push_back(model.trafo_dims[k] * model.params());
        for (int l = 0; l < flow.layers; ++l) {
            const auto size = model.layer_size(k, l);
            add_layer(model.weights, model.biases, size.first, size.second, l == flow.layers - 1);
        }
    }
    for (int i = 0; i < channels; ++i) model.flow_channel.push_back(i);
    model.channel_probs.assign(channels, 1.0);

    const int64_t weight_dims = options.integer("weight_dims", dims, 0, big);
    const int64_t weight_units = options.integer("weight_units", 32, 1, big);
    const int weight_layers = int(options.integer("weight_layers", 3, 1, 1000));
    model.weight_layers = channels > 1 && weight_dims > 0 ? weight_layers : 0;
    if (model.weight_layers > 0) {
        model.active.assign(channels, 1.0);
        model.weight_units.assign(weight_layers + 1, weight_units);
        model.weight_units.front() = weight_dims;
        model.weight_units.back() = channels;
        for (int l = 0; l < weight_layers; ++l) {
            const int64_t n_in = model.weight_units[l], n_out = model.weight_units[l + 1];
            add_layer(model.cw_weights, model.cw_biases, n_out * n_in, n_out, l == weight_layers - 1);
        }
    }
    model.link();
    return model;
}

// Means and variances of the channels in the last training steps
struct History {
    struct Step {
        std::vector<double> count, mean, variance;
    };
    std::size_t length;
    std::deque<Step> steps;

    void add(Step step) {
        steps.push_back(std::move(step));
        if (steps.size() > length) steps.pop_front();
    }
    // the numbers of points for the smallest error are proportional to the standard deviations
    std::vector<double> channel_probs(int channels) const {
        std::vector<double> probs(channels);
        for (int c = 0; c < channels; ++c) {
            double count = 0, sum = 0;
            for (const Step& step : steps) {
                count += step.count[c];
                sum += step.count[c] * step.variance[c];
            }
            probs[c] = count > 0 ? std::sqrt(sum / count) : 0;
        }
        return probs;
    }
    // average of the integrals of all steps, weighted with their inverse variances
    std::pair<double, double> integral() const {
        double sum = 0, weights = 0;
        for (const Step& step : steps) {
            double mean = 0, variance = 0;
            for (std::size_t c = 0; c < step.count.size(); ++c) {
                mean += step.mean[c];
                if (step.count[c] > 0) variance += step.variance[c] / step.count[c];
            }
            const double weight = 1 / std::max(variance, 1e-300);
            sum += weight * mean;
            weights += weight;
        }
        return {sum / weights, 1 / std::sqrt(weights)};
    }
};

// points for one training step, sorted by channel
template <class T> struct Batch {
    int64_t n = 0;
    std::vector<int64_t> channel, offsets;
    std::vector<T> x, y, prior; // y is the input of the channel weight network
    std::vector<double> value, log_q; // function divided by the density q, and logarithm of q

    // sets the numbers of points in every channel
    void resize(const std::vector<int64_t>& counts) {
        offsets.assign(1, 0);
        for (int64_t count : counts) offsets.push_back(offsets.back() + count);
        n = offsets.back();
        channel.resize(n);
        for (std::size_t c = 0; c < counts.size(); ++c)
            std::fill(channel.begin() + offsets[c], channel.begin() + offsets[c + 1], int64_t(c));
    }
};

// Points of former training steps for one channel. If it is full, the oldest ones are replaced
template <class T> struct Storage {
    Batch<T> points;
    std::vector<int64_t> order;
    int64_t next = 0;

    void add(const Batch<T>& batch, int64_t i, int64_t capacity) {
        const int64_t size = int64_t(order.size()), to = size < capacity ? size : next;
        if (size < capacity) order.push_back(to);
        next = (to + 1) % capacity;
        put(batch.x, i, batch.n, points.x, to);
        put(batch.y, i, batch.n, points.y, to);
        put(batch.prior, i, batch.n, points.prior, to);
        put(batch.value, i, batch.n, points.value, to);
        put(batch.log_q, i, batch.n, points.log_q, to);
    }
    // moves n random points to the beginning of the order
    void shuffle(int64_t n, Random& random) {
        const int64_t size = int64_t(order.size());
        for (int64_t i = 0; i < n; ++i) std::swap(order[i], order[i + int64_t(random() % uint64_t(size - i))]);
    }
    // copies one of n points with an arbitrary number of components
    template <class U>
    static void put(const std::vector<U>& from, int64_t i, int64_t n, std::vector<U>& to, int64_t j) {
        const std::size_t width = from.size() / n;
        if (to.size() < (j + 1) * width) to.resize((j + 1) * width);
        std::copy_n(from.data() + i * width, width, to.data() + j * width);
    }
};

} // namespace madnis

// Functions that do not depend on the precision of the training
struct madnis_trainer {
    virtual ~madnis_trainer() = default;
    virtual void sample(int64_t n, double* x, int64_t* channel) = 0;
    virtual void adapt_grid(int64_t n, const double* f, const double* y, const double* prior) = 0;
    virtual double train(int64_t n, const double* f, const double* y, const double* prior) = 0;
    virtual double replay(int64_t n) = 0;
    virtual madnis::Model result() const = 0;

    madnis::Model model;
    madnis::History history;
    double learning_rate;

protected:
    explicit madnis_trainer(madnis::Model m) : model(std::move(m)) {}
};

namespace madnis {
namespace {

// Updates n parameters with Adam. This is not a lambda function, because GCC does not vectorize it there
template <class T>
__attribute__((noinline)) void adam_step(
    std::size_t n, const T* __restrict grad, T size, T norm, T* __restrict value, T* __restrict mean, T* __restrict square
) {
    const T rate1 = T(1 - 0.9), rate2 = T(1 - 0.999), keep2 = T(0.999), eps = T(1e-8);
    for (std::size_t j = 0; j < n; ++j) {
        const T m = mean[j] + rate1 * (grad[j] - mean[j]);
        // Without a gradient, for example for inactive units, the mean would become a denormal number, which
        // is very slow
        mean[j] = std::abs(m) < T(1e-30) ? T(0) : m;
        square[j] = keep2 * square[j] + rate2 * grad[j] * grad[j];
        value[j] -= size * mean[j] / (std::sqrt(square[j]) * norm + eps);
    }
}

template <class T> class Training : public madnis_trainer {
public:
    Training(Model start, Random random, Options& options, bool loaded)
        : madnis_trainer(std::move(start)), trained_(loaded), random_(random), pool_(model.flow.threads),
          storage_(model.channels), capacity_(options.integer("buffer", 0, 0, int64_t(1) << 40)) {
        // the KL divergence does not train the channel weights
        variance_loss_ = options.choice("loss", {"kl", "variance"}, model.channels > 1) == 1;
        history.length = std::size_t(options.integer("history", 20, 1, 1 << 20));
        learning_rate = options.number("learning_rate", 1e-3, 0, 1e10);
        if (!loaded) {
            // the number of bins can only be reduced for the splines
            const int bins = model.flow.bins;
            vegas_bins_ = int(options.integer("vegas_bins", std::max(64, bins), bins, 1 << 16));
            vegas_damping_ = options.number("vegas_damping", 0.7, 0, 100);
        }
        add_parameters(model.weights, model.biases);
        n_flow_ = parameters_.size();
        if (variance_loss_ && model.channels > 1) add_parameters(model.cw_weights, model.cw_biases);
        for (Parameter& p : parameters_) grads_.push_back(p.grad.data());
        flow_ = model.flow;
        flow_.gomp = Pool::run;
        flow_.gemm = find_gemm<T>();
        flow_.weights = model.weights.pointers<T>();
        flow_.biases = model.biases.pointers<T>();
        flow_.grad_weights = reinterpret_cast<void* const*>(grads_.data());
        flow_.grad_biases = flow_.grad_weights + n_flow_ / 2;
        for (int c = 0; c < model.channels; ++c)
            if (model.active.empty() || model.active[c] > 0) used_.push_back(c);
        if (used_.empty()) throw std::runtime_error("The flow has no channels that are used");
    }

    void sample(int64_t n, double* x, int64_t* channel) override {
        if (n < 1) throw std::runtime_error("The number of points must be positive");
        const Pool::Use use(pool_);
        waiting_ = false;
        batch_.resize(split(n));
        const int dims = model.flow.dims;
        const std::size_t size = std::size_t(n) * dims;
        batch_.log_q.resize(n);
        if (grid_) {
            // the grid has a better resolution than the flow, as long as the flow was not trained
            std::vector<double> point(dims);
            grid_r_.resize(size);
            batch_.x.resize(size);
            for (double& value : grid_r_) value = uniform<double>(random_);
            for (int64_t i = 0; i < n; ++i) {
                batch_.log_q[i] = std::log(grid_->sample(batch_.channel[i], &grid_r_[i * dims], point.data()));
                std::copy(point.begin(), point.end(), batch_.x.begin() + i * dims);
            }
        } else {
            std::vector<T> r(size);
            for (T& value : r) value = uniform<T>(random_);
            const std::vector<T> logdet = transform(batch_, r, batch_.x, true);
            for (int64_t i = 0; i < n; ++i) batch_.log_q[i] = -double(logdet[i]);
        }
        from_flow_ = !grid_;
        // rounding can give one, where many functions are singular
        const T last = std::nextafter(T(1), T(0));
        for (T& value : batch_.x) value = std::min(value, last);
        std::copy(batch_.x.begin(), batch_.x.end(), x);
        if (channel) std::copy(batch_.channel.begin(), batch_.channel.end(), channel);
        waiting_ = true;
    }

    void adapt_grid(int64_t n, const double* f, const double* y, const double* prior) override {
        if (trained_) throw std::runtime_error("The VEGAS grid can only be adapted before the training of the flow");
        const Pool::Use use(pool_);
        const std::vector<T> alpha = receive(n, f, y, prior);
        const MadnisFlow& flow = model.flow;
        if (!grid_) {
            // the points are from the untrained flow, which does not change the random numbers
            grid_.reset(new VegasGrid(model.channels, flow.dims, vegas_bins_));
            grid_r_.assign(batch_.x.begin(), batch_.x.end());
        }
        std::vector<double> weights(n);
        for (int64_t i = 0; i < n; ++i) weights[i] = double(alpha[i]) * batch_.value[i];
        for (int c = 0; c < model.channels; ++c) {
            const int64_t begin = batch_.offsets[c], end = batch_.offsets[c + 1];
            if (begin == end) continue;
            grid_->adapt(c, end - begin, &grid_r_[begin * flow.dims], &weights[begin], vegas_damping_);
        }
        initialize_flow();
        store(prior);
    }

    double train(int64_t n, const double* f, const double* y, const double* prior) override {
        const Pool::Use use(pool_);
        const std::vector<T> alpha = receive(n, f, y, prior);
        const double loss = optimize(batch_, alpha, from_flow_ ? std::vector<double>(n, 1.0) : density_ratio(batch_));
        store(prior);
        return loss;
    }

    double replay(int64_t n) override {
        if (n < 1) throw std::runtime_error("The number of points must be positive");
        if (capacity_ == 0) throw std::runtime_error("Points are only stored with the option buffer");
        if (!stored_) throw std::runtime_error("There are no points from a former training step");
        const Pool::Use use(pool_);
        Batch<T> batch;
        batch.resize(split_stored(n));
        for (int c = 0; c < model.channels; ++c) {
            Storage<T>& storage = storage_[c];
            const int64_t count = batch.offsets[c + 1] - batch.offsets[c], size = int64_t(storage.order.size());
            storage.shuffle(count, random_);
            for (int64_t i = 0; i < count; ++i) {
                const int64_t from = storage.order[i], to = batch.offsets[c] + i;
                Storage<T>::put(storage.points.x, from, size, batch.x, to);
                Storage<T>::put(storage.points.y, from, size, batch.y, to);
                Storage<T>::put(storage.points.prior, from, size, batch.prior, to);
                Storage<T>::put(storage.points.value, from, size, batch.value, to);
                Storage<T>::put(storage.points.log_q, from, size, batch.log_q, to);
            }
        }
        return optimize(batch, channel_weights(batch), density_ratio(batch));
    }

    Model result() const override {
        Model result = model;
        result.weights.update<T>();
        result.biases.update<T>();
        result.cw_weights.update<T>();
        result.cw_biases.update<T>();
        if (model.channels > 1 && !history.steps.empty()) result.channel_probs = history.channel_probs(model.channels);
        return result;
    }

private:
    // takes the values for the sampled points, and returns the channel weights
    std::vector<T> receive(int64_t n, const double* f, const double* y, const double* prior) {
        if (!waiting_)
            throw std::runtime_error("There are no points, which have to be sampled before every training step");
        if (n != batch_.n) {
            const std::string expected = std::to_string(batch_.n);
            throw std::runtime_error("Expected " + expected + " values for the sampled points, but got " + std::to_string(n));
        }
        const int channels = model.channels;
        if (channels == 1) prior = nullptr;
        check(f, prior);
        const bool network = model.weight_layers > 0;
        const std::size_t weight_dims = network ? std::size_t(model.weight_units[0]) : 0;
        if (network && !y && weight_dims != std::size_t(model.flow.dims))
            throw std::runtime_error("The input of the channel weights is missing");
        if (capacity_ > 0 && stored_ && bool(prior) != has_prior_)
            throw std::runtime_error("The prior channel weights are needed in all training steps or in none of them");

        batch_.value.resize(n);
        for (int64_t i = 0; i < n; ++i) batch_.value[i] = f[i] * std::exp(-batch_.log_q[i]);
        batch_.prior.assign(prior, prior ? prior + n * channels : prior);
        batch_.y.assign(weight_dims * n, T(0));
        for (int64_t i = 0; network && i < n; ++i) {
            // y might not be defined at points that do not contribute
            if (f[i] == 0) continue;
            for (std::size_t j = 0; j < weight_dims; ++j) {
                const std::size_t k = i * weight_dims + j;
                batch_.y[k] = y ? T(y[k]) : batch_.x[k];
            }
        }
        const std::vector<T> alpha = channel_weights(batch_);
        add_to_history(alpha);
        return alpha;
    }
    // finishes a step with the sampled points
    void store(const double* prior) {
        for (int64_t i = 0; capacity_ > 0 && i < batch_.n; ++i) storage_[batch_.channel[i]].add(batch_, i, capacity_);
        stored_ = true;
        has_prior_ = prior && model.channels > 1;
        waiting_ = false;
    }

    // Sets the last biases of the subnets so that every dimension is transformed once as by the grid. The
    // weights of these layers are still zero
    void initialize_flow() {
        const MadnisFlow& flow = model.flow;
        const int params = model.params();
        std::vector<bool> done(flow.dims);
        for (int k = 0; k < flow.blocks; ++k) {
            T* biases = model.biases.values<T>()[(k + 1) * flow.layers - 1].data();
            for (int i = 0; i < model.trafo_dims[k]; ++i) {
                const int d = int(model.indices[k * flow.dims + i]);
                if (done[d]) continue;
                done[d] = true;
                for (int c = 0; c < model.channels; ++c) {
                    const auto values = grid_to_spline(flow, grid_->get(c, d), vegas_bins_);
                    std::copy(values.begin(), values.end(), biases + (c * model.trafo_dims[k] + i) * params);
                }
            }
        }
    }

    struct Parameter {
        std::vector<T>* value;
        std::vector<T> grad, mean, square;
    };
    void add_parameters(Parameters& weights, Parameters& biases) {
        for (Parameters* p : {&weights, &biases})
            for (auto& values : p->values<T>()) {
                const std::vector<T> zero(values.size());
                parameters_.push_back({&values, zero, zero, zero});
            }
    }

    // evaluates the flow for the points of a batch, and returns the logarithm of the Jacobian determinant
    std::vector<T> transform(const Batch<T>& batch, const std::vector<T>& in, std::vector<T>& out, bool inverse) {
        std::vector<T> logdet(batch.n);
        out.resize(in.size());
        flow_.inverse = inverse;
        run_flow<T>(
            flow_, batch.n, in.data(), nullptr, nullptr, batch.offsets.data(), out.data(), logdet.data(),
            nullptr, nullptr, nullptr, nullptr
        );
        return logdet;
    }

    // density of the flow divided by the one that was used to sample the points
    std::vector<double> density_ratio(const Batch<T>& batch) {
        std::vector<T> r;
        const std::vector<T> logdet = transform(batch, batch.x, r, false);
        std::vector<double> ratio(batch.n);
        for (int64_t i = 0; i < batch.n; ++i) ratio[i] = std::exp(double(logdet[i]) - batch.log_q[i]);
        return ratio;
    }

    // the same number of points for every channel that is used
    std::vector<int64_t> split(int64_t n) const {
        const int64_t size = int64_t(used_.size());
        std::vector<int64_t> counts(model.channels, 0);
        // the first channels have one point less
        for (int64_t i = 0; i < size; ++i) counts[used_[i]] = (n + i) / size;
        return counts;
    }
    // points that are missing in some channels are taken from the other ones
    std::vector<int64_t> split_stored(int64_t n) const {
        std::vector<int64_t> counts(model.channels, 0);
        for (bool found = true; found && n > 0;) {
            std::vector<int> spare;
            for (int c : used_)
                if (counts[c] < int64_t(storage_[c].order.size())) spare.push_back(c);
            found = !spare.empty();
            int64_t left = n;
            for (std::size_t i = 0; i < spare.size(); ++i) {
                const int64_t part = (n + int64_t(i)) / int64_t(spare.size());
                const int64_t added = std::min(part, int64_t(storage_[spare[i]].order.size()) - counts[spare[i]]);
                counts[spare[i]] += added;
                left -= added;
            }
            n = left;
        }
        return counts;
    }

    void check(const double* f, const double* prior) const {
        const int channels = model.channels;
        for (int64_t i = 0; i < batch_.n; ++i) {
            bool valid = true;
            double sum = 0;
            for (int c = 0; prior && c < channels; ++c) {
                const double value = prior[i * channels + c];
                valid = valid && value >= 0 && std::isfinite(value);
                sum += value;
            }
            const char* problem = nullptr;
            if (!std::isfinite(f[i])) problem = "The function is not finite";
            else if (!valid) problem = "The prior channel weights are negative or not finite";
            else if (prior && sum == 0 && f[i] != 0) problem = "All prior channel weights are zero, but not the function,";
            if (!problem) continue;
            std::ostringstream text;
            text << problem << " at x = [";
            for (int d = 0; d < model.flow.dims; ++d) text << (d ? ", " : "") << batch_.x[i * model.flow.dims + d];
            text << "]. The training can continue with other values for the same points.";
            throw std::runtime_error(text.str());
        }
    }

    // weight of the channel of every point
    std::vector<T> channel_weights(const Batch<T>& batch) const {
        const int channels = model.channels;
        std::vector<T> alpha(batch.n, T(1) / T(channels));
        if (model.weight_layers == 0) {
            for (int64_t i = 0; !batch.prior.empty() && i < batch.n; ++i)
                alpha[i] = batch.prior[i * channels + batch.channel[i]];
            return alpha;
        }
        const WeightNetwork<T> network(model);
        chunks(batch, [&](int64_t begin, int m, int64_t) {
            const auto b = weights_forward(network, batch, begin, m);
            const T* all = b.h[model.weight_layers];
            for (int k = 0; k < m; ++k) alpha[begin + k] = all[batch.channel[begin + k] * network.STRIDE + k];
        });
        return alpha;
    }
    auto weights_forward(const WeightNetwork<T>& network, const Batch<T>& batch, int64_t begin, int m) const {
        const T* prior = batch.prior.empty() ? nullptr : &batch.prior[begin * model.channels];
        return network.forward(m, &batch.y[begin * network.units(0)], prior);
    }
    // calls func(begin, m, part) for chunks of m points. The points are split up into one part per thread,
    // and the chunks of a part are evaluated one after another
    template <class Func> int64_t chunks(const Batch<T>& batch, const Func& func) const {
        const int64_t n_chunks = (batch.n + CHUNK - 1) / CHUNK;
        const int64_t parts = std::max<int64_t>(1, std::min<int64_t>(model.flow.threads, batch.n / MIN_PART));
        parallel(model.flow.threads, parts, Pool::run, [&](int64_t part) {
            for (int64_t i = part * n_chunks / parts; i < (part + 1) * n_chunks / parts; ++i)
                func(i * CHUNK, int(std::min<int64_t>(CHUNK, batch.n - i * CHUNK)), part);
        });
        return parts;
    }

    void add_to_history(const std::vector<T>& alpha) {
        const int channels = model.channels;
        History::Step step{std::vector<double>(channels), std::vector<double>(channels), std::vector<double>(channels)};
        for (int c = 0; c < channels; ++c) {
            const int64_t begin = batch_.offsets[c], end = batch_.offsets[c + 1];
            if (begin == end) continue;
            double sum = 0, squares = 0;
            for (int64_t i = begin; i < end; ++i) sum += double(alpha[i]) * batch_.value[i];
            const double mean = sum / double(end - begin);
            for (int64_t i = begin; i < end; ++i) {
                const double difference = double(alpha[i]) * batch_.value[i] - mean;
                squares += difference * difference;
            }
            step.count[c] = double(end - begin);
            step.mean[c] = mean;
            step.variance[c] = squares / double(end - begin);
        }
        history.add(std::move(step));
    }

    // Loss and its gradients for log(q) and the channel weights alpha, where ratio is the density of the
    // flow divided by the one that was used to sample the points. The function is normalized first, so its
    // units do not matter
    double loss(
        const Batch<T>& b, const std::vector<T>& alpha, const std::vector<double>& ratio, std::vector<T>& grad_log_q,
        std::vector<T>& grad_alpha
    ) const {
        const double eps = std::numeric_limits<T>::epsilon();
        std::vector<double> norm(model.channels), w(b.n); // w = alpha f / q_sample
        for (int64_t i = 0; i < b.n; ++i) {
            w[i] = double(alpha[i]) * b.value[i];
            norm[b.channel[i]] += std::abs(w[i]);
        }
        double total = 0;
        for (int c = 0; c < model.channels; ++c) {
            const int64_t n = b.offsets[c + 1] - b.offsets[c];
            if (n > 0) total += norm[c] /= double(n);
        }
        if (!(total > 0)) return std::numeric_limits<double>::quiet_NaN();
        grad_log_q.assign(b.n, T(0));
        grad_alpha.assign(b.n, T(0));

        double loss = 0;
        std::vector<double> factor(model.channels), shift(model.channels), mean(model.channels);
        for (int c = 0; c < model.channels; ++c) {
            const int64_t begin = b.offsets[c], end = b.offsets[c + 1];
            const double n = double(end - begin);
            if (norm[c] == 0) continue;
            if (!variance_loss_) {
                // KL divergence between |f| and q
                for (int64_t i = begin; i < end; ++i) {
                    const double weight = std::abs(w[i]) / norm[c];
                    const double log_f = std::log(weight * std::exp(b.log_q[i]) + eps);
                    loss += weight * (log_f - b.log_q[i] - std::log(ratio[i])) / n;
                    grad_log_q[i] = T(-weight / n);
                }
                continue;
            }
            // variance of f / q
            for (int64_t i = begin; i < end; ++i) mean[c] += (w[i] /= total) / n;
            double variance = 0;
            for (int64_t i = begin; i < end; ++i) {
                const double difference = w[i] / ratio[i] - mean[c];
                variance += difference * difference * ratio[i] / n;
                shift[c] -= 2 * difference * ratio[i] / n;
            }
            const double deviation = std::sqrt(variance + eps);
            loss += deviation;
            factor[c] = 1 / (deviation * n);
        }
        if (!variance_loss_) return loss;
        // the loss is the square of the sum of all standard deviations
        for (int64_t i = 0; i < b.n; ++i) {
            const int64_t c = b.channel[i];
            const double value = w[i] / ratio[i], difference = value - mean[c];
            grad_log_q[i] = T(loss * factor[c] * ratio[i] * difference * (difference - 2 * value));
            grad_alpha[i] = T(loss * factor[c] * (2 * difference + shift[c]) * b.value[i] / total);
        }
        return loss * loss;
    }

    // one step of the optimizer, see loss for the arguments
    double optimize(const Batch<T>& batch, const std::vector<T>& alpha, const std::vector<double>& ratio) {
        std::vector<T> grad_log_q, grad_alpha;
        const double value = loss(batch, alpha, ratio, grad_log_q, grad_alpha);
        if (std::isnan(value)) return value; // the function is zero for all points
        trained_ = true;
        from_flow_ = false;
        grid_.reset();
        const std::vector<T> zero(batch.x.size());
        flow_.inverse = false;
        run_flow<T>(
            flow_, batch.n, batch.x.data(), nullptr, nullptr, batch.offsets.data(), nullptr, nullptr, zero.data(),
            grad_log_q.data(), nullptr, nullptr
        );
        if (parameters_.size() > n_flow_) weight_gradients(batch, grad_alpha);
        adam();
        return value;
    }

    void weight_gradients(const Batch<T>& batch, const std::vector<T>& grad_alpha) {
        const WeightNetwork<T> network(model);
        const int arrays = 2 * model.weight_layers; // weights, and then biases
        // every part has its own gradients, which are added in a fixed order
        std::vector<std::vector<std::vector<T>>> grads(model.flow.threads);
        const int64_t parts = chunks(batch, [&](int64_t begin, int m, int64_t part) {
            if (grads[part].empty())
                for (int l = 0; l < arrays; ++l) grads[part].emplace_back(parameters_[n_flow_ + l].grad.size());
            std::vector<T*> pointers;
            for (auto& grad : grads[part]) pointers.push_back(grad.data());
            const auto b = weights_forward(network, batch, begin, m);
            network.backward(b, &batch.channel[begin], &grad_alpha[begin], pointers.data(), &pointers[arrays / 2]);
        });
        for (int l = 0; l < arrays; ++l) {
            std::vector<T>& sum = parameters_[n_flow_ + l].grad;
            std::copy(grads[0][l].begin(), grads[0][l].end(), sum.begin());
            for (int64_t part = 1; part < parts; ++part)
                for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += grads[part][l][i];
        }
    }

    // Adam [1412.6980] with the default parameters of PyTorch
    void adam() {
        ++step_;
        const double beta1 = 0.9, beta2 = 0.999;
        const T size = T(learning_rate / (1 - std::pow(beta1, double(step_))));
        const T norm = T(1 / std::sqrt(1 - std::pow(beta2, double(step_))));
        const std::size_t block = 1 << 14;
        std::vector<std::pair<Parameter*, std::size_t>> tasks;
        for (Parameter& p : parameters_)
            for (std::size_t begin = 0; begin < p.grad.size(); begin += block) tasks.push_back({&p, begin});
        parallel(model.flow.threads, int64_t(tasks.size()), Pool::run, [&](int64_t i) {
            Parameter& p = *tasks[i].first;
            const std::size_t begin = tasks[i].second, n = std::min(block, p.grad.size() - begin);
            adam_step(
                n, p.grad.data() + begin, size, norm, p.value->data() + begin, p.mean.data() + begin,
                p.square.data() + begin
            );
        });
    }

    MadnisFlow flow_;
    std::unique_ptr<VegasGrid> grid_; // after the first adaptation, until the training of the flow starts
    std::vector<double> grid_r_; // random numbers for the sampled points
    int vegas_bins_ = 0;
    double vegas_damping_ = 0;
    bool trained_;
    Random random_;
    Pool pool_;
    bool variance_loss_;
    std::vector<int> used_; // channels that are used
    std::vector<Parameter> parameters_; // weights and biases of the flow, and then of the channel weights
    std::size_t n_flow_;
    std::vector<T*> grads_;
    int64_t step_ = 0;
    Batch<T> batch_;
    bool waiting_ = false; // for the values of the function
    bool from_flow_ = false; // the sampled points have the density of the current flow
    std::vector<Storage<T>> storage_;
    int64_t capacity_;
    bool stored_ = false, has_prior_ = false;
};

madnis_trainer* new_trainer(const char* path, int dims, int channels, const char* text) {
    Options options(text);
    Random random(uint64_t(options.integer("seed", 0, 0, int64_t(1) << 53)));
    Model model = path ? Model(path) : new_model(dims, channels, options, random);
    model.flow.threads = int32_t(options.integer("threads", 1, 1, 1 << 16));
    if (model.flow.dims_c > 0) throw std::runtime_error("Flows with a condition cannot be trained");
    if (model.flow.channels != model.channels) throw std::runtime_error("Flows with channel groups cannot be trained");
    const bool twice = options.choice("precision", {"single", "double"}) == 1;
    std::unique_ptr<madnis_trainer> trainer;
    if (twice) trainer.reset(new Training<double>(std::move(model), random, options, path));
    else trainer.reset(new Training<float>(std::move(model), random, options, path));
    options.finish(path);
    return trainer.release();
}

} // namespace
} // namespace madnis

extern "C" {

int madnis_trainer_create(int dims, int channels, const char* options, madnis_trainer** trainer) {
    *trainer = nullptr;
    return guard([&] { *trainer = madnis::new_trainer(nullptr, dims, channels, options); });
}
int madnis_trainer_load(const char* path, const char* options, madnis_trainer** trainer) {
    *trainer = nullptr;
    return guard([&] { *trainer = madnis::new_trainer(path, 0, 0, options); });
}
void madnis_trainer_free(madnis_trainer* trainer) { delete trainer; }
int madnis_trainer_dims(const madnis_trainer* trainer) { return trainer->model.flow.dims; }
int madnis_trainer_channels(const madnis_trainer* trainer) { return trainer->model.channels; }
int madnis_trainer_weight_dims(const madnis_trainer* trainer) {
    return trainer->model.weight_layers > 0 ? int(trainer->model.weight_units[0]) : 0;
}
void madnis_trainer_set_learning_rate(madnis_trainer* trainer, double rate) { trainer->learning_rate = rate; }
int madnis_trainer_sample(madnis_trainer* trainer, int64_t n, double* x, int64_t* channel) {
    return guard([&] {
        if (!channel && trainer->model.channels > 1) throw std::runtime_error("The array for the channels is missing");
        trainer->sample(n, x, channel);
    });
}
int madnis_trainer_adapt_grid(
    madnis_trainer* trainer, int64_t n, const double* f, const double* y, const double* prior
) {
    return guard([&] { trainer->adapt_grid(n, f, y, prior); });
}
int madnis_trainer_train(
    madnis_trainer* trainer, int64_t n, const double* f, const double* y, const double* prior, double* loss
) {
    return guard([&] {
        const double value = trainer->train(n, f, y, prior);
        if (loss) *loss = value;
    });
}
int madnis_trainer_replay(madnis_trainer* trainer, int64_t n, double* loss) {
    return guard([&] {
        const double value = trainer->replay(n);
        if (loss) *loss = value;
    });
}
int madnis_trainer_integral(const madnis_trainer* trainer, double* integral, double* error) {
    return guard([&] {
        if (trainer->history.steps.empty())
            throw std::runtime_error("The integral is only known after a training step");
        std::tie(*integral, *error) = trainer->history.integral();
    });
}
int madnis_trainer_sampler(const madnis_trainer* trainer, madnis_sampler** sampler) {
    *sampler = nullptr;
    return guard([&] { *sampler = new madnis_sampler(trainer->result()); });
}
int madnis_trainer_save(const madnis_trainer* trainer, const char* path) {
    return guard([&] { trainer->result().save(path); });
}

} // extern "C"
