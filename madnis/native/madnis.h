/*
Interface to train MadNIS flows and to sample from them without python.

The library has no dependencies. Arrays are stored sample by sample, i.e. x[i * dims + j] is component j of
sample i, which is x(j, i) in Fortran. Channels are counted from zero. All functions that return an int
return zero on success, and madnis_error describes what went wrong otherwise.

The flow of a sampler comes from a trainer, or from a file that was written by a trainer or with
Integrator.export or Flow.export in python. Except for madnis_set_threads, a sampler is never changed, so
that it can be used by several threads at the same time.

The simplest way to compute an integral is madnis_generate. To use own random numbers, conditions or
channel-dependent mappings, use madnis_sample and madnis_channel_weights. For one channel, the integral of f
is then the mean of f(x) / prob. For several channels i with the channel weights alpha_i(x), it is the mean
of alpha_i(x) f(x) / (prob * P_i), where P_i is the probability to select the channel, see
madnis_channel_probs.
*/
#ifndef MADNIS_H
#define MADNIS_H

#include <stdint.h>

#if defined(__GNUC__)
#define MADNIS_API __attribute__((visibility("default")))
#else
#define MADNIS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct madnis_sampler madnis_sampler;

MADNIS_API int madnis_load(const char* path, madnis_sampler** sampler);
MADNIS_API void madnis_free(madnis_sampler* sampler);
/* description of the last error in this thread */
MADNIS_API const char* madnis_error(void);
/* number of threads used by every call, 1 by default */
MADNIS_API void madnis_set_threads(madnis_sampler* sampler, int threads);

MADNIS_API int madnis_dims(const madnis_sampler* sampler);       /* dimension of x */
MADNIS_API int madnis_condition_dims(const madnis_sampler* sampler); /* dimension of the condition c, or 0 */
MADNIS_API int madnis_channels(const madnis_sampler* sampler);   /* number of channels */
MADNIS_API int madnis_weight_dims(const madnis_sampler* sampler); /* input dimension of the channel weights, or 0 */

/*
Generates n points together with their weights, such that the integral of f is the mean of weight * f(x). The
number of points of every channel is proportional to its probability, and the points are sorted by channel, so
always use all of them. The same seed gives the same points.
  x        shape (n, dims)
  channel  channel of every point, shape (n), or NULL if it is not needed
  weight   shape (n)
*/
MADNIS_API int madnis_generate(const madnis_sampler* sampler, int64_t n, uint64_t seed, double* x, int64_t* channel,
                               double* weight);
/* Integral and its error for the points from madnis_generate, where value = weight * f(x). Without the channels
   (NULL), the error is too large for a flow with several channels */
MADNIS_API int madnis_integral(int64_t n, const int64_t* channel, const double* value, double* integral, double* error);

/* probabilities to select the channels, from the variances during the training, shape (channels) */
MADNIS_API void madnis_channel_probs(const madnis_sampler* sampler, double* probs);
/* selects n channels with these probabilities for uniform random numbers r */
MADNIS_API int madnis_select_channels(const madnis_sampler* sampler, int64_t n, const double* r, int64_t* channel);

/*
Maps uniform random numbers r to samples x, and the other way around. The functions with the suffix
_f32 compute everything in single precision, which is about two times faster.
  r, x     shape (n, dims)
  channel  channel of every sample, shape (n), or NULL if there is only one channel
  c        condition, shape (n, condition_dims), or NULL
  prob     probability density of x for the given channel, shape (n)
*/
MADNIS_API int madnis_sample(const madnis_sampler* sampler, int64_t n, const double* r, const int64_t* channel,
                             const double* c, double* x, double* prob);
MADNIS_API int madnis_sample_f32(const madnis_sampler* sampler, int64_t n, const float* r, const int64_t* channel,
                                 const float* c, float* x, float* prob);
MADNIS_API int madnis_prob(const madnis_sampler* sampler, int64_t n, const double* x, const int64_t* channel,
                           const double* c, double* r, double* prob);
MADNIS_API int madnis_prob_f32(const madnis_sampler* sampler, int64_t n, const float* x, const int64_t* channel,
                               const float* c, float* r, float* prob);

/*
Normalized channel weights.
  y      input of the channel weight network, shape (n, weight_dims)
  prior  prior channel weights, shape (n, channels), or NULL
  alpha  channel weights, shape (n, channels)
*/
MADNIS_API int madnis_channel_weights(const madnis_sampler* sampler, int64_t n, const double* y, const double* prior,
                                      double* alpha);
MADNIS_API int madnis_channel_weights_f32(const madnis_sampler* sampler, int64_t n, const float* y, const float* prior,
                                          float* alpha);

/*
Training of a flow. The program asks for points, evaluates its function f(x) and returns the values:
  madnis_trainer* trainer;
  madnis_trainer_create(dims, channels, "units=64", &trainer);
  for (int step = 0; step < 1000; ++step) {
      madnis_trainer_sample(trainer, n, x, channel);
      ... compute f ...
      madnis_trainer_train(trainer, n, f, NULL, NULL, NULL);
  }
  madnis_trainer_save(trainer, "flow.madnis");
In contrast to a sampler, a trainer can only be used by one thread at a time.

The options are a list like "units=64 learning_rate=3e-4", or NULL:
  learning_rate  of the Adam optimizer, 1e-3 by default
  threads        1 by default
  seed           for the initial flow and the points, 0 by default
  precision      single (default) or double, used inside of the library
  loss           kl (default for one channel) or variance (default for several channels). The channel
                 weights are only trained with variance
  buffer         number of points per channel that are stored for madnis_trainer_replay, 0 by default
  history        number of training steps used for the integral and the channel probabilities, 20 by default
and for a new flow, with the same default values as in python:
  units, layers  size of the subnets, 32 and 3
  bins           number of spline bins, 10
  spline         rqs, quadratic or affine
  weight_dims    input dimension of the channel weights, by default the dimension of x. 0 for channel
                 weights that are not trained
  weight_units, weight_layers  size of the channel weight network, 32 and 3
  vegas_bins, vegas_damping    bins per dimension and damping for madnis_trainer_adapt_grid, 64 and 0.7
*/
typedef struct madnis_trainer madnis_trainer;

/* a new flow, or one from a file to continue its training. The state of the optimizer is not in the file */
MADNIS_API int madnis_trainer_create(int dims, int channels, const char* options, madnis_trainer** trainer);
MADNIS_API int madnis_trainer_load(const char* path, const char* options, madnis_trainer** trainer);
MADNIS_API void madnis_trainer_free(madnis_trainer* trainer);
MADNIS_API int madnis_trainer_dims(const madnis_trainer* trainer);
MADNIS_API int madnis_trainer_channels(const madnis_trainer* trainer);
MADNIS_API int madnis_trainer_weight_dims(const madnis_trainer* trainer);
MADNIS_API void madnis_trainer_set_learning_rate(madnis_trainer* trainer, double learning_rate);

/*
Samples the points for the next training step, with the same number of points in every channel.
  x        shape (n, dims)
  channel  channel of every point, shape (n), or NULL if it is not needed, because f does not depend on it
*/
MADNIS_API int madnis_trainer_sample(madnis_trainer* trainer, int64_t n, double* x, int64_t* channel);
/*
Does one training step for these points.
  f      values of the function without the channel weights, shape (n). They can be zero, for example
         because of cuts, but not infinite or NaN
  y      input of the channel weights, shape (n, weight_dims), or NULL if it is x
  prior  prior channel weights, shape (n, channels), or NULL
  loss   value of the loss, or NULL if it is not needed. It is NaN if f is zero for all points
*/
MADNIS_API int madnis_trainer_train(madnis_trainer* trainer, int64_t n, const double* f, const double* y,
                                    const double* prior, double* loss);
/*
Adapts a VEGAS grid to these points and initializes the flow with it, which needs much less points than the
training. This can only be done for a new flow, in the first steps instead of madnis_trainer_train. The
points for the next step are then sampled with the grid. The arguments are the same.
*/
MADNIS_API int madnis_trainer_adapt_grid(madnis_trainer* trainer, int64_t n, const double* f, const double* y,
                                         const double* prior);
/* Does one training step for n stored points of former steps, which saves evaluations of an expensive f */
MADNIS_API int madnis_trainer_replay(madnis_trainer* trainer, int64_t n, double* loss);
/* Integral of f and its error from the last training steps, to follow the training. Use a sampler for the
   final result */
MADNIS_API int madnis_trainer_integral(const madnis_trainer* trainer, double* integral, double* error);
/* creates a sampler with the current flow, which is independent of the trainer */
MADNIS_API int madnis_trainer_sampler(const madnis_trainer* trainer, madnis_sampler** sampler);
MADNIS_API int madnis_trainer_save(const madnis_trainer* trainer, const char* path);

#ifdef __cplusplus
}

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace madnis {

inline void check(int error) {
    if (error) throw std::runtime_error(madnis_error());
}

/* integral and its error for the points from Sampler::generate, where value = weight * f(x) */
inline std::pair<double, double> integral(int64_t n, const int64_t* channel, const double* value) {
    std::pair<double, double> result;
    check(madnis_integral(n, channel, value, &result.first, &result.second));
    return result;
}

/* The same for C++. Errors are exceptions, and the sampler is freed automatically */
class Sampler {
public:
    explicit Sampler(const std::string& path, int threads = 1) {
        madnis_sampler* sampler = nullptr;
        check(madnis_load(path.c_str(), &sampler));
        sampler_.reset(sampler);
        madnis_set_threads(sampler, threads);
    }
    // takes over a sampler of the C interface
    explicit Sampler(madnis_sampler* sampler) : sampler_(sampler) {}
    int dims() const { return madnis_dims(get()); }
    int condition_dims() const { return madnis_condition_dims(get()); }
    int channels() const { return madnis_channels(get()); }
    int weight_dims() const { return madnis_weight_dims(get()); }

    /* points with weights, such that the integral of f is the mean of weight * f(x) */
    void generate(int64_t n, uint64_t seed, double* x, int64_t* channel, double* weight) const {
        check(madnis_generate(get(), n, seed, x, channel, weight));
    }
    std::vector<double> channel_probs() const {
        std::vector<double> probs(channels());
        madnis_channel_probs(get(), probs.data());
        return probs;
    }
    void select_channels(int64_t n, const double* r, int64_t* channel) const {
        check(madnis_select_channels(get(), n, r, channel));
    }
    void sample(int64_t n, const double* r, const int64_t* channel, double* x, double* prob, const double* c = nullptr) const {
        check(madnis_sample(get(), n, r, channel, c, x, prob));
    }
    void sample(int64_t n, const float* r, const int64_t* channel, float* x, float* prob, const float* c = nullptr) const {
        check(madnis_sample_f32(get(), n, r, channel, c, x, prob));
    }
    void prob(int64_t n, const double* x, const int64_t* channel, double* r, double* prob, const double* c = nullptr) const {
        check(madnis_prob(get(), n, x, channel, c, r, prob));
    }
    void prob(int64_t n, const float* x, const int64_t* channel, float* r, float* prob, const float* c = nullptr) const {
        check(madnis_prob_f32(get(), n, x, channel, c, r, prob));
    }
    void channel_weights(int64_t n, const double* y, double* alpha, const double* prior = nullptr) const {
        check(madnis_channel_weights(get(), n, y, prior, alpha));
    }
    void channel_weights(int64_t n, const float* y, float* alpha, const float* prior = nullptr) const {
        check(madnis_channel_weights_f32(get(), n, y, prior, alpha));
    }
    const madnis_sampler* get() const { return sampler_.get(); }

private:
    struct Free {
        void operator()(madnis_sampler* sampler) const { madnis_free(sampler); }
    };
    std::unique_ptr<madnis_sampler, Free> sampler_;
};

/* Training of a flow, see madnis_trainer_create for the options */
class Trainer {
public:
    Trainer(int dims, int channels = 1, const std::string& options = "") {
        madnis_trainer* trainer = nullptr;
        check(madnis_trainer_create(dims, channels, options.c_str(), &trainer));
        trainer_.reset(trainer);
    }
    explicit Trainer(const std::string& path, const std::string& options = "") {
        madnis_trainer* trainer = nullptr;
        check(madnis_trainer_load(path.c_str(), options.c_str(), &trainer));
        trainer_.reset(trainer);
    }
    int dims() const { return madnis_trainer_dims(get()); }
    int channels() const { return madnis_trainer_channels(get()); }
    int weight_dims() const { return madnis_trainer_weight_dims(get()); }
    void set_learning_rate(double learning_rate) { madnis_trainer_set_learning_rate(get(), learning_rate); }

    void sample(int64_t n, double* x, int64_t* channel = nullptr) { check(madnis_trainer_sample(get(), n, x, channel)); }
    double train(int64_t n, const double* f, const double* y = nullptr, const double* prior = nullptr) {
        double loss;
        check(madnis_trainer_train(get(), n, f, y, prior, &loss));
        return loss;
    }
    void adapt_grid(int64_t n, const double* f, const double* y = nullptr, const double* prior = nullptr) {
        check(madnis_trainer_adapt_grid(get(), n, f, y, prior));
    }
    double replay(int64_t n) {
        double loss;
        check(madnis_trainer_replay(get(), n, &loss));
        return loss;
    }
    /* integral and error */
    std::pair<double, double> integral() const {
        std::pair<double, double> result;
        check(madnis_trainer_integral(get(), &result.first, &result.second));
        return result;
    }
    Sampler sampler() const {
        madnis_sampler* sampler = nullptr;
        check(madnis_trainer_sampler(get(), &sampler));
        return Sampler(sampler);
    }
    void save(const std::string& path) const { check(madnis_trainer_save(get(), path.c_str())); }
    madnis_trainer* get() const { return trainer_.get(); }

private:
    struct Free {
        void operator()(madnis_trainer* trainer) const { madnis_trainer_free(trainer); }
    };
    std::unique_ptr<madnis_trainer, Free> trainer_;
};

} // namespace madnis
#endif
#endif
