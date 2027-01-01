/*
Interface to sample from a trained MadNIS flow without python.

The file is written with Integrator.export or Flow.export in python. The library has no dependencies.
Arrays are stored sample by sample, i.e. x[i * dims + j] is component j of sample i, which is x(j, i)
in Fortran. Channels are counted from zero. All functions that return an int return zero on success,
and madnis_error describes what went wrong otherwise. Except for madnis_set_threads, a sampler is never
changed, so that it can be used by several threads at the same time.

For one channel, the integral of f is the mean of f(x) / prob. For several channels i with the channel
weights alpha_i(x), it is the mean of alpha_i(x) f(x) / (prob * P_i), where P_i is the probability to
select the channel, see madnis_channel_probs.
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

#ifdef __cplusplus
}

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace madnis {

/* The same for C++. Errors are exceptions, and the sampler is freed automatically */
class Sampler {
public:
    explicit Sampler(const std::string& path, int threads = 1) {
        madnis_sampler* sampler = nullptr;
        check(madnis_load(path.c_str(), &sampler));
        sampler_.reset(sampler);
        madnis_set_threads(sampler, threads);
    }
    int dims() const { return madnis_dims(get()); }
    int condition_dims() const { return madnis_condition_dims(get()); }
    int channels() const { return madnis_channels(get()); }
    int weight_dims() const { return madnis_weight_dims(get()); }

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
    static void check(int error) {
        if (error) throw std::runtime_error(madnis_error());
    }
    std::unique_ptr<madnis_sampler, Free> sampler_;
};

} // namespace madnis
#endif
#endif
