// Integrates a function with a trained flow. usage: example_cpp FILE
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "madnis.h"

double function(const double* x) {
    double sum = 0;
    for (int j = 0; j < 4; ++j) sum += (x[j] - 0.4) * (x[j] - 0.4);
    return std::exp(-10 * sum) * (1 + x[0]);
}

int main(int, char** argv) {
    const int64_t n = 1000000;
    const madnis::Sampler sampler(argv[1]);
    const int dims = sampler.dims(), channels = sampler.channels();
    std::mt19937_64 generator(1);
    std::uniform_real_distribution<double> uniform;

    // evenly spaced numbers fix the number of samples per channel, which gives the smallest error
    std::vector<double> u(n), r(n * dims), x(n * dims), prob(n), alpha(n * channels);
    std::vector<int64_t> channel(n);
    const double shift = uniform(generator);
    for (int64_t i = 0; i < n; ++i) u[i] = (i + shift) / n;
    for (double& value : r) value = uniform(generator);
    sampler.select_channels(n, u.data(), channel.data());
    sampler.sample(n, r.data(), channel.data(), x.data(), prob.data());
    sampler.channel_weights(n, x.data(), alpha.data());

    // the integral is the sum of the integrals of all channels
    std::vector<double> count(channels), sum(channels), sum_squares(channels);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t c = channel[i];
        const double weight = alpha[i * channels + c] * function(&x[i * dims]) / prob[i];
        count[c] += 1;
        sum[c] += weight;
        sum_squares[c] += weight * weight;
    }
    double integral = 0, variance = 0;
    for (int c = 0; c < channels; ++c) {
        if (count[c] < 2) continue;
        const double mean = sum[c] / count[c];
        integral += mean;
        variance += (sum_squares[c] / count[c] - mean * mean) / count[c];
    }
    std::printf("integral %.8f +- %.8f\n", integral, std::sqrt(variance));
}
