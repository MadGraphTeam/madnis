// Integrates a function with a flow from a file. usage: example_cpp FILE
#include <cmath>
#include <cstdio>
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
    const int dims = sampler.dims();
    std::vector<double> x(n * dims), weight(n), value(n);
    std::vector<int64_t> channel(n);

    const uint64_t seed = 1; // another one for every call
    sampler.generate(n, seed, x.data(), channel.data(), weight.data());
    for (int64_t i = 0; i < n; ++i) value[i] = weight[i] * function(&x[i * dims]);
    const auto result = madnis::integral(n, channel.data(), value.data());
    std::printf("integral %.8f +- %.8f\n", result.first, result.second);
}
