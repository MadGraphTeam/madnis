// Trains a flow with three channels and saves it for the other example. usage: train_cpp FILE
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
    const int64_t n = 1024;
    madnis::Trainer trainer(4, 3, "learning_rate=1e-3 threads=2");
    std::vector<double> x(n * trainer.dims()), f(n);
    std::vector<int64_t> channel(n);
    for (int step = 0; step < 300; ++step) {
        trainer.sample(n, x.data(), channel.data());
        for (int64_t i = 0; i < n; ++i) f[i] = function(&x[i * trainer.dims()]);
        if (step < 5) { // fast start with a VEGAS grid
            trainer.adapt_grid(n, f.data());
            continue;
        }
        const double loss = trainer.train(n, f.data());
        if (step % 50 == 0) std::printf("step %d, loss %f\n", step, loss);
    }
    const auto result = trainer.integral();
    std::printf("integral %.8f +- %.8f\n", result.first, result.second);
    trainer.save(argv[1]);
}
