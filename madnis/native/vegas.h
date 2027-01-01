// VEGAS grids for the start of the training in trainer.h. They do the same as vegas_grid.py and
// Flow.init_with_grid in python.

#include <limits>

namespace madnis {

// Adaptive grid for every channel and dimension, with the same probability in every bin
struct VegasGrid {
    int dims, bins;
    std::vector<double> edges; // shape (channels, dims, bins + 1)

    VegasGrid(int channels, int n_dims, int n_bins) : dims(n_dims), bins(n_bins) {
        for (int i = 0; i < channels * dims; ++i)
            for (int b = 0; b <= bins; ++b) edges.push_back(double(b) / bins);
    }
    const double* get(int64_t channel, int dim) const { return &edges[(channel * dims + dim) * (bins + 1)]; }
    int bin(double r) const { return std::min(int(r * bins), bins - 1); }

    // maps the random numbers r to a point x, and returns the density at this point
    double sample(int64_t channel, const double* r, double* x) const {
        double jacobian = 1;
        for (int d = 0; d < dims; ++d) {
            const double* grid = get(channel, d);
            const int b = bin(r[d]);
            const double width = grid[b + 1] - grid[b];
            x[d] = grid[b] + (r[d] * bins - b) * width;
            jacobian *= width * bins;
        }
        return 1 / jacobian;
    }

    // Adapts the grid of a channel to n points with the given weights. Large values of damping lead to a
    // faster adaptation
    void adapt(int64_t channel, int64_t n, const double* r, const double* weights, double damping) {
        const double tiny = 1e-257; // same as in the vegas package
        double max = 0;
        for (int64_t i = 0; i < n; ++i) max = std::max(max, std::abs(weights[i]));
        if (bins == 1 || damping == 0 || max == 0) return;
        for (int d = 0; d < dims; ++d) {
            std::vector<double> sum(bins), count(bins, tiny), smooth(bins), cumulative(bins);
            for (int64_t i = 0; i < n; ++i) {
                const int b = bin(r[i * dims + d]);
                sum[b] += (weights[i] / max) * (weights[i] / max);
                count[b] += 1;
            }
            for (int b = 0; b < bins; ++b) sum[b] /= count[b];
            for (int b = 0; b < bins; ++b)
                smooth[b] = (6 * sum[b] + sum[std::max(b - 1, 0)] + sum[std::min(b + 1, bins - 1)]) / 8;
            const double norm = std::accumulate(smooth.begin(), smooth.end(), 0.0);
            for (double& value : smooth) {
                value = value / norm + tiny;
                if (value <= 0.99999999) value = std::pow(-(1 - value) / std::log(value), damping);
            }
            std::partial_sum(smooth.begin(), smooth.end(), cumulative.begin());

            // the new bins contain the same amount of the smoothed values
            double* grid = &edges[(channel * dims + d) * (bins + 1)];
            const std::vector<double> old(grid, grid + bins + 1);
            for (int i = 1; i < bins; ++i) {
                const double target = cumulative[bins - 1] / bins * i;
                const auto found = std::lower_bound(cumulative.begin(), cumulative.end(), target);
                const int b = std::min(int(found - cumulative.begin()), bins - 1);
                grid[i] = old[b + 1] - (cumulative[b] - target) / smooth[b] * (old[b + 1] - old[b]);
            }
        }
    }
};

// spline parameters before the normalization for a grid with n bins
inline std::vector<double> grid_to_spline(const MadnisFlow& flow, const double* grid, int n) {
    const int bins = flow.bins;
    // inverts the softmax function with a minimal value
    auto logarithms = [bins](const std::vector<double>& values, double min) {
        std::vector<double> result;
        for (double value : values) result.push_back(std::log(std::max(value - min, 1e-3 * min) / (1 - bins * min)));
        const double mean = std::accumulate(result.begin(), result.end(), 0.0) / bins;
        for (double& value : result) value -= mean;
        return result;
    };

    if (flow.spline == 2) {
        // the heights of affine splines are the probabilities of their bins
        std::vector<double> heights;
        double last = 0;
        for (int b = 1; b <= bins; ++b) {
            const double edge = double(b) / bins;
            const int i = std::min(std::max(int(std::upper_bound(grid, grid + n + 1, edge) - grid) - 1, 0), n - 1);
            const double sum = b < bins ? (i + (edge - grid[i]) / (grid[i + 1] - grid[i])) / n : 1;
            heights.push_back(sum - last);
            last = sum;
        }
        return logarithms(heights, flow.min_height);
    }

    // bin reduction algorithm from [2311.01548]: merge the neighboring bins with the most similar density
    std::vector<double> w, h(n, 1.0 / n), d;
    for (int b = 0; b < n; ++b) w.push_back(grid[b + 1] - grid[b]);
    for (int b = 0; b <= n; ++b) d.push_back(0.5 * n * (w[std::max(b - 1, 0)] + w[std::min(b, n - 1)]));
    while (int(w.size()) > bins) {
        int best[2] = {-1, -1}; // of the pairs of small bins, and of all pairs
        double smallest[2] = {};
        for (int b = 0; b + 1 < int(w.size()); ++b) {
            const double difference = std::abs(w[b + 1] / h[b + 1] - w[b] / h[b]);
            const bool large = w[b] + w[b + 1] >= 2.0 / bins || h[b] + h[b + 1] >= 2.0 / bins;
            for (int i = large; i < 2; ++i)
                if (best[i] < 0 || difference < smallest[i]) {
                    best[i] = b;
                    smallest[i] = difference;
                }
        }
        const int b = best[0] < 0 ? best[1] : best[0];
        w[b + 1] += w[b];
        h[b + 1] += h[b];
        w.erase(w.begin() + b);
        h.erase(h.begin() + b);
        d.erase(d.begin() + b + 1);
    }

    std::vector<double> result = logarithms(w, flow.min_width);
    if (flow.spline == 1) {
        // the density at an edge is the geometric mean of the densities in the bins next to it
        for (int b = 0; b <= bins; ++b) {
            const int left = std::max(b - 1, 0), right = std::min(b, bins - 1);
            const double density = std::sqrt(h[left] / w[left] * (h[right] / w[right]));
            result.push_back(std::log(std::max(density - flow.min_height, 1e-3 * flow.min_height)));
        }
        return result;
    }
    const auto heights = logarithms(h, flow.min_height);
    result.insert(result.end(), heights.begin(), heights.end());
    for (double value : d) {
        // inverts the softplus function
        const double y = (flow.min_derivative + std::log(2.0)) / value - flow.min_derivative;
        result.push_back(y > 20 ? y : std::log(std::max(std::expm1(y), flow.min_derivative * 1e-5)));
    }
    return result;
}

} // namespace madnis
