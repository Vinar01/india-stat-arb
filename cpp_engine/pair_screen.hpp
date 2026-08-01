// Multithreaded pairwise screening for cointegration candidates.
//
// The walk-forward loop re-screens every pair in the universe on every
// reselection date. At 500 names that is ~125,000 pairs, and each pair needs a
// distance computation over a 252-day window plus, for survivors, an
// Augmented Dickey-Fuller regression. The distance stage is a dense O(n^2 T)
// kernel and the ADF stage is embarrassingly parallel, which is what makes a
// native implementation worthwhile here rather than decorative.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace statarb {

struct PairScore {
    std::size_t i;
    std::size_t j;
    double distance;     // sum of squared deviations between normalised log paths
    double adf_stat;     // Dickey-Fuller statistic on the cointegrating residual
    double hedge_ratio;  // OLS slope of series i on series j
};

// Column-major panel of log prices: n_obs rows by n_series columns.
class PriceMatrix {
public:
    PriceMatrix(std::vector<double> data, std::size_t n_obs, std::size_t n_series);

    double at(std::size_t t, std::size_t series) const {
        return data_[series * n_obs_ + t];
    }
    const double* column(std::size_t series) const {
        return data_.data() + series * n_obs_;
    }

    std::size_t n_obs() const { return n_obs_; }
    std::size_t n_series() const { return n_series_; }

private:
    std::vector<double> data_;
    std::size_t n_obs_;
    std::size_t n_series_;
};

// Stage 1: rank every pair by normalised-path distance, keeping the closest
// `top_n`. Uses `n_threads` worker threads (0 selects hardware concurrency).
std::vector<PairScore> screen_by_distance(const PriceMatrix& prices,
                                          std::size_t top_n,
                                          unsigned n_threads = 0);

// Stage 2: compute the Dickey-Fuller statistic and hedge ratio for each
// candidate, in parallel. Mutates the `adf_stat` and `hedge_ratio` fields.
void compute_adf_statistics(const PriceMatrix& prices,
                            std::vector<PairScore>& candidates,
                            unsigned n_threads = 0);

// Single-pair primitives, exposed for testing against the Python reference.
double pair_distance(const double* a, const double* b, std::size_t n);
double ols_slope(const double* y, const double* x, std::size_t n);
double dickey_fuller_stat(const std::vector<double>& residual);

}  // namespace statarb
