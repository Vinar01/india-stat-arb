#include "pair_screen.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace statarb {

PriceMatrix::PriceMatrix(std::vector<double> data, std::size_t n_obs, std::size_t n_series)
    : data_(std::move(data)), n_obs_(n_obs), n_series_(n_series) {
    if (data_.size() != n_obs * n_series) {
        throw std::invalid_argument("PriceMatrix: data size does not match dimensions");
    }
}

double pair_distance(const double* a, const double* b, std::size_t n) {
    // Normalise both paths to start at zero, then accumulate squared deviations.
    // Normalising inside the loop avoids materialising two temporary vectors per
    // pair, which at 125k pairs dominates allocation cost.
    const double a0 = a[0];
    const double b0 = b[0];
    double total = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
        const double diff = (a[t] - a0) - (b[t] - b0);
        total += diff * diff;
    }
    return total;
}

double ols_slope(const double* y, const double* x, std::size_t n) {
    double sum_x = 0.0, sum_y = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
        sum_x += x[t];
        sum_y += y[t];
    }
    const double mean_x = sum_x / static_cast<double>(n);
    const double mean_y = sum_y / static_cast<double>(n);

    double covariance = 0.0, variance = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
        const double dx = x[t] - mean_x;
        covariance += dx * (y[t] - mean_y);
        variance += dx * dx;
    }
    return variance > 0.0 ? covariance / variance : 0.0;
}

double dickey_fuller_stat(const std::vector<double>& residual) {
    // Regress r_t on r_{t-1} with intercept; report (b - 1) / se(b).
    const std::size_t n = residual.size();
    if (n < 30) return 0.0;

    const std::size_t m = n - 1;
    double sum_x = 0.0, sum_y = 0.0;
    for (std::size_t t = 0; t < m; ++t) {
        sum_x += residual[t];
        sum_y += residual[t + 1];
    }
    const double mean_x = sum_x / static_cast<double>(m);
    const double mean_y = sum_y / static_cast<double>(m);

    double covariance = 0.0, variance = 0.0;
    for (std::size_t t = 0; t < m; ++t) {
        const double dx = residual[t] - mean_x;
        covariance += dx * (residual[t + 1] - mean_y);
        variance += dx * dx;
    }
    if (variance <= 0.0) return 0.0;

    const double b = covariance / variance;
    const double a = mean_y - b * mean_x;

    double sse = 0.0;
    for (std::size_t t = 0; t < m; ++t) {
        const double e = residual[t + 1] - (a + b * residual[t]);
        sse += e * e;
    }

    const double sigma2 = sse / static_cast<double>(m > 2 ? m - 2 : 1);
    const double se = std::sqrt(sigma2 / variance);
    return se > 0.0 ? (b - 1.0) / se : 0.0;
}

namespace {

// Splits [0, total) across `n_threads` workers, invoking `body(index)`.
template <typename Body>
void parallel_for(std::size_t total, unsigned n_threads, Body body) {
    if (n_threads == 0) {
        n_threads = std::max(1u, std::thread::hardware_concurrency());
    }
    n_threads = static_cast<unsigned>(std::min<std::size_t>(n_threads, std::max<std::size_t>(total, 1)));

    if (n_threads <= 1 || total == 0) {
        for (std::size_t i = 0; i < total; ++i) body(i);
        return;
    }

    // Atomic cursor rather than a static split: the ADF stage has uneven cost
    // per pair, so dynamic claiming keeps every core busy to the end.
    std::atomic<std::size_t> cursor{0};
    std::vector<std::thread> workers;
    workers.reserve(n_threads);

    for (unsigned w = 0; w < n_threads; ++w) {
        workers.emplace_back([&]() {
            for (;;) {
                const std::size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                if (i >= total) return;
                body(i);
            }
        });
    }
    for (auto& worker : workers) worker.join();
}

}  // namespace

std::vector<PairScore> screen_by_distance(const PriceMatrix& prices,
                                          std::size_t top_n,
                                          unsigned n_threads) {
    const std::size_t n_series = prices.n_series();
    const std::size_t n_obs = prices.n_obs();
    if (n_series < 2 || n_obs < 2) return {};

    // One row of results per outer index, so workers never share a container.
    std::vector<std::vector<PairScore>> per_row(n_series);

    parallel_for(n_series, n_threads, [&](std::size_t i) {
        std::vector<PairScore> row;
        row.reserve(n_series > i ? n_series - i : 0);
        const double* a = prices.column(i);
        for (std::size_t j = i + 1; j < n_series; ++j) {
            const double d = pair_distance(a, prices.column(j), n_obs);
            if (std::isfinite(d)) {
                row.push_back(PairScore{i, j, d, 0.0, 0.0});
            }
        }
        per_row[i] = std::move(row);
    });

    std::vector<PairScore> all;
    std::size_t total = 0;
    for (const auto& row : per_row) total += row.size();
    all.reserve(total);
    for (auto& row : per_row) {
        all.insert(all.end(), row.begin(), row.end());
        row.clear();
        row.shrink_to_fit();
    }

    if (top_n > 0 && all.size() > top_n) {
        std::nth_element(all.begin(), all.begin() + static_cast<long>(top_n), all.end(),
                         [](const PairScore& l, const PairScore& r) {
                             return l.distance < r.distance;
                         });
        all.resize(top_n);
    }
    std::sort(all.begin(), all.end(), [](const PairScore& l, const PairScore& r) {
        return l.distance < r.distance;
    });

    return all;
}

void compute_adf_statistics(const PriceMatrix& prices,
                            std::vector<PairScore>& candidates,
                            unsigned n_threads) {
    const std::size_t n_obs = prices.n_obs();

    parallel_for(candidates.size(), n_threads, [&](std::size_t k) {
        PairScore& pair = candidates[k];
        const double* y = prices.column(pair.i);
        const double* x = prices.column(pair.j);

        const double beta = ols_slope(y, x, n_obs);

        double sum_residual = 0.0;
        std::vector<double> residual(n_obs);
        for (std::size_t t = 0; t < n_obs; ++t) {
            residual[t] = y[t] - beta * x[t];
            sum_residual += residual[t];
        }
        const double mean = sum_residual / static_cast<double>(n_obs);
        for (auto& value : residual) value -= mean;

        pair.hedge_ratio = beta;
        pair.adf_stat = dickey_fuller_stat(residual);
    });
}

}  // namespace statarb
