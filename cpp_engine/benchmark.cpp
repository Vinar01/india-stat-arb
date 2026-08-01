// Benchmark and correctness harness for the pair screening engine.
//
// Reads a CSV of log prices (rows = dates, columns = series), runs both stages,
// and reports wall-clock timings plus the top candidates. Output is CSV on
// stdout so the Python side can diff it against the reference implementation.
//
//   ./pair_screen_bench <log_prices.csv> <top_n> [n_threads]

#include "pair_screen.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Panel {
    std::vector<double> data;  // column-major
    std::size_t n_obs = 0;
    std::size_t n_series = 0;
    std::vector<std::string> names;
};

Panel read_csv(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);

    Panel panel;
    std::string line;

    if (!std::getline(file, line)) throw std::runtime_error("empty file");
    {
        std::stringstream header(line);
        std::string name;
        while (std::getline(header, name, ',')) panel.names.push_back(name);
    }
    panel.n_series = panel.names.size();

    std::vector<std::vector<double>> rows;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream stream(line);
        std::string cell;
        std::vector<double> row;
        row.reserve(panel.n_series);
        while (std::getline(stream, cell, ',')) row.push_back(std::stod(cell));
        if (row.size() == panel.n_series) rows.push_back(std::move(row));
    }

    panel.n_obs = rows.size();
    panel.data.resize(panel.n_obs * panel.n_series);
    for (std::size_t t = 0; t < panel.n_obs; ++t) {
        for (std::size_t s = 0; s < panel.n_series; ++s) {
            panel.data[s * panel.n_obs + t] = rows[t][s];
        }
    }
    return panel;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <log_prices.csv> <top_n> [n_threads]\n";
        return 1;
    }

    const std::string path = argv[1];
    const auto top_n = static_cast<std::size_t>(std::stoul(argv[2]));
    const unsigned n_threads = argc > 3 ? static_cast<unsigned>(std::stoul(argv[3])) : 0;

    const Panel panel = read_csv(path);
    statarb::PriceMatrix prices(panel.data, panel.n_obs, panel.n_series);

    const auto t0 = std::chrono::steady_clock::now();
    auto candidates = statarb::screen_by_distance(prices, top_n, n_threads);
    const auto t1 = std::chrono::steady_clock::now();
    statarb::compute_adf_statistics(prices, candidates, n_threads);
    const auto t2 = std::chrono::steady_clock::now();

    const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    std::cerr << "n_series=" << panel.n_series
              << " n_obs=" << panel.n_obs
              << " pairs=" << panel.n_series * (panel.n_series - 1) / 2
              << " threads=" << (n_threads ? n_threads : std::thread::hardware_concurrency())
              << "\ndistance_ms=" << std::fixed << std::setprecision(2) << ms(t0, t1)
              << " adf_ms=" << ms(t1, t2)
              << " total_ms=" << ms(t0, t2) << "\n";

    std::cout << "y_ticker,x_ticker,distance,adf_stat,hedge_ratio\n";
    std::cout << std::setprecision(10);
    for (const auto& pair : candidates) {
        std::cout << panel.names[pair.i] << ',' << panel.names[pair.j] << ','
                  << pair.distance << ',' << pair.adf_stat << ','
                  << pair.hedge_ratio << '\n';
    }
    return 0;
}
