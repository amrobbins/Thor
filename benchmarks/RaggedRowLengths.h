#pragma once

// Row lengths for a ragged mix, for the benchmarks that run packed ragged rows: thor_conv_production_benchmark's
// layers and thor_convnd_kernel_benchmark's kernels. Seeded, so every case, dtype and benchmark sees the same rows
// for a mix, a row count and a longest row: a kernel's row there is the layer's row here.

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ThorImplementation::BenchmarkRows {

// full: every row max_row values; uniform: 1 ... max_row; short: 1 ... max_row / 4.
inline std::vector<uint64_t> rowLengths(const std::string& mix, uint32_t rows, uint64_t max_row) {
    std::mt19937_64 rng(1813);
    const auto uniform = [&](uint64_t hi) { return 1 + rng() % std::max<uint64_t>(hi, 1); };
    std::vector<uint64_t> lengths(rows);
    for (uint32_t b = 0; b < rows; ++b) {
        if (mix == "full") {
            lengths[b] = max_row;
        } else if (mix == "uniform") {
            lengths[b] = uniform(max_row);
        } else if (mix == "short") {
            lengths[b] = uniform(max_row / 4);
        } else {
            throw std::invalid_argument("unknown lengths mix " + mix);
        }
    }
    return lengths;
}

}  // namespace ThorImplementation::BenchmarkRows
