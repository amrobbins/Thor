// thor_fp8_block_store_benchmark: the block-quantizing epilogue (Utilities/Expression/Fp8BlockStoreSource.h) on a
// matrix z [rows, columns], bias + ReLU, into each set of outputs, beside what its bytes cost to move at all.
//
// Rows of the table, for each shape and input type:
//   copy                 z copied to a tensor of its own type (Tensor::copyFromAsync): what moving z once costs
//   to-fp8               z converted to E4M3 with no scales (Tensor::copyFromAsync): a conversion's cost without blocks
//   rows                 the kernel: FP8 along rows (the K of the forward that reads it) and its scales
//   columns              the kernel: FP8 along columns (the K of the weight gradient) and its scales
//   rows+columns         both, in one launch
//   rows, columns        both, in two launches: the rows kernel and then the columns kernel, on the same z
//   values+rows+columns  both, and the values themselves in z's type beside them
// each timed two ways (the l2 column):
//   warm   the same tensors every launch (the median of 9 passes, benchmarks/DirectKernelTiming.h). Where a row's
//          bytes fit the L2 (96 MiB on an RTX 5090) they never leave it, and the row shows what the kernel does with
//          memory out of the way; where they do not, it is a mix.
//   cold   every launch on tensors of its own, cycling through sets of them that span at least 8 L2s, so that what
//          a launch reads comes from memory and what it writes goes to it: a pass is one launch on each set, timed as
//          a whole; the median of 9 passes. What a launch costs when nothing of it is in L2.
// A network's launch lies between the two: z was just written by the GEMM, and nothing else is in L2.
// GB/s is the bytes the row reads and writes over its time.
//
// Usage: thor_fp8_block_store_benchmark [--dtypes=bf16,fp32] [--shapes=8192x1024,...] [--csv=PATH] [--gpu=N]

#include "benchmarks/DirectKernelTiming.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Fp8BlockStore.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;
using DirectKernelTiming::format;
using DirectKernelTiming::medianMicroseconds;
using DirectKernelTiming::randomTensor;
using DirectKernelTiming::splitList;

namespace {

constexpr uint64_t kL2Bytes = 96ULL << 20;

// The tensors of one launch.
struct Set {
    Tensor z, values, yr, yc, yr_scales, yc_scales;
};

// One launch on each set, timed as a whole, a launch's share: the median of 9 such passes after one.
double coldMicroseconds(const std::function<void(size_t)>& run, size_t sets, Stream& stream) {
    for (size_t set = 0; set < sets; ++set) run(set);
    std::vector<double> per_launch;
    for (int pass = 0; pass < 9; ++pass) {
        Event start = stream.putEvent(true);
        for (size_t set = 0; set < sets; ++set) run(set);
        Event stop = stream.putEvent(true, true);
        per_launch.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / static_cast<double>(sets));
    }
    std::sort(per_launch.begin(), per_launch.end());
    return per_launch[per_launch.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> dtype_names = {"bf16", "fp32"};
    std::vector<std::pair<uint64_t, uint64_t>> shapes = {{1024, 1024}, {8192, 1024}, {8192, 4096}, {8000, 1024}, {65536, 256}};
    std::string csv_path;
    int gpu = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--dtypes=", 0) == 0) {
            dtype_names = splitList(arg.substr(9), ',');
        } else if (arg.rfind("--shapes=", 0) == 0) {
            shapes.clear();
            for (const std::string& shape : splitList(arg.substr(9), ',')) {
                const std::vector<std::string> sides = splitList(shape, 'x');
                if (sides.size() != 2) {
                    std::fprintf(stderr, "a shape is ROWSxCOLUMNS: %s\n", shape.c_str());
                    return 2;
                }
                shapes.emplace_back(std::stoull(sides[0]), std::stoull(sides[1]));
            }
        } else if (arg.rfind("--csv=", 0) == 0) {
            csv_path = arg.substr(6);
        } else if (arg.rfind("--gpu=", 0) == 0) {
            gpu = std::stoi(arg.substr(6));
        } else {
            std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
            return 2;
        }
    }

    Stream stream(gpu);
    const TensorPlacement placement(TensorPlacement::MemDevices::GPU, gpu);
    std::vector<std::string> csv = {"dtype,rows,columns,row,l2,us,gb_per_s,bytes,sets,registers,blocks_per_sm,compile_ms"};
    std::printf("%-5s %-12s %-20s %-5s %10s %8s %10s %5s %5s %7s\n", "dtype", "shape", "row", "l2", "us", "GB/s", "MiB", "sets", "regs",
                "blk/SM");
    for (const std::string& dtype_name : dtype_names) {
        const DataType dtype = dtype_name == "fp32" ? DataType::FP32 : dtype_name == "fp16" ? DataType::FP16 : DataType::BF16;
        const uint64_t element = dtype == DataType::FP32 ? 4 : 2;
        for (const auto& [shape_rows, shape_columns] : shapes) {
            const uint64_t rows = shape_rows, columns = shape_columns;
            const uint64_t elements = rows * columns;
            Fp8BlockStore::Spec both;
            both.input_dtype = dtype;
            both.columns = columns;
            both.epilogue = DirectConv1d::Epilogue::biasRelu(dtype);
            both.along_rows = DataType::FP8_E4M3;
            both.along_columns = DataType::FP8_E4M3;
            // Sets enough that the lightest row's bytes (z and one FP8 tensor) span 8 L2s: at least 4, at most 192.
            const size_t set_count =
                static_cast<size_t>(std::clamp<uint64_t>((8 * kL2Bytes + elements * (element + 1) - 1) / (elements * (element + 1)), 4, 192));
            std::vector<Set> sets(set_count);
            for (Set& set : sets) {
                set.z = randomTensor(dtype, {rows, columns}, stream);
                set.values = Tensor(placement, TensorDescriptor(dtype, {rows, columns}));
                set.yr = Tensor(placement, TensorDescriptor(DataType::FP8_E4M3, {rows, columns}));
                set.yc = Tensor(placement, TensorDescriptor(DataType::FP8_E4M3, {rows, columns}));
                set.yr_scales = Tensor(placement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongRowsScaleBytes(both, rows)}));
                set.yc_scales = Tensor(placement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongColumnsScaleBytes(both, rows)}));
            }
            const std::vector<Tensor> channel_operands = {randomTensor(dtype, {columns}, stream)};
            const std::vector<Tensor> value_operands;
            stream.synchronize();

            // A row, warm (set 0 every launch) and cold (a launch on each set).
            const auto timeRow = [&](const std::string& row, const std::function<void(size_t)>& run, uint64_t bytes, uint32_t registers,
                                  uint32_t blocks, double compile_ms) {
                for (const bool cold : {false, true}) {
                    const double us = cold ? coldMicroseconds(run, sets.size(), stream) : medianMicroseconds([&]() { run(0); }, stream);
                    const double rate = static_cast<double>(bytes) / (us * 1e-6) / 1e9;
                    const size_t used = cold ? sets.size() : 1;
                    std::printf("%-5s %-12s %-20s %-5s %10.2f %8.1f %10.1f %5zu %5u %7u\n", dtype_name.c_str(),
                                format("%llux%llu", static_cast<unsigned long long>(rows), static_cast<unsigned long long>(columns)).c_str(),
                                row.c_str(), cold ? "cold" : "warm", us, rate, static_cast<double>(bytes) / (1024.0 * 1024.0), used, registers,
                                blocks);
                    csv.push_back(format("%s,%llu,%llu,\"%s\",%s,%.3f,%.2f,%llu,%zu,%u,%u,%.1f", dtype_name.c_str(),
                                         static_cast<unsigned long long>(rows), static_cast<unsigned long long>(columns), row.c_str(),
                                         cold ? "cold" : "warm", us, rate, static_cast<unsigned long long>(bytes), used, registers, blocks,
                                         compile_ms));
                }
            };
            timeRow("copy", [&](size_t set) { sets[set].values.copyFromAsync(sets[set].z, stream); }, 2 * elements * element, 0, 0, 0.0);
            timeRow("to-fp8", [&](size_t set) { sets[set].yr.copyFromAsync(sets[set].z, stream); }, elements * element + elements, 0, 0, 0.0);

            // The kernel for a set of outputs, and one launch of it on a set of tensors.
            const auto kernelOf = [&](bool values, bool along_rows, bool along_columns) {
                Fp8BlockStore::Spec spec = both;
                if (values) spec.values = dtype;
                if (!along_rows) spec.along_rows.reset();
                if (!along_columns) spec.along_columns.reset();
                return std::make_unique<Fp8BlockStoreKernel>(spec, gpu);
            };
            const auto launch = [&](const Fp8BlockStoreKernel& kernel, Set& set) {
                Fp8BlockStoreKernel::Outputs outputs;
                if (kernel.spec().values.has_value()) outputs.values = &set.values;
                if (kernel.spec().along_rows.has_value()) {
                    outputs.along_rows = &set.yr;
                    outputs.along_rows_scales = &set.yr_scales;
                }
                if (kernel.spec().along_columns.has_value()) {
                    outputs.along_columns = &set.yc;
                    outputs.along_columns_scales = &set.yc_scales;
                }
                kernel.run(set.z, channel_operands, value_operands, outputs, rows, stream);
            };
            const uint64_t read = elements * element + columns * element;
            const uint64_t rows_bytes = elements + Fp8BlockStore::alongRowsScaleBytes(both, rows);
            const uint64_t columns_bytes = elements + Fp8BlockStore::alongColumnsScaleBytes(both, rows);
            const std::unique_ptr<Fp8BlockStoreKernel> along_rows = kernelOf(false, true, false);
            const std::unique_ptr<Fp8BlockStoreKernel> along_columns = kernelOf(false, false, true);
            const std::unique_ptr<Fp8BlockStoreKernel> both_ways = kernelOf(false, true, true);
            const std::unique_ptr<Fp8BlockStoreKernel> with_values = kernelOf(true, true, true);
            const auto timeKernel = [&](const std::string& row, const Fp8BlockStoreKernel& kernel, uint64_t bytes) {
                timeRow(row, [&](size_t set) { launch(kernel, sets[set]); }, bytes, kernel.registersPerThread(), kernel.blocksPerSm(),
                     kernel.compileMilliseconds());
            };
            timeKernel("rows", *along_rows, read + rows_bytes);
            timeKernel("columns", *along_columns, read + columns_bytes);
            timeKernel("rows+columns", *both_ways, read + rows_bytes + columns_bytes);
            timeRow("rows, columns",
                 [&](size_t set) {
                     launch(*along_rows, sets[set]);
                     launch(*along_columns, sets[set]);
                 },
                 2 * read + rows_bytes + columns_bytes, 0, 0, 0.0);
            timeKernel("values+rows+columns", *with_values, read + rows_bytes + columns_bytes + elements * element);
        }
    }
    if (!csv_path.empty()) {
        std::ofstream file(csv_path);
        for (const std::string& line : csv) file << line << "\n";
        std::printf("\nWrote %s\n", csv_path.c_str());
    }
    return 0;
}
