// thor_fp8_block_store_benchmark: the block-quantizing epilogue (Utilities/Expression/Fp8BlockStoreSource.h) on a
// matrix z [rows, columns], bias + ReLU, into each set of outputs, beside what its bytes cost to move at all.
//
// Rows of the table, for each shape and input type:
//   copy                 z copied to a tensor of its own type (Tensor::copyFromAsync): what moving z once costs
//   to-fp8               z converted to E4M3 with no scales (Tensor::copyFromAsync): a conversion's cost without blocks
//   rows                 the kernel: FP8 along rows (the K of the forward that reads it) and its scales
//   columns              the kernel: FP8 along columns (the K of the weight gradient) and its scales
//   rows+columns         both
//   values+rows+columns  both, and the values themselves in z's type beside them
// us is the median of 9 passes (benchmarks/DirectKernelTiming.h). GB/s is the bytes the row reads and writes over it.
//
// Usage: thor_fp8_block_store_benchmark [--dtypes=bf16,fp32] [--shapes=8192x1024,...] [--csv=PATH] [--gpu=N]

#include "benchmarks/DirectKernelTiming.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Fp8BlockStore.h"

#include <cstdio>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;
using DirectKernelTiming::format;
using DirectKernelTiming::medianMicroseconds;
using DirectKernelTiming::randomTensor;
using DirectKernelTiming::splitList;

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
    std::vector<std::string> csv = {"dtype,rows,columns,row,us,gb_per_s,bytes,registers,blocks_per_sm,compile_ms"};
    std::printf("%-5s %-12s %-20s %10s %8s %10s %5s %7s\n", "dtype", "shape", "row", "us", "GB/s", "MiB", "regs", "blk/SM");
    for (const std::string& dtype_name : dtype_names) {
        const DataType dtype = dtype_name == "fp32" ? DataType::FP32 : dtype_name == "fp16" ? DataType::FP16 : DataType::BF16;
        const uint64_t element = dtype == DataType::FP32 ? 4 : 2;
        for (const auto& [rows, columns] : shapes) {
            const uint64_t elements = rows * columns;
            Tensor z = randomTensor(dtype, {rows, columns}, stream);
            Tensor bias = randomTensor(dtype, {columns}, stream);
            const auto report = [&](const std::string& row, double us, uint64_t bytes, uint32_t registers, uint32_t blocks, double compile_ms) {
                const double rate = static_cast<double>(bytes) / (us * 1e-6) / 1e9;
                std::printf("%-5s %-12s %-20s %10.2f %8.1f %10.1f %5u %7u\n", dtype_name.c_str(),
                            format("%llux%llu", static_cast<unsigned long long>(rows), static_cast<unsigned long long>(columns)).c_str(),
                            row.c_str(), us, rate, static_cast<double>(bytes) / (1024.0 * 1024.0), registers, blocks);
                csv.push_back(format("%s,%llu,%llu,%s,%.3f,%.2f,%llu,%u,%u,%.1f", dtype_name.c_str(), static_cast<unsigned long long>(rows),
                                     static_cast<unsigned long long>(columns), row.c_str(), us, rate, static_cast<unsigned long long>(bytes),
                                     registers, blocks, compile_ms));
            };
            {
                Tensor copy(placement, TensorDescriptor(dtype, {rows, columns}));
                report("copy", medianMicroseconds([&]() { copy.copyFromAsync(z, stream); }, stream), 2 * elements * element, 0, 0, 0.0);
                Tensor fp8(placement, TensorDescriptor(DataType::FP8_E4M3, {rows, columns}));
                report("to-fp8", medianMicroseconds([&]() { fp8.copyFromAsync(z, stream); }, stream), elements * element + elements, 0, 0, 0.0);
            }
            struct Outputs {
                const char* name;
                bool values, along_rows, along_columns;
            };
            for (const Outputs& o : {Outputs{"rows", false, true, false}, Outputs{"columns", false, false, true},
                                     Outputs{"rows+columns", false, true, true}, Outputs{"values+rows+columns", true, true, true}}) {
                Fp8BlockStore::Spec spec;
                spec.input_dtype = dtype;
                spec.columns = columns;
                spec.epilogue = DirectConv1d::Epilogue::biasRelu(dtype);
                if (o.values) spec.values = dtype;
                if (o.along_rows) spec.along_rows = DataType::FP8_E4M3;
                if (o.along_columns) spec.along_columns = DataType::FP8_E4M3;
                const Fp8BlockStoreKernel kernel(spec, gpu);
                Tensor values(placement, TensorDescriptor(dtype, {rows, columns}));
                Tensor yr(placement, TensorDescriptor(DataType::FP8_E4M3, {rows, columns}));
                Tensor yc(placement, TensorDescriptor(DataType::FP8_E4M3, {rows, columns}));
                Tensor yr_scales(placement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongRowsScaleBytes(spec, rows)}));
                Tensor yc_scales(placement, TensorDescriptor(DataType::UINT8, {Fp8BlockStore::alongColumnsScaleBytes(spec, rows)}));
                Fp8BlockStoreKernel::Outputs outputs;
                uint64_t bytes = elements * element + columns * element;
                if (o.values) {
                    outputs.values = &values;
                    bytes += elements * element;
                }
                if (o.along_rows) {
                    outputs.along_rows = &yr;
                    outputs.along_rows_scales = &yr_scales;
                    bytes += elements + Fp8BlockStore::alongRowsScaleBytes(spec, rows);
                }
                if (o.along_columns) {
                    outputs.along_columns = &yc;
                    outputs.along_columns_scales = &yc_scales;
                    bytes += elements + Fp8BlockStore::alongColumnsScaleBytes(spec, rows);
                }
                const std::vector<Tensor> channel_operands = {bias};
                const std::vector<Tensor> value_operands;
                const uint64_t launch_rows = rows;
                const double us =
                    medianMicroseconds([&]() { kernel.run(z, channel_operands, value_operands, outputs, launch_rows, stream); }, stream);
                report(o.name, us, bytes, kernel.registersPerThread(), kernel.blocksPerSm(), kernel.compileMilliseconds());
            }
        }
    }
    if (!csv_path.empty()) {
        std::ofstream file(csv_path);
        for (const std::string& line : csv) file << line << "\n";
        std::printf("\nWrote %s\n", csv_path.c_str());
    }
    return 0;
}
