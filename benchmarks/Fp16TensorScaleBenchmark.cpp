// thor_fp16_tensor_scale_benchmark: FP16 GEMMs under tensor-wide, delayed scales (Utilities/Expression/Fp16TensorScale.h):
// what the store of an operand costs, what the GEMM costs beside BF16's, and what each precision gets right.
//
// 1. The store (Fp16TensorStoreKernel), z [elements] of FP32 or BF16 into FP16 under its exponent, its amax recorded and
//    the next exponent and the copy's scale set by its last block, beside what moving the bytes costs:
//      copy           z copied to a tensor of its own type (Tensor::copyFromAsync): z's bytes read and written once
//      to-fp16        z converted to FP16, no scale (Tensor::copyFromAsync): the store's bytes without its amax
//      store          the store
//    each warm (the same tensors every launch: the median of 9 passes) and cold (a launch on each of sets of tensors that
//    span at least 8 L2s, so that what a launch reads comes from memory: the median of 9 passes over them). TB/s is the
//    bytes read and written over the time.
// 2. The GEMM, D [M, N] FP32 = A [M, K] B [K, N] (NN), warm, the median of 9 passes, in TFLOP/s:
//      bf16           BF16 operands, alpha and beta from the host
//      fp16           FP16 operands, alpha and beta from the host
//      fp16 scaled    FP16 operands, alpha and beta read from the device (CUBLASLT_POINTER_MODE_DEVICE), made of the
//                     operands' scales by a launch of one thread before the GEMM (launchFp16ScaledGemmFactors), timed
//                     with it: what the launch costs is this row less fp16's
//      tf32           FP32 operands on TF32 tensor cores (Thor's FP32 default)
// 3. The error of each against the product of the FP32 values in double (the normalized RMS error, ||D - ref|| / ||ref||),
//    on --accuracy-shape, for operands of four kinds:
//      gaussian       A, B ~ N(0, 1)
//      small          A ~ N(0, 1e-6), B ~ N(0, 1): a gradient's size (FP16's subnormals and under)
//      large          A ~ N(0, 1e5), B ~ N(0, 1): past FP16's 65504
//      wide rows      A's rows ~ N(0, 1) times 10^u, u uniform in [-4, 4]: one scale for the whole tensor has to hold them all
//    rows bf16, fp16 (unscaled, rounded to nearest; what does not fit is infinity or 0), fp16 scaled (a first write:
//    Fp16TensorStoreKernel::runWithOwnScale), tf32.
// 4. A layer's training step, its three GEMMs on X [M, K], W [K, N] and dY [M, N] held in FP32, each into FP32:
//    Y = X W, dX = dY W^T, dW = X^T dY, for each of --gemms, warm, the median of 9 passes. The row to hold against tf32 is
//    fp16 scaled: what TF32 gives with no copies, against FP16's GEMMs and the stores that make their operands.
//      tf32                 the three GEMMs on the FP32 tensors (TF32 tensor cores)
//      bf16                 the three on BF16 tensors: BF16 storage, no copies, BF16's precision
//      fp16 scaled, stores  the three stores from FP32: X, W and dY. One copy of a tensor serves both of its GEMMs: a
//                           tensor-wide scale has no direction
//      fp16 scaled, gemms   the three GEMMs on the copies, each after the launch that makes its alpha
//      fp16 scaled          the step: store X, store W, Y, store dY, dX, dW
//
// Usage: thor_fp16_tensor_scale_benchmark [--dtypes=fp32,bf16] [--shapes=8192x1024,...] [--gemms=8192x4096x4096,...]
//                                         [--accuracy-shape=1024x1024x1024] [--csv=PATH] [--gpu=N]

#include "benchmarks/DirectKernelTiming.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Fp16TensorScale.h"
#include "Utilities/Expression/Fp16TensorStore.h"
#include "Utilities/Expression/MatmulScalarKernel.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <random>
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

std::vector<uint64_t> parseDims(const std::string& text, size_t count) {
    std::vector<uint64_t> dims;
    for (const std::string& side : splitList(text, 'x')) dims.push_back(std::stoull(side));
    if (dims.size() != count) throw std::invalid_argument("expected " + std::to_string(count) + " sides: " + text);
    return dims;
}

// A GEMM D [M, N] FP32 = A [M, K] B [K, N], chosen and materialized for the dtypes of A and B.
struct Gemm {
    CublasKernel kernel;
    std::optional<Tensor> workspace;
    Tensor D;
};

// D (FP32) = op(A) op(B), A [rowsA, colsA] and B [rowsB, colsB] of `operands`, each transposed or not.
std::unique_ptr<Gemm> makeGemm(DataType operands, uint64_t rowsA, uint64_t colsA, uint64_t rowsB, uint64_t colsB, bool transposeA, bool transposeB,
                               int gpu) {
    const int ra = static_cast<int>(rowsA), ca = static_cast<int>(colsA), rb = static_cast<int>(rowsB), cb = static_cast<int>(colsB);
    const uint64_t rowsD = transposeA ? colsA : rowsA, colsD = transposeB ? rowsB : colsB;
    const int cd = static_cast<int>(colsD);
    const CublasMatrixMultiply::MatmulDataTypes dataTypes(operands, operands, DataType::FP32, DataType::FP32, DataType::FP32);
    CublasMatrixMultiply::instance().chooseOptimalGemmKernel(gpu, ra, ca, rb, cb, ca, cb, cd, cd, transposeA, transposeB, false, dataTypes, false);
    bool willRun = false;
    const uint64_t workspaceBytes = CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(gpu, ra, ca, rb, cb, ca, cb, cd, cd, transposeA,
                                                                                                 transposeB, false, dataTypes, willRun);
    auto gemm = std::make_unique<Gemm>();
    if (workspaceBytes > 0) gemm->workspace = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::UINT8, {workspaceBytes}));
    gemm->kernel = CublasMatrixMultiply::instance().materializeSelectedGemmKernel(gpu, ra, ca, rb, cb, ca, cb, cd, cd, transposeA, transposeB, false,
                                                                                  dataTypes, gemm->workspace.has_value());
    gemm->D = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::FP32, {rowsD, colsD}));
    return gemm;
}
std::unique_ptr<Gemm> makeGemm(DataType operands, uint64_t M, uint64_t K, uint64_t N, int gpu) {
    return makeGemm(operands, M, K, K, N, false, false, gpu);
}

void runGemm(Gemm& gemm, const Tensor& A, const Tensor& B, const float* alpha, const float* beta, CublasScalarPointerMode mode, Stream& stream) {
    gemm.kernel.executeKernel(A, B, gemm.D, gemm.D, A.getDimensions()[1], B.getDimensions()[1], gemm.D.getDimensions()[1], gemm.D.getDimensions()[1],
                              gemm.workspace, alpha, beta, stream, mode);
}

Tensor upload(const std::vector<float>& values, const std::vector<uint64_t>& dims, int gpu, Stream& stream) {
    Tensor gpuTensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::FP32, dims));
    Tensor cpu = gpuTensor.clone(TensorPlacement(TensorPlacement::MemDevices::CPU));
    std::copy(values.begin(), values.end(), cpu.getMemPtr<float>());
    gpuTensor.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpuTensor;
}

std::vector<float> download(const Tensor& gpuTensor, Stream& stream) {
    Tensor cpu = gpuTensor.clone(TensorPlacement(TensorPlacement::MemDevices::CPU));
    cpu.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    return std::vector<float>(cpu.getMemPtr<float>(), cpu.getMemPtr<float>() + cpu.getTotalNumElements());
}

Tensor converted(const Tensor& source, DataType dtype, Stream& stream) {
    Tensor out(source.getPlacement(), TensorDescriptor(dtype, source.getDimensions()));
    out.copyFromAsync(source, stream);
    return out;
}

// x stored as a scaled FP16 GEMM operand, a first write (under its own amax's exponent).
struct ScaledOperand {
    Tensor y, state, scale;
};
ScaledOperand scaledOperandFor(const Fp16TensorStoreKernel& store, const Tensor& x, Stream& stream) {
    ScaledOperand operand;
    operand.y = Tensor(x.getPlacement(), TensorDescriptor(DataType::FP16, x.getDimensions()));
    operand.state = Tensor(x.getPlacement(), TensorDescriptor(DataType::UINT8, {store.stateBytes()}));
    operand.scale = Tensor(x.getPlacement(), TensorDescriptor(DataType::UINT32, {Fp16TensorScale::kScaleElements}));
    Fp16TensorStoreKernel::resetState(operand.state, stream);
    return operand;
}
ScaledOperand storeScaled(const Fp16TensorStoreKernel& store, const Tensor& x, Stream& stream) {
    ScaledOperand operand = scaledOperandFor(store, x, stream);
    store.runWithOwnScale(x, operand.y, operand.state, operand.scale, stream);
    return operand;
}

// The GEMM of two scaled copies: the launch that makes its alpha and beta of their scales, then the GEMM reading them.
void runScaledGemm(Gemm& gemm, const ScaledOperand& A, const ScaledOperand& B, Tensor& factors, Stream& stream) {
    float* const device_factors = factors.getMemPtr<float>();
    launchFp16ScaledGemmFactors(A.scale.getMemPtr<uint32_t>(), B.scale.getMemPtr<uint32_t>(), device_factors, stream);
    runGemm(gemm, A.y, B.y, device_factors, device_factors + 1, CublasScalarPointerMode::Device, stream);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> dtype_names = {"fp32", "bf16"};
    std::vector<std::vector<uint64_t>> shapes = {{1024, 1024}, {8192, 1024}, {8192, 4096}, {65536, 256}, {8000, 1000}};
    std::vector<std::vector<uint64_t>> gemms = {{8192, 4096, 4096}, {8192, 1024, 4096}, {8192, 4096, 1024}, {4096, 4096, 4096}};
    std::vector<uint64_t> accuracy_shape = {1024, 1024, 1024};
    std::string csv_path;
    int gpu = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        try {
            if (arg.rfind("--dtypes=", 0) == 0) {
                dtype_names = splitList(arg.substr(9), ',');
            } else if (arg.rfind("--shapes=", 0) == 0) {
                shapes.clear();
                for (const std::string& shape : splitList(arg.substr(9), ',')) shapes.push_back(parseDims(shape, 2));
            } else if (arg.rfind("--gemms=", 0) == 0) {
                gemms.clear();
                for (const std::string& shape : splitList(arg.substr(8), ',')) gemms.push_back(parseDims(shape, 3));
            } else if (arg.rfind("--accuracy-shape=", 0) == 0) {
                accuracy_shape = parseDims(arg.substr(17), 3);
            } else if (arg.rfind("--csv=", 0) == 0) {
                csv_path = arg.substr(6);
            } else if (arg.rfind("--gpu=", 0) == 0) {
                gpu = std::stoi(arg.substr(6));
            } else {
                std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
                return 2;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
    }

    Stream stream(gpu);
    const TensorPlacement placement(TensorPlacement::MemDevices::GPU, gpu);
    std::vector<std::string> csv = {"section,dtype,shape,row,l2,us,rate,bytes_or_flops,registers,blocks_per_sm,grid,error"};

    // 1. The store.
    std::printf("The store\n%-5s %-12s %-16s %-5s %10s %8s %10s %5s %5s %7s %6s\n", "dtype", "shape", "row", "l2", "us", "TB/s", "MiB", "sets", "regs",
                "blk/SM", "grid");
    for (const std::string& dtype_name : dtype_names) {
        const DataType dtype = dtype_name == "fp32" ? DataType::FP32 : dtype_name == "fp16" ? DataType::FP16 : DataType::BF16;
        const uint64_t element = dtype == DataType::FP32 ? 4 : 2;
        Fp16TensorStore::Spec plain_spec;
        plain_spec.input_dtype = dtype;
        const Fp16TensorStoreKernel plain(plain_spec, gpu);
        for (const std::vector<uint64_t>& shape : shapes) {
            const uint64_t elements = shape[0] * shape[1];
            const std::string shape_name = format("%llux%llu", static_cast<unsigned long long>(shape[0]), static_cast<unsigned long long>(shape[1]));
            const size_t set_count =
                static_cast<size_t>(std::clamp<uint64_t>((8 * kL2Bytes + elements * (element + 2) - 1) / (elements * (element + 2)), 4, 192));
            struct Set {
                Tensor z, copy, y, state, scale;
            };
            std::vector<Set> sets(set_count);
            for (Set& set : sets) {
                set.z = randomTensor(dtype, {elements}, stream);
                set.copy = Tensor(placement, TensorDescriptor(dtype, {elements}));
                set.y = Tensor(placement, TensorDescriptor(DataType::FP16, {elements}));
                set.state = Tensor(placement, TensorDescriptor(DataType::UINT8, {plain.stateBytes()}));
                set.scale = Tensor(placement, TensorDescriptor(DataType::UINT32, {Fp16TensorScale::kScaleElements}));
                Fp16TensorStoreKernel::resetState(set.state, stream);
            }
            stream.synchronize();
            const auto timeRow = [&](const std::string& row, const std::function<void(size_t)>& run, uint64_t bytes, const Fp16TensorStoreKernel* kernel) {
                for (const bool cold : {false, true}) {
                    const double us = cold ? coldMicroseconds(run, sets.size(), stream) : medianMicroseconds([&]() { run(0); }, stream);
                    const double rate = static_cast<double>(bytes) / (us * 1e-6) / 1e12;
                    const uint32_t registers = kernel ? kernel->registersPerThread() : 0, blocks = kernel ? kernel->blocksPerSm() : 0;
                    const uint64_t grid = kernel ? kernel->gridBlocks(elements) : 0;
                    std::printf("%-5s %-12s %-16s %-5s %10.2f %8.3f %10.1f %5zu %5u %7u %6llu\n", dtype_name.c_str(), shape_name.c_str(), row.c_str(),
                                cold ? "cold" : "warm", us, rate, static_cast<double>(bytes) / (1024.0 * 1024.0), cold ? sets.size() : size_t{1}, registers,
                                blocks, static_cast<unsigned long long>(grid));
                    csv.push_back(format("store,%s,%s,\"%s\",%s,%.3f,%.4f,%llu,%u,%u,%llu,", dtype_name.c_str(), shape_name.c_str(), row.c_str(),
                                         cold ? "cold" : "warm", us, rate, static_cast<unsigned long long>(bytes), registers, blocks,
                                         static_cast<unsigned long long>(grid)));
                }
            };
            timeRow("copy", [&](size_t s) { sets[s].copy.copyFromAsync(sets[s].z, stream); }, 2 * elements * element, nullptr);
            timeRow("to-fp16", [&](size_t s) { sets[s].y.copyFromAsync(sets[s].z, stream); }, elements * (element + 2), nullptr);
            timeRow("store", [&](size_t s) { plain.run(sets[s].z, sets[s].y, sets[s].state, sets[s].scale, stream); }, elements * (element + 2),
                    &plain);
        }
    }

    // 2. The GEMM.
    std::printf("\nThe GEMM, D (FP32) = A B, warm\n%-16s %-12s %10s %8s\n", "shape MxKxN", "row", "us", "TFLOP/s");
    const Fp16TensorStoreKernel store(Fp16TensorStore::Spec{}, gpu);  // from FP32
    Tensor factors(placement, TensorDescriptor(DataType::FP32, {Fp16TensorScale::kGemmFactorElements}));
    const float alphaOne = 1.0F, betaZero = 0.0F;
    for (const std::vector<uint64_t>& shape : gemms) {
        const uint64_t M = shape[0], K = shape[1], N = shape[2];
        const std::string shape_name = format("%llux%llux%llu", static_cast<unsigned long long>(M), static_cast<unsigned long long>(K),
                                              static_cast<unsigned long long>(N));
        const Tensor a32 = randomTensor(DataType::FP32, {M, K}, stream), b32 = randomTensor(DataType::FP32, {K, N}, stream);
        const Tensor a16 = converted(a32, DataType::BF16, stream), b16 = converted(b32, DataType::BF16, stream);
        const ScaledOperand sa = storeScaled(store, a32, stream), sb = storeScaled(store, b32, stream);
        const Tensor ah = converted(a32, DataType::FP16, stream), bh = converted(b32, DataType::FP16, stream);
        const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(K) * static_cast<double>(N);
        struct Row {
            std::string name;
            DataType dtype;
            const Tensor *A, *B;
            bool scaled;
        };
        for (const Row& row : {Row{"bf16", DataType::BF16, &a16, &b16, false}, Row{"fp16", DataType::FP16, &ah, &bh, false},
                               Row{"fp16 scaled", DataType::FP16, &sa.y, &sb.y, true}, Row{"tf32", DataType::FP32, &a32, &b32, false}}) {
            std::unique_ptr<Gemm> gemm = makeGemm(row.dtype, M, K, N, gpu);
            const double us = medianMicroseconds(
                [&]() {
                    if (row.scaled) {
                        runScaledGemm(*gemm, sa, sb, factors, stream);
                    } else {
                        runGemm(*gemm, *row.A, *row.B, &alphaOne, &betaZero, CublasScalarPointerMode::Host, stream);
                    }
                },
                stream);
            const double tflops = flops / (us * 1e-6) / 1e12;
            std::printf("%-16s %-12s %10.2f %8.1f\n", shape_name.c_str(), row.name.c_str(), us, tflops);
            csv.push_back(format("gemm,%s,%s,\"%s\",warm,%.3f,%.2f,%.0f,,,,", row.name.c_str(), shape_name.c_str(), row.name.c_str(), us, tflops, flops));
        }
    }

    // 3. The error.
    {
        const uint64_t M = accuracy_shape[0], K = accuracy_shape[1], N = accuracy_shape[2];
        const std::string shape_name = format("%llux%llux%llu", static_cast<unsigned long long>(M), static_cast<unsigned long long>(K),
                                              static_cast<unsigned long long>(N));
        std::printf("\nThe error against the FP32 values' product in double, %s: ||D - ref|| / ||ref||\n%-12s %12s %12s %12s %12s\n", shape_name.c_str(),
                    "operands", "bf16", "fp16", "fp16 scaled", "tf32");
        std::mt19937 generator(20261227);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::uniform_real_distribution<double> uniform(-4.0, 4.0);
        const auto gaussian = [&](uint64_t count, double scale) {
            std::vector<float> values(count);
            for (float& value : values) value = static_cast<float>(normal(generator) * scale);
            return values;
        };
        struct Kind {
            std::string name;
            std::vector<float> a, b;
        };
        std::vector<Kind> kinds;
        kinds.push_back({"gaussian", gaussian(M * K, 1.0), gaussian(K * N, 1.0)});
        kinds.push_back({"small", gaussian(M * K, 1e-6), gaussian(K * N, 1.0)});
        kinds.push_back({"large", gaussian(M * K, 1e5), gaussian(K * N, 1.0)});
        {
            std::vector<float> a = gaussian(M * K, 1.0);
            for (uint64_t r = 0; r < M; ++r) {
                const double row_scale = std::pow(10.0, uniform(generator));
                for (uint64_t k = 0; k < K; ++k) a[r * K + k] = static_cast<float>(a[r * K + k] * row_scale);
            }
            kinds.push_back({"wide rows", a, gaussian(K * N, 1.0)});
        }
        for (const Kind& kind : kinds) {
            std::vector<double> reference(M * N, 0.0);
#pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < static_cast<int64_t>(M); ++r) {
                double* const out = reference.data() + r * N;
                for (uint64_t k = 0; k < K; ++k) {
                    const double a = kind.a[r * K + k];
                    const float* const b = kind.b.data() + k * N;
                    for (uint64_t c = 0; c < N; ++c) out[c] += a * b[c];
                }
            }
            double norm = 0.0;
            for (double value : reference) norm += value * value;
            const Tensor a32 = upload(kind.a, {M, K}, gpu, stream), b32 = upload(kind.b, {K, N}, gpu, stream);
            std::vector<double> errors;
            const auto errorOf = [&](const Tensor& D) {
                const std::vector<float> got = download(D, stream);
                double error = 0.0;
                for (size_t i = 0; i < got.size(); ++i) error += (got[i] - reference[i]) * (got[i] - reference[i]);
                return std::sqrt(error / norm);
            };
            for (const std::string name : {"bf16", "fp16", "fp16 scaled", "tf32"}) {
                const DataType dtype = name == "bf16" ? DataType::BF16 : name == "tf32" ? DataType::FP32 : DataType::FP16;
                std::unique_ptr<Gemm> gemm = makeGemm(dtype, M, K, N, gpu);
                if (name == "fp16 scaled") {
                    const ScaledOperand sa = storeScaled(store, a32, stream), sb = storeScaled(store, b32, stream);
                    runScaledGemm(*gemm, sa, sb, factors, stream);
                    errors.push_back(errorOf(gemm->D));
                } else {
                    const Tensor A = dtype == DataType::FP32 ? a32 : converted(a32, dtype, stream);
                    const Tensor B = dtype == DataType::FP32 ? b32 : converted(b32, dtype, stream);
                    runGemm(*gemm, A, B, &alphaOne, &betaZero, CublasScalarPointerMode::Host, stream);
                    errors.push_back(errorOf(gemm->D));
                }
                csv.push_back(format("error,%s,%s,\"%s\",,,,,,,,%.6e", name.c_str(), shape_name.c_str(), kind.name.c_str(), errors.back()));
            }
            std::printf("%-12s %12.3e %12.3e %12.3e %12.3e\n", kind.name.c_str(), errors[0], errors[1], errors[2], errors[3]);
        }
    }

    // 4. A layer's training step.
    std::printf("\nA layer's training GEMMs from FP32 tensors: Y = X W, dX = dY W^T, dW = X^T dY, each into FP32, warm\n%-16s %-20s %10s %8s\n",
                "shape MxKxN", "row", "us", "TFLOP/s");
    {
        for (const std::vector<uint64_t>& shape : gemms) {
            const uint64_t M = shape[0], K = shape[1], N = shape[2];
            const std::string shape_name = format("%llux%llux%llu", static_cast<unsigned long long>(M), static_cast<unsigned long long>(K),
                                                  static_cast<unsigned long long>(N));
            const double flops = 6.0 * static_cast<double>(M) * static_cast<double>(K) * static_cast<double>(N);
            const Tensor x32 = randomTensor(DataType::FP32, {M, K}, stream), w32 = randomTensor(DataType::FP32, {K, N}, stream),
                         dy32 = randomTensor(DataType::FP32, {M, N}, stream);
            struct Three {
                std::unique_ptr<Gemm> forward, dx, dw;
            };
            const auto three = [&](DataType dtype) {
                Three gemms_of;
                gemms_of.forward = makeGemm(dtype, M, K, K, N, false, false, gpu);
                gemms_of.dx = makeGemm(dtype, M, N, K, N, false, true, gpu);
                gemms_of.dw = makeGemm(dtype, M, K, M, N, true, false, gpu);
                return gemms_of;
            };
            const auto report = [&](const std::string& row, double us, bool has_gemms) {
                if (has_gemms) {
                    std::printf("%-16s %-20s %10.2f %8.1f\n", shape_name.c_str(), row.c_str(), us, flops / (us * 1e-6) / 1e12);
                } else {
                    std::printf("%-16s %-20s %10.2f %8s\n", shape_name.c_str(), row.c_str(), us, "-");
                }
                csv.push_back(format("layer,%s,%s,\"%s\",warm,%.3f,%.2f,%.0f,,,,", row.c_str(), shape_name.c_str(), row.c_str(), us,
                                     has_gemms ? flops / (us * 1e-6) / 1e12 : 0.0, has_gemms ? flops : 0.0));
            };
            for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
                const Tensor x = dtype == DataType::FP32 ? x32 : converted(x32, dtype, stream);
                const Tensor w = dtype == DataType::FP32 ? w32 : converted(w32, dtype, stream);
                const Tensor dy = dtype == DataType::FP32 ? dy32 : converted(dy32, dtype, stream);
                Three plain = three(dtype);
                const double us = medianMicroseconds(
                    [&]() {
                        runGemm(*plain.forward, x, w, &alphaOne, &betaZero, CublasScalarPointerMode::Host, stream);
                        runGemm(*plain.dx, dy, w, &alphaOne, &betaZero, CublasScalarPointerMode::Host, stream);
                        runGemm(*plain.dw, x, dy, &alphaOne, &betaZero, CublasScalarPointerMode::Host, stream);
                    },
                    stream);
                report(dtype == DataType::FP32 ? "tf32" : "bf16", us, true);
            }
            // FP16 scaled: a copy of each tensor, which both of its GEMMs read, and the GEMMs' factors.
            Three scaled = three(DataType::FP16);
            ScaledOperand x16 = scaledOperandFor(store, x32, stream), w16 = scaledOperandFor(store, w32, stream),
                          dy16 = scaledOperandFor(store, dy32, stream);
            const auto storeOf = [&](const Tensor& source, ScaledOperand& copy, bool first) {
                first ? store.runWithOwnScale(source, copy.y, copy.state, copy.scale, stream)
                      : store.run(source, copy.y, copy.state, copy.scale, stream);
            };
            const auto storeX = [&](bool first) { storeOf(x32, x16, first); };
            const auto storeW = [&](bool first) { storeOf(w32, w16, first); };
            const auto storeDy = [&](bool first) { storeOf(dy32, dy16, first); };
            storeX(true);
            storeW(true);
            storeDy(true);
            Tensor factors_forward(placement, TensorDescriptor(DataType::FP32, {Fp16TensorScale::kGemmFactorElements}));
            Tensor factors_dx(placement, TensorDescriptor(DataType::FP32, {Fp16TensorScale::kGemmFactorElements}));
            Tensor factors_dw(placement, TensorDescriptor(DataType::FP32, {Fp16TensorScale::kGemmFactorElements}));
            report("fp16 scaled, stores",
                   medianMicroseconds(
                       [&]() {
                           storeX(false);
                           storeW(false);
                           storeDy(false);
                       },
                       stream),
                   false);
            report("fp16 scaled, gemms",
                   medianMicroseconds(
                       [&]() {
                           runScaledGemm(*scaled.forward, x16, w16, factors_forward, stream);
                           runScaledGemm(*scaled.dx, dy16, w16, factors_dx, stream);
                           runScaledGemm(*scaled.dw, x16, dy16, factors_dw, stream);
                       },
                       stream),
                   true);
            report("fp16 scaled",
                   medianMicroseconds(
                       [&]() {
                           storeX(false);
                           storeW(false);
                           runScaledGemm(*scaled.forward, x16, w16, factors_forward, stream);
                           storeDy(false);
                           runScaledGemm(*scaled.dx, dy16, w16, factors_dx, stream);
                           runScaledGemm(*scaled.dw, x16, dy16, factors_dw, stream);
                       },
                       stream),
                   true);
        }
    }

    if (!csv_path.empty()) {
        std::ofstream file(csv_path);
        for (const std::string& line : csv) file << line << "\n";
        std::printf("\nwrote %s\n", csv_path.c_str());
    }
    return 0;
}
