// thor_pooling_benchmark: what pooling costs on cuDNN and on Thor's kernels, against what its bytes cost to move.
//
// The Pooling layer was cuDNN's legacy pooling API on NHWC tensors until it moved to Thor's kernels (the "expression:"
// rows below are what it stamps): cudnnPoolingForward and cudnnPoolingBackward with one 2-d pooling descriptor, max or
// average (padding excluded from the count). This calls cuDNN with the descriptors and arguments that layer used, at
// the pooling shapes of public convolutional models, and times beside each pass a pointwise stage (x * 1.25, a
// JIT-emitted fused stage) of the same traffic: the "roof", what a kernel that only had to move the pass's bytes would
// take.
//
//   forward            reads x, writes y                                  roof: x + y
//   backward, max      has to read x (where each maximum was) and dy, and write dx   roof: 2 x + y
//   backward, average  has to read dy and write dx                         roof: x + y
//
// cuDNN's backward is handed y as well (its API takes x, y and dy); the roofs do not count it.
//
// Cold memory, as thor_dropout_benchmark: each sample runs every candidate once a set, with enough sets that x spans
// at least 1 GiB, 64 sets at most (the RTX 5090's L2 is 96 MiB), candidates alternating within a sample. Reported: the median time a
// launch, the roof's, and roof / time ("of roof": 1.0 is a pass that costs what its bytes cost).
//
// Before timing, on the first image of set 0: the forward against a host reference, and sum(dx) / sum(dy) of the
// backward (dy is positive). Every gradient of an output goes to its window with weights that sum to 1, so the ratio
// is 1 unless a maximum that several inputs tie for is handed to more than one of them.
//
// Beside cuDNN, prototype kernels of Thor's own (PoolingPrototypeKernels.cu: precompiled, 2-d, in this benchmark only),
// to see what a kernel can do before one is written into the library: a forward of one thread an output vector, and a
// backward that is one launch where windows do not overlap (a thread a stride cell: it finds its window's maximum in
// x and writes the cell), one launch for an average, and two for overlapping max windows (each output's maximum's
// place as a byte, then a gather over the windows that hold an input). The two are timed apart, and so is a forward
// that writes y and the places in one launch: what a training forward would run to leave the backward the gather alone.
// They are checked against cuDNN's y and dx.
//
// And the library's kernels that came of them (Utilities/TensorOperations/DeepLearning/PoolingKernels.h: JIT, ranks 1
// to 3, any channel count), as a layer launches them: the inference forward, the training forward (another kernel where
// it keeps the places) and the backward, each against its roof, cuDNN's pass and the prototype's of the same kind
// ("prototype / it"; 0.00 where the prototype did not run), and checked against cuDNN's y and dx the same way. The
// prototype stays while the two are timed side by side.
//
// And the same pooling as an expression (Expression::maxPool, Expression::averagePool): its plans, which are what a
// layer's forward and backward run, against the library's launches ("library / it").
//
// Windows that tile the map (the stride is the window, nothing is padded or left over) are a reduction of the map cut into
// them: x.reshape([N, outH, h, outW, w, C]) over h and w. Those rows are also timed so, on Thor's reducer: an average as
// Expression::reduce_mean with its gradient, which is a broadcast, and a maximum's forward as Expression::reduce_max
// (its gradient goes to one input of each window, which a reduction's does not). A global average is the one of these
// with a single window. Expression::averagePool takes such an average there itself (GeneralFormLowering.h), so on those
// rows the "expression:" line is the reducer's too; the "library:" line stays the pooling kernels'.
//
// And last the library's kernels where a network fuses them (NetworkKernelFusion), each case that they run in one (an average
// that tiles its map is the reducer's): the activation in front of a pooling whose windows tile the map, "scale" (a scale and a shift)
// behind it, and in a backward the gradient of what follows ("product", dy = a b), the pooling's, and the gradient of the
// activation before it ("gate": dx where that activation's result is positive, which is the x a maximum of windows that do not
// overlap reads itself). Of a training forward that keeps places, those too. FusedKernelBenchmark.h says what a row has.
// `--fused-only` runs this table alone, `--no-fused` all but it. With --csv, in <file>.fused.csv.
//
//   thor_pooling_benchmark [--dtypes bf16,fp32] [--batch 32] [--samples 21] [--cases substring] [--csv file]
//       [--fused-only] [--no-fused]

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "benchmarks/FusedKernelBenchmark.h"
#include "benchmarks/PoolingPrototypeKernels.h"
#include "Utilities/TensorOperations/DeepLearning/PoolingKernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

void checkCudnn(cudnnStatus_t status, const char* what) {
    if (status != CUDNN_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": " + cudnnGetErrorString(status));
}

struct Options {
    std::vector<std::string> dtypes{"bf16", "fp32"};
    uint64_t batch = 32;
    int samples = 21;
    std::string cases;
    std::string csv;
    bool alone = true, fused = true;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--dtypes") {
            o.dtypes.clear();
            std::stringstream ss(next());
            for (std::string item; std::getline(ss, item, ',');) {
                if (!item.empty()) o.dtypes.push_back(item);
            }
        } else if (arg == "--batch") {
            o.batch = std::stoull(next());
        } else if (arg == "--samples") {
            o.samples = std::stoi(next());
        } else if (arg == "--cases") {
            o.cases = next();
        } else if (arg == "--csv") {
            o.csv = next();
        } else if (arg == "--fused-only") {
            o.alone = false;
        } else if (arg == "--no-fused") {
            o.fused = false;
        } else {
            throw std::invalid_argument("unknown argument " + arg);
        }
    }
    if (o.batch == 0) throw std::invalid_argument("--batch takes at least 1");
    if (o.samples < 3) throw std::invalid_argument("--samples takes at least 3");
    if (o.dtypes.empty()) throw std::invalid_argument("--dtypes takes at least one of bf16, fp32, fp16");
    return o;
}

DataType dtypeOf(const std::string& name) {
    if (name == "fp32") return DataType::FP32;
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    throw std::invalid_argument("dtype must be fp32, bf16 or fp16: " + name);
}

// As Pooling::toCudnnPoolingDataType.
cudnnDataType_t cudnnTypeOf(DataType dtype) {
    return dtype == DataType::FP32 ? CUDNN_DATA_FLOAT : dtype == DataType::BF16 ? CUDNN_DATA_BFLOAT16 : CUDNN_DATA_HALF;
}

// A pooling layer of a public model, and the map it runs on there: [H, W, C] an image.
struct Case {
    const char* name;
    bool max;
    int height, width, channels;
    int window_h, window_w, stride_h, stride_w, padding_h, padding_w;
};

const std::vector<Case>& cases() {
    static const std::vector<Case> all = {
        {"ResNet stem: max 3x3 /2 pad 1, 112x112x64", true, 112, 112, 64, 3, 3, 2, 2, 1, 1},
        {"VGG, U-Net: max 2x2 /2, 224x224x64", true, 224, 224, 64, 2, 2, 2, 2, 0, 0},
        {"VGG, U-Net: max 2x2 /2, 56x56x256", true, 56, 56, 256, 2, 2, 2, 2, 0, 0},
        {"VGG, U-Net: max 2x2 /2, 14x14x512", true, 14, 14, 512, 2, 2, 2, 2, 0, 0},
        {"Inception: max 3x3 /1 pad 1, 28x28x256", true, 28, 28, 256, 3, 3, 1, 1, 1, 1},
        {"Inception: max 3x3 /2, 35x35x288", true, 35, 35, 288, 3, 3, 2, 2, 0, 0},
        {"YOLO SPP: max 5x5 /1 pad 2, 20x20x512", true, 20, 20, 512, 5, 5, 1, 1, 2, 2},
        {"DenseNet transition: avg 2x2 /2, 56x56x128", false, 56, 56, 128, 2, 2, 2, 2, 0, 0},
        {"DenseNet transition: avg 2x2 /2, 14x14x512", false, 14, 14, 512, 2, 2, 2, 2, 0, 0},
        {"Inception: avg 3x3 /1 pad 1, 28x28x256", false, 28, 28, 256, 3, 3, 1, 1, 1, 1},
        {"ResNet-50 head: avg 7x7 (global), 7x7x2048", false, 7, 7, 2048, 7, 7, 7, 7, 0, 0},
        {"MobileNetV2 head: avg 7x7 (global), 7x7x1280", false, 7, 7, 1280, 7, 7, 7, 7, 0, 0},
    };
    return all;
}

float valueAt(const void* memory, uint64_t i, DataType dtype) {
    if (dtype == DataType::BF16) return __bfloat162float(static_cast<const __nv_bfloat16*>(memory)[i]);
    if (dtype == DataType::FP16) return __half2float(static_cast<const half*>(memory)[i]);
    return static_cast<const float*>(memory)[i];
}

// Sixteenths: in [-8, 8) (x), or in (0, 8] (dy, so its sums have no cancellation). Exact in every dtype here.
Tensor filledHostTensor(DataType dtype, const std::vector<uint64_t>& dims, uint32_t salt, bool positive) {
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    Tensor host(cpu, TensorDescriptor(dtype, dims));
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    uint32_t x = salt * 2654435761U + 12345U;
    for (uint64_t i = 0; i < n; ++i) {
        x = x * 1664525U + 1013904223U;
        const int32_t step = static_cast<int32_t>((x >> 8) % 256U);
        const float v = positive ? static_cast<float>(step % 128 + 1) / 16.0f : static_cast<float>(step - 128) / 16.0f;
        if (dtype == DataType::BF16) {
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(v);
        } else if (dtype == DataType::FP16) {
            host.getMemPtr<half>()[i] = __float2half_rn(v);
        } else {
            host.getMemPtr<float>()[i] = v;
        }
    }
    return host;
}

struct Candidate {
    std::string name;
    std::vector<std::function<void()>> launches;  // one a set
    std::vector<double> samplesUs;

    double median() {
        std::sort(samplesUs.begin(), samplesUs.end());
        return samplesUs[samplesUs.size() / 2];
    }
};

// The first image of a device tensor, on the host.
std::vector<uint8_t> firstImage(const Tensor& tensor, uint64_t imageBytes, Stream& stream) {
    std::vector<uint8_t> host(imageBytes);
    check(cudaMemcpyAsync(host.data(), tensor.getMemPtr(), imageBytes, cudaMemcpyDeviceToHost, stream.getStream()), "copy an image to the host");
    stream.synchronize();
    return host;
}

void runCase(const Options& o, const Case& c, const std::string& dtypeName, Stream& stream, std::FILE* csv) {
    const DataType dtype = dtypeOf(dtypeName);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    const uint64_t elementBytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype));
    const int batch = static_cast<int>(o.batch);

    // The layer's descriptors (Pooling::compileImpl).
    cudnnPoolingDescriptor_t pooling = nullptr;
    cudnnTensorDescriptor_t xDescriptor = nullptr, yDescriptor = nullptr;
    checkCudnn(cudnnCreatePoolingDescriptor(&pooling), "create the pooling descriptor");
    checkCudnn(cudnnSetPooling2dDescriptor(pooling,
                                      c.max ? CUDNN_POOLING_MAX : CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING,
                                      CUDNN_NOT_PROPAGATE_NAN,
                                      c.window_h,
                                      c.window_w,
                                      c.padding_h,
                                      c.padding_w,
                                      c.stride_h,
                                      c.stride_w),
          "set the pooling descriptor");
    checkCudnn(cudnnCreateTensorDescriptor(&xDescriptor), "create the input descriptor");
    checkCudnn(cudnnSetTensor4dDescriptor(xDescriptor, CUDNN_TENSOR_NHWC, cudnnTypeOf(dtype), batch, c.channels, c.height, c.width),
          "set the input descriptor");
    int outN = 0, outC = 0, outH = 0, outW = 0;
    checkCudnn(cudnnGetPooling2dForwardOutputDim(pooling, xDescriptor, &outN, &outC, &outH, &outW), "the output's dimensions");
    checkCudnn(cudnnCreateTensorDescriptor(&yDescriptor), "create the output descriptor");
    checkCudnn(cudnnSetTensor4dDescriptor(yDescriptor, CUDNN_TENSOR_NHWC, cudnnTypeOf(dtype), batch, c.channels, outH, outW),
          "set the output descriptor");

    const std::vector<uint64_t> xDims{o.batch, static_cast<uint64_t>(c.height), static_cast<uint64_t>(c.width), static_cast<uint64_t>(c.channels)};
    const std::vector<uint64_t> yDims{o.batch, static_cast<uint64_t>(outH), static_cast<uint64_t>(outW), static_cast<uint64_t>(c.channels)};
    const uint64_t xElements = xDims[0] * xDims[1] * xDims[2] * xDims[3];
    const uint64_t yElements = yDims[0] * yDims[1] * yDims[2] * yDims[3];
    const uint64_t xBytes = xElements * elementBytes, yBytes = yElements * elementBytes;
    const uint64_t sets = std::clamp<uint64_t>((1ULL << 30) / xBytes + 1, 2, 64);

    // The roofs: x * 1.25 over as many elements as read and written are the pass's traffic.
    const uint64_t forwardRoofElements = (xElements + yElements) / 2;
    const uint64_t backwardRoofElements = c.max ? (2 * xElements + yElements) / 2 : forwardRoofElements;
    const Expression in = Expression::input("x", dtype, dtype);
    FusedEquation move = FusedEquation::compile(Expression::outputs({{"y", (in * Expression(1.25)).withOutputDType(dtype)}}).physicalOutputs(), 0);

    const Tensor xHost = filledHostTensor(dtype, xDims, 1, false);
    const Tensor dyHost = filledHostTensor(dtype, yDims, 2, true);
    std::vector<Tensor> xs, ys, dys, dxs, roofIn, roofOut;
    std::vector<std::unique_ptr<StampedExecutionPlan>> plans;
    Candidate forward{"forward"}, backward{"backward"}, forwardRoof{"forward roof"}, backwardRoof{"backward roof"};
    // The prototype kernels: where a pixel's channels are whole 16-byte vectors.
    const bool thor = (static_cast<uint64_t>(c.channels) * elementBytes) % 16 == 0;
    const PoolingPrototype::Element element = dtype == DataType::FP32   ? PoolingPrototype::Element::FP32
                                              : dtype == DataType::BF16 ? PoolingPrototype::Element::BF16
                                                                        : PoolingPrototype::Element::FP16;
    const PoolingPrototype::Geometry geometry{static_cast<uint32_t>(o.batch),
                                              static_cast<uint32_t>(c.height),
                                              static_cast<uint32_t>(c.width),
                                              static_cast<uint32_t>(outH),
                                              static_cast<uint32_t>(outW),
                                              static_cast<uint32_t>(static_cast<uint64_t>(c.channels) * elementBytes / 16),
                                              static_cast<uint32_t>(c.window_h),
                                              static_cast<uint32_t>(c.window_w),
                                              static_cast<uint32_t>(c.stride_h),
                                              static_cast<uint32_t>(c.stride_w),
                                              static_cast<uint32_t>(c.padding_h),
                                              static_cast<uint32_t>(c.padding_w)};
    const bool tiled = PoolingPrototype::tiled(geometry);
    const bool twoLaunches = thor && c.max && !tiled;
    std::vector<Tensor> thorYs, thorDxs, places;
    Candidate thorForward{"thor forward"}, thorBackward{"thor backward"}, thorPlaces{"thor places"}, thorGather{"thor gather"};
    Candidate thorForwardPlaces{"thor forward + places"};
    // The library's kernels (PoolingKernels.h): the JIT kernels a layer launches, at any channel count. The plain
    // forward, a training pass's forward where it is another (it keeps the places), and the backward.
    PoolingShape shape;
    shape.kind = c.max ? PoolingKind::Max : PoolingKind::Average;
    shape.setDTypes(dtype);
    shape.batch = o.batch;
    shape.channels = static_cast<uint64_t>(c.channels);
    shape.rank = 2;
    shape.input = {static_cast<uint64_t>(c.height), static_cast<uint64_t>(c.width), 1};
    shape.output = {static_cast<uint64_t>(outH), static_cast<uint64_t>(outW), 1};
    shape.window = {static_cast<uint64_t>(c.window_h), static_cast<uint64_t>(c.window_w), 1};
    shape.stride = {static_cast<uint64_t>(c.stride_h), static_cast<uint64_t>(c.stride_w), 1};
    shape.padBefore = {static_cast<uint64_t>(c.padding_h), static_cast<uint64_t>(c.padding_w), 0};
    const bool library = poolingKernelsCover(shape);
    const bool libraryKeepsPlaces = library && poolingKeepsPlaces(shape);
    std::unique_ptr<PoolingForwardKernel> libraryInference, libraryTraining;
    std::unique_ptr<PoolingBackwardKernel> libraryGradient;
    if (library) {
        libraryInference = std::make_unique<PoolingForwardKernel>(shape, false, 0);
        if (libraryKeepsPlaces) libraryTraining = std::make_unique<PoolingForwardKernel>(shape, true, 0);
        libraryGradient = std::make_unique<PoolingBackwardKernel>(shape, 0);
    }
    std::vector<Tensor> libraryYs, libraryDxs, libraryPlaces;
    Candidate libraryForward{"library forward"}, libraryTrainingForward{"library training forward"}, libraryBackward{"library backward"};
    // Windows that tile the map: a reduction over each. One window is the global average, a mean over the two axes.
    const bool global = !c.max && outH == 1 && outW == 1 && c.window_h == c.height && c.window_w == c.width;
    bool tiles = global || (c.padding_h == 0 && c.padding_w == 0 && c.stride_h == c.window_h && c.stride_w == c.window_w && outH * c.window_h == c.height &&
                            outW * c.window_w == c.width);
    std::unique_ptr<FusedEquation> mean;
    std::vector<Tensor> meanYs;
    Candidate reducer{"reducer"};
    std::string reducerRefused;
    const float one = 1.0f, zero = 0.0f;  // the layer's ALPHA_NO_SCALE and BETA_CLEAR
    const cudnnHandle_t handle = stream.getCudnnHandle();
    for (uint64_t set = 0; set < sets; ++set) {
        xs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
        ys.emplace_back(gpu, TensorDescriptor(dtype, yDims));
        dys.emplace_back(gpu, TensorDescriptor(dtype, yDims));
        dxs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
        xs.back().copyFromAsync(xHost, stream);
        dys.back().copyFromAsync(dyHost, stream);
        void* const x = xs.back().getMemPtr();
        void* const y = ys.back().getMemPtr();
        void* const dy = dys.back().getMemPtr();
        void* const dx = dxs.back().getMemPtr();
        // Pooling::infer and Pooling::backProp.
        forward.launches.push_back(
            [=]() { checkCudnn(cudnnPoolingForward(handle, pooling, &one, xDescriptor, x, &zero, yDescriptor, y), "cudnnPoolingForward"); });
        backward.launches.push_back([=]() {
            checkCudnn(cudnnPoolingBackward(handle, pooling, &one, yDescriptor, y, yDescriptor, dy, xDescriptor, x, &zero, xDescriptor, dx),
                  "cudnnPoolingBackward");
        });
        const auto roof = [&](uint64_t elements, Candidate& candidate) {
            roofIn.emplace_back(gpu, TensorDescriptor(dtype, {elements}));
            roofOut.emplace_back(gpu, TensorDescriptor(dtype, {elements}));
            check(cudaMemsetAsync(roofIn.back().getMemPtr(), 0, elements * elementBytes, stream.getStream()), "clear a roof input");
            const std::unordered_map<std::string, Tensor> inputs{{"x", roofIn.back()}};
            const std::unordered_map<std::string, TensorScalarBinding> none;
            plans.push_back(std::make_unique<StampedExecutionPlan>(move.stamp(inputs, stream, none, {{"y", roofOut.back()}})));
            StampedExecutionPlan* plan = plans.back().get();
            candidate.launches.push_back([plan]() { plan->run(); });
        };
        roof(forwardRoofElements, forwardRoof);
        if (c.max) roof(backwardRoofElements, backwardRoof);
        if (thor) {
            thorYs.emplace_back(gpu, TensorDescriptor(dtype, yDims));
            thorDxs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
            void* const thorY = thorYs.back().getMemPtr();
            void* const thorDx = thorDxs.back().getMemPtr();
            const cudaStream_t cudaStream = stream.getStream();
            thorForward.launches.push_back(
                [=]() { check(PoolingPrototype::launchForward(element, c.max, x, thorY, geometry, cudaStream), "the prototype forward"); });
            if (tiled) {
                thorBackward.launches.push_back([=]() {
                    check(PoolingPrototype::launchBackwardTiled(element, c.max, x, dy, thorDx, geometry, cudaStream), "the prototype tiled backward");
                });
            } else if (!c.max) {
                thorBackward.launches.push_back(
                    [=]() { check(PoolingPrototype::launchBackwardAverage(element, dy, thorDx, geometry, cudaStream), "the prototype average backward"); });
            } else {
                places.emplace_back(gpu, TensorDescriptor(DataType::UINT8, yDims));
                void* const place = places.back().getMemPtr();
                thorPlaces.launches.push_back(
                    [=]() { check(PoolingPrototype::launchArgmax(element, x, place, geometry, cudaStream), "the prototype places"); });
                thorGather.launches.push_back([=]() {
                    check(PoolingPrototype::launchBackwardMaxFromIndex(element, place, dy, thorDx, geometry, cudaStream), "the prototype gather");
                });
                thorForwardPlaces.launches.push_back([=]() {
                    check(PoolingPrototype::launchForwardMaxWithPlaces(element, x, thorY, place, geometry, cudaStream),
                          "the prototype forward with places");
                });
            }
        }
        if (library) {
            libraryYs.emplace_back(gpu, TensorDescriptor(dtype, yDims));
            libraryDxs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
            std::optional<Tensor> kept;
            if (libraryKeepsPlaces) {
                libraryPlaces.emplace_back(gpu, TensorDescriptor(poolingPlacesDType(shape), {poolingOutputElements(shape)}));
                kept = libraryPlaces.back();
            }
            const Tensor xTensor = xs.back(), dyTensor = dys.back(), yTensor = libraryYs.back(), dxTensor = libraryDxs.back();
            const PoolingForwardKernel* const inference = libraryInference.get();
            const PoolingForwardKernel* const training = libraryTraining.get();
            const PoolingBackwardKernel* const gradient = libraryGradient.get();
            libraryForward.launches.push_back([=]() { inference->launch(xTensor, yTensor, std::nullopt, stream); });
            if (libraryKeepsPlaces) libraryTrainingForward.launches.push_back([=]() { training->launch(xTensor, yTensor, kept, stream); });
            const std::optional<Tensor> read = gradient->readsInput() ? std::optional<Tensor>(xTensor) : std::nullopt;
            libraryBackward.launches.push_back([=]() { gradient->launch(read, kept, dyTensor, dxTensor, stream); });
        }
    }
    if (tiles) {
        // Stamped apart from the rest, so a reduction the reducer does not take costs this row its line and nothing else.
        try {
            const auto u = [](auto extent) { return static_cast<uint64_t>(extent); };
            const Expression windows = in.reshape({o.batch, u(outH), u(c.window_h), u(outW), u(c.window_w), u(c.channels)});
            const Expression reduced = global ? in.reduce_mean({1, 2}) : c.max ? windows.reduce_max({2, 4}) : windows.reduce_mean({2, 4});
            mean = std::make_unique<FusedEquation>(
                FusedEquation::compile(Expression::outputs({{"y", reduced.withOutputDType(dtype).reshape(yDims)}}).physicalOutputs(), 0));
            for (uint64_t set = 0; set < sets; ++set) {
                meanYs.emplace_back(gpu, TensorDescriptor(dtype, yDims));
                const std::unordered_map<std::string, Tensor> inputs{{"x", xs[set]}};
                const std::unordered_map<std::string, TensorScalarBinding> none;
                plans.push_back(std::make_unique<StampedExecutionPlan>(mean->stamp(inputs, stream, none, {{"y", meanYs.back()}})));
                StampedExecutionPlan* plan = plans.back().get();
                reducer.launches.push_back([plan]() { plan->run(); });
            }
        } catch (const std::exception& e) {
            reducerRefused = e.what();
            reducer.launches.clear();
            tiles = false;
        }
    }
    // The mean's gradient, dy / positions at every input position. Stamped apart again: a refusal costs its line.
    std::unique_ptr<FusedEquation> meanBackward;
    std::vector<Tensor> meanDxs;
    Candidate reducerBackward{"reducer backward"};
    std::string reducerBackwardRefused;
    if (tiles && !c.max) {
        try {
            meanBackward = std::make_unique<FusedEquation>(mean->compileBackward({"x"}, "dy"));
            if (meanBackward->requiresForwardExecutionForBackward()) throw std::runtime_error("the mean's backward asks for its forward");
            for (uint64_t set = 0; set < sets; ++set) {
                meanDxs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
                const std::unordered_map<std::string, Tensor> inputs{{"x", xs[set]}, {"dy", dys[set]}};
                const std::unordered_map<std::string, TensorScalarBinding> none;
                plans.push_back(std::make_unique<StampedExecutionPlan>(meanBackward->stamp(inputs, stream, none, {{"x_grad", meanDxs.back()}})));
                StampedExecutionPlan* plan = plans.back().get();
                reducerBackward.launches.push_back([plan]() { plan->run(); });
            }
        } catch (const std::exception& e) {
            reducerBackwardRefused = e.what();
            reducerBackward.launches.clear();
        }
    }
    // The same pooling as an expression (Expression::maxPool, Expression::averagePool): the stage a plan runs, which is
    // what a layer's forward and backward are. The plain forward's plan, and a training pair: where the backward reads the
    // places its forward keeps, the forward stamped with it; else the plain forward and the backward alone.
    std::unique_ptr<FusedEquation> pooled, pooledBackward;
    std::vector<Tensor> expressionYs, expressionDxs;
    Candidate expressionForward{"expression forward"}, expressionTrainingForward{"expression training forward"};
    Candidate expressionBackward{"expression backward"};
    bool expression = true, expressionKeepsPlaces = false;
    std::string expressionRefused;
    try {
        const std::vector<uint64_t> window{static_cast<uint64_t>(c.window_h), static_cast<uint64_t>(c.window_w)};
        const std::vector<uint64_t> stride{static_cast<uint64_t>(c.stride_h), static_cast<uint64_t>(c.stride_w)};
        const std::vector<uint64_t> padding{static_cast<uint64_t>(c.padding_h), static_cast<uint64_t>(c.padding_w)};
        const Expression y = c.max ? in.maxPool(window, stride, padding, padding) : in.averagePool(window, stride, padding, padding);
        pooled = std::make_unique<FusedEquation>(FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0));
        pooledBackward = std::make_unique<FusedEquation>(pooled->compileBackward({"x"}, "dy"));
        expressionKeepsPlaces = pooledBackward->requiresForwardExecutionForBackward();
        const std::unordered_map<std::string, TensorScalarBinding> none;
        const auto keep = [&](StampedExecutionPlan&& plan) {
            plans.push_back(std::make_unique<StampedExecutionPlan>(std::move(plan)));
            return plans.back().get();
        };
        for (uint64_t set = 0; set < sets; ++set) {
            expressionYs.emplace_back(gpu, TensorDescriptor(dtype, yDims));
            expressionDxs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
            const std::unordered_map<std::string, Tensor> forwardInputs{{"x", xs[set]}};
            const std::unordered_map<std::string, Tensor> backwardInputs{{"x", xs[set]}, {"dy", dys[set]}};
            StampedExecutionPlan* const plain = keep(pooled->stamp(forwardInputs, stream, none, {{"y", expressionYs.back()}}));
            expressionForward.launches.push_back([plain]() { plain->run(); });
            if (expressionKeepsPlaces) {
                std::pair<StampedExecutionPlan, StampedExecutionPlan> pair =
                    pooledBackward->stampForwardBackwardPair(backwardInputs, stream, none, {{"x_grad", expressionDxs.back()}});
                StampedExecutionPlan* const training = keep(std::move(pair.first));
                StampedExecutionPlan* const gradient = keep(std::move(pair.second));
                expressionTrainingForward.launches.push_back([training]() { training->run(); });
                expressionBackward.launches.push_back([gradient]() { gradient->run(); });
            } else {
                StampedExecutionPlan* const gradient =
                    keep(pooledBackward->stamp(backwardInputs, stream, none, {{"x_grad", expressionDxs.back()}}));
                expressionBackward.launches.push_back([gradient]() { gradient->run(); });
            }
        }
    } catch (const std::exception& e) {
        expressionRefused = e.what();
        expression = false;
    }
    stream.synchronize();

    // Set 0's first image: the forward against the host, and where the backward put the output's gradients.
    forward.launches[0]();
    backward.launches[0]();
    const uint64_t xImage = xElements / o.batch, yImage = yElements / o.batch;
    const std::vector<uint8_t> x0 = firstImage(xs[0], xImage * elementBytes, stream);
    const std::vector<uint8_t> y0 = firstImage(ys[0], yImage * elementBytes, stream);
    const std::vector<uint8_t> dy0 = firstImage(dys[0], yImage * elementBytes, stream);
    const std::vector<uint8_t> dx0 = firstImage(dxs[0], xImage * elementBytes, stream);
    uint64_t mismatches = 0;
    double worstError = 0.0;
    for (int oh = 0; oh < outH; ++oh) {
        for (int ow = 0; ow < outW; ++ow) {
            for (int ch = 0; ch < c.channels; ++ch) {
                double sum = 0.0, most = -1e30;
                int count = 0;
                for (int r = 0; r < c.window_h; ++r) {
                    for (int s = 0; s < c.window_w; ++s) {
                        const int h = oh * c.stride_h - c.padding_h + r, w = ow * c.stride_w - c.padding_w + s;
                        if (h < 0 || w < 0 || h >= c.height || w >= c.width) continue;
                        const double v = valueAt(x0.data(), (static_cast<uint64_t>(h) * c.width + w) * c.channels + ch, dtype);
                        sum += v;
                        most = std::max(most, v);
                        ++count;
                    }
                }
                const double expected = c.max ? most : sum / std::max(count, 1);
                const double actual = valueAt(y0.data(), (static_cast<uint64_t>(oh) * outW + ow) * c.channels + ch, dtype);
                // A maximum is one of the inputs, exactly. An average's sum may be kept in the tensors' type: a quarter
                // is far inside a wrong window's error and outside a 16-bit sum's rounding at these values.
                const double tolerance = c.max ? 0.0 : (dtype == DataType::FP32 ? 1e-4 : 0.25);
                worstError = std::max(worstError, std::fabs(actual - expected));
                mismatches += !(std::fabs(actual - expected) <= tolerance);
            }
        }
    }
    double dySum = 0.0, dxSum = 0.0;
    for (uint64_t i = 0; i < yImage; ++i) dySum += valueAt(dy0.data(), i, dtype);
    for (uint64_t i = 0; i < xImage; ++i) dxSum += valueAt(dx0.data(), i, dtype);

    // The prototype's y and dx against cuDNN's, the first image: elements further apart than one rounding of the type
    // (none apart at all for a maximum and its gradient, unless the two give a tied maximum's to different inputs).
    uint64_t thorYDiffers = 0, thorDxDiffers = 0;
    double thorDxWorst = 0.0;
    if (thor) {
        thorForward.launches[0]();
        if (twoLaunches) {
            // The y and the dx read below are the forward with places' and the gather's from its places.
            thorPlaces.launches[0]();
            thorForwardPlaces.launches[0]();
            thorGather.launches[0]();
        } else {
            thorBackward.launches[0]();
        }
        const std::vector<uint8_t> thorY0 = firstImage(thorYs[0], yImage * elementBytes, stream);
        const std::vector<uint8_t> thorDx0 = firstImage(thorDxs[0], xImage * elementBytes, stream);
        const double rounding = dtype == DataType::FP32 ? 1e-5 : 1.0 / 64.0;
        for (uint64_t i = 0; i < yImage; ++i) {
            const double a = valueAt(thorY0.data(), i, dtype), b = valueAt(y0.data(), i, dtype);
            thorYDiffers += !(std::fabs(a - b) <= (c.max ? 0.0 : rounding * (1.0 + std::fabs(b))));
        }
        for (uint64_t i = 0; i < xImage; ++i) {
            const double a = valueAt(thorDx0.data(), i, dtype), b = valueAt(dx0.data(), i, dtype);
            thorDxDiffers += !(std::fabs(a - b) <= rounding * (1.0 + std::fabs(b)));
            thorDxWorst = std::max(thorDxWorst, std::fabs(a - b));
        }
    }
    // The library's against cuDNN's the same way: the inference forward's y, the training forward's, and the backward's dx.
    uint64_t libraryYDiffers = 0, libraryDxDiffers = 0;
    if (library) {
        const double rounding = dtype == DataType::FP32 ? 1e-5 : 1.0 / 64.0;
        const auto yDiffers = [&]() {
            const std::vector<uint8_t> libraryY0 = firstImage(libraryYs[0], yImage * elementBytes, stream);
            uint64_t differs = 0;
            for (uint64_t i = 0; i < yImage; ++i) {
                const double a = valueAt(libraryY0.data(), i, dtype), b = valueAt(y0.data(), i, dtype);
                differs += !(std::fabs(a - b) <= (c.max ? 0.0 : rounding * (1.0 + std::fabs(b))));
            }
            return differs;
        };
        libraryForward.launches[0]();
        libraryYDiffers = yDiffers();
        if (libraryKeepsPlaces) {
            check(cudaMemsetAsync(libraryYs[0].getMemPtr(), 0, yBytes, stream.getStream()), "clear the library's y");
            libraryTrainingForward.launches[0]();
            libraryYDiffers += yDiffers();
        }
        libraryBackward.launches[0]();
        const std::vector<uint8_t> libraryDx0 = firstImage(libraryDxs[0], xImage * elementBytes, stream);
        for (uint64_t i = 0; i < xImage; ++i) {
            const double a = valueAt(libraryDx0.data(), i, dtype), b = valueAt(dx0.data(), i, dtype);
            libraryDxDiffers += !(std::fabs(a - b) <= rounding * (1.0 + std::fabs(b)));
        }
    }
    // The expression's against cuDNN's: the plain forward's y and the backward's dx (after its own forward, where it is
    // stamped with one).
    uint64_t expressionYDiffers = 0, expressionDxDiffers = 0;
    if (expression) {
        const double rounding = dtype == DataType::FP32 ? 1e-5 : 1.0 / 64.0;
        expressionForward.launches[0]();
        const std::vector<uint8_t> expressionY0 = firstImage(expressionYs[0], yImage * elementBytes, stream);
        for (uint64_t i = 0; i < yImage; ++i) {
            const double a = valueAt(expressionY0.data(), i, dtype), b = valueAt(y0.data(), i, dtype);
            expressionYDiffers += !(std::fabs(a - b) <= (c.max ? 0.0 : rounding * (1.0 + std::fabs(b))));
        }
        if (expressionKeepsPlaces) expressionTrainingForward.launches[0]();
        expressionBackward.launches[0]();
        const std::vector<uint8_t> expressionDx0 = firstImage(expressionDxs[0], xImage * elementBytes, stream);
        for (uint64_t i = 0; i < xImage; ++i) {
            const double a = valueAt(expressionDx0.data(), i, dtype), b = valueAt(dx0.data(), i, dtype);
            expressionDxDiffers += !(std::fabs(a - b) <= rounding * (1.0 + std::fabs(b)));
        }
    }
    uint64_t reducerDiffers = 0;
    if (tiles) {
        reducer.launches[0]();
        const std::vector<uint8_t> mean0 = firstImage(meanYs[0], yImage * elementBytes, stream);
        for (uint64_t i = 0; i < yImage; ++i) {
            const double a = valueAt(mean0.data(), i, dtype), b = valueAt(y0.data(), i, dtype);
            reducerDiffers += !(std::fabs(a - b) <= (dtype == DataType::FP32 ? 1e-5 : 1.0 / 64.0) * (1.0 + std::fabs(b)));
        }
    }
    uint64_t reducerDxDiffers = 0;
    if (!reducerBackward.launches.empty()) {
        reducerBackward.launches[0]();
        const std::vector<uint8_t> meanDx0 = firstImage(meanDxs[0], xImage * elementBytes, stream);
        for (uint64_t i = 0; i < xImage; ++i) {
            const double a = valueAt(meanDx0.data(), i, dtype), b = valueAt(dx0.data(), i, dtype);
            reducerDxDiffers += !(std::fabs(a - b) <= (dtype == DataType::FP32 ? 1e-5 : 1.0 / 64.0) * (1.0 + std::fabs(b)));
        }
    }

    std::vector<Candidate*> candidates{&forward, &forwardRoof, &backward};
    if (c.max) candidates.push_back(&backwardRoof);
    if (thor) {
        candidates.push_back(&thorForward);
        if (twoLaunches) {
            candidates.push_back(&thorPlaces);
            candidates.push_back(&thorForwardPlaces);
            candidates.push_back(&thorGather);
        } else {
            candidates.push_back(&thorBackward);
        }
    }
    if (library) {
        candidates.push_back(&libraryForward);
        if (libraryKeepsPlaces) candidates.push_back(&libraryTrainingForward);
        candidates.push_back(&libraryBackward);
    }
    if (expression) {
        candidates.push_back(&expressionForward);
        if (expressionKeepsPlaces) candidates.push_back(&expressionTrainingForward);
        candidates.push_back(&expressionBackward);
    }
    if (tiles) candidates.push_back(&reducer);
    if (!reducerBackward.launches.empty()) candidates.push_back(&reducerBackward);
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start), "create event");
    check(cudaEventCreate(&stop), "create event");
    for (Candidate* candidate : candidates) {
        for (auto& launch : candidate->launches) launch();  // loads each kernel and touches every tensor
    }
    stream.synchronize();
    for (int sample = 0; sample < o.samples + 2; ++sample) {
        for (Candidate* candidate : candidates) {
            check(cudaEventRecord(start, stream.getStream()), "record start");
            for (auto& launch : candidate->launches) launch();
            check(cudaEventRecord(stop, stream.getStream()), "record stop");
            check(cudaEventSynchronize(stop), "sync stop");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
            if (sample >= 2) candidate->samplesUs.push_back(1000.0 * ms / static_cast<double>(sets));
        }
    }
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);

    const double forwardUs = forward.median(), forwardRoofUs = forwardRoof.median(), backwardUs = backward.median();
    const double backwardRoofUs = c.max ? backwardRoof.median() : forwardRoofUs;
    const double forwardGBs = static_cast<double>(xBytes + yBytes) / (forwardUs * 1e3);
    char worst[32];
    std::snprintf(worst, sizeof(worst), " (worst error %.2g)", worstError);
    const std::string checked = (mismatches == 0 ? std::string("ok") : std::to_string(mismatches) + " MISMATCHES") + worst;
    std::printf("%-46s %-4s %3dx%-3d out, sets %-2llu | forward %9.2f us, roof %9.2f, of roof %5.2f, %7.1f GB/s | backward %9.2f us, "
                "roof %9.2f, of roof %5.2f | forward == host: %s, sum(dx)/sum(dy) %.4f\n",
                c.name, dtypeName.c_str(), outH, outW, static_cast<unsigned long long>(sets), forwardUs, forwardRoofUs, forwardRoofUs / forwardUs,
                forwardGBs, backwardUs, backwardRoofUs, backwardRoofUs / backwardUs, checked.c_str(), dxSum / dySum);
    double thorForwardUs = 0.0, thorBackwardUs = 0.0, thorPlacesUs = 0.0, thorGatherUs = 0.0, thorForwardPlacesUs = 0.0, reducerUs = 0.0;
    double reducerBackwardUs = 0.0;
    if (thor) {
        thorForwardUs = thorForward.median();
        if (twoLaunches) {
            thorPlacesUs = thorPlaces.median();
            thorGatherUs = thorGather.median();
            thorBackwardUs = thorPlacesUs + thorGatherUs;
        } else {
            thorBackwardUs = thorBackward.median();
        }
        char parts[96] = "";
        if (twoLaunches) std::snprintf(parts, sizeof(parts), " (places %.2f + gather %.2f)", thorPlacesUs, thorGatherUs);
        std::printf("    prototype: forward %9.2f us, of roof %5.2f, cuDNN / it %5.2f | backward %9.2f us%s, of roof %5.2f, cuDNN / it %5.2f | "
                    "against cuDNN: y differs at %llu, dx at %llu (worst %.2g)\n",
                    thorForwardUs, forwardRoofUs / thorForwardUs, forwardUs / thorForwardUs, thorBackwardUs, parts, backwardRoofUs / thorBackwardUs,
                    backwardUs / thorBackwardUs, static_cast<unsigned long long>(thorYDiffers), static_cast<unsigned long long>(thorDxDiffers),
                    thorDxWorst);
        if (twoLaunches) {
            // A training step three ways: cuDNN's; the prototype finding the places again in its backward; the prototype's
            // forward keeping them.
            thorForwardPlacesUs = thorForwardPlaces.median();
            std::printf("    a step: cuDNN %9.2f us | prototype, places found again %9.2f | prototype, places kept %9.2f (forward with "
                        "places %.2f + gather %.2f)\n",
                        forwardUs + backwardUs, thorForwardUs + thorBackwardUs, thorForwardPlacesUs + thorGatherUs, thorForwardPlacesUs,
                        thorGatherUs);
        }
    } else {
        std::printf("    prototype: not run (a pixel's channels are not whole 16-byte vectors)\n");
    }
    // The library's kernels: each pass against its roof, cuDNN's and the prototype's; and a training step.
    double libraryForwardUs = 0.0, libraryTrainingForwardUs = 0.0, libraryBackwardUs = 0.0;
    if (library) {
        libraryForwardUs = libraryForward.median();
        libraryTrainingForwardUs = libraryKeepsPlaces ? libraryTrainingForward.median() : libraryForwardUs;
        libraryBackwardUs = libraryBackward.median();
        // The prototype's pass of the same kind: its forward keeping the places and its gather, where the library keeps them.
        const double prototypeForwardUs = thor ? thorForwardUs : 0.0;
        const double prototypeTrainingUs = !thor ? 0.0 : twoLaunches ? thorForwardPlacesUs : thorForwardUs;
        const double prototypeBackwardUs = !thor ? 0.0 : twoLaunches ? thorGatherUs : thorBackwardUs;
        std::printf("    library:   forward %9.2f us, of roof %5.2f, cuDNN / it %5.2f, prototype / it %5.2f | training forward%s %9.2f us, "
                    "prototype / it %5.2f | backward %9.2f us, of roof %5.2f, cuDNN / it %5.2f, prototype / it %5.2f | against cuDNN: "
                    "y differs at %llu, dx at %llu\n",
                    libraryForwardUs, forwardRoofUs / libraryForwardUs, forwardUs / libraryForwardUs, prototypeForwardUs / libraryForwardUs,
                    libraryKeepsPlaces ? " (keeps places)" : "", libraryTrainingForwardUs, prototypeTrainingUs / libraryTrainingForwardUs,
                    libraryBackwardUs, backwardRoofUs / libraryBackwardUs, backwardUs / libraryBackwardUs, prototypeBackwardUs / libraryBackwardUs,
                    static_cast<unsigned long long>(libraryYDiffers), static_cast<unsigned long long>(libraryDxDiffers));
        std::printf("    a step: cuDNN %9.2f us | library %9.2f, cuDNN / it %5.2f\n", forwardUs + backwardUs,
                    libraryTrainingForwardUs + libraryBackwardUs, (forwardUs + backwardUs) / (libraryTrainingForwardUs + libraryBackwardUs));
    } else {
        std::printf("    library:   not run (the kernels do not take the shape)\n");
    }
    // The expression's plans against the library's launches of the same kernels: what a stage adds.
    double expressionForwardUs = 0.0, expressionTrainingForwardUs = 0.0, expressionBackwardUs = 0.0;
    if (expression) {
        expressionForwardUs = expressionForward.median();
        expressionTrainingForwardUs = expressionKeepsPlaces ? expressionTrainingForward.median() : expressionForwardUs;
        expressionBackwardUs = expressionBackward.median();
        const auto ofLibrary = [&](double libraryUs, double us) { return library ? libraryUs / us : 0.0; };
        std::printf("    expression: forward %9.2f us, library / it %5.2f | training forward%s %9.2f us, library / it %5.2f | backward "
                    "%9.2f us, library / it %5.2f | a step %9.2f us, cuDNN / it %5.2f | against cuDNN: y differs at %llu, dx at %llu\n",
                    expressionForwardUs, ofLibrary(libraryForwardUs, expressionForwardUs), expressionKeepsPlaces ? " (keeps places)" : "",
                    expressionTrainingForwardUs, ofLibrary(libraryTrainingForwardUs, expressionTrainingForwardUs), expressionBackwardUs,
                    ofLibrary(libraryBackwardUs, expressionBackwardUs), expressionTrainingForwardUs + expressionBackwardUs,
                    (forwardUs + backwardUs) / (expressionTrainingForwardUs + expressionBackwardUs),
                    static_cast<unsigned long long>(expressionYDiffers), static_cast<unsigned long long>(expressionDxDiffers));
    } else {
        std::printf("    expression: not run (%s)\n", expressionRefused.c_str());
    }
    if (!reducerRefused.empty()) std::printf("    as a reduction over each window: not run (%s)\n", reducerRefused.c_str());
    if (tiles) {
        reducerUs = reducer.median();
        std::printf("    as a reduction over each window (Expression::%s): forward %9.2f us, of roof %5.2f, cuDNN / it %5.2f, library / it %5.2f | "
                    "against cuDNN: y differs at %llu\n",
                    c.max ? "reduce_max" : "reduce_mean", reducerUs, forwardRoofUs / reducerUs, forwardUs / reducerUs, libraryForwardUs / reducerUs,
                    static_cast<unsigned long long>(reducerDiffers));
        if (!reducerBackward.launches.empty()) {
            reducerBackwardUs = reducerBackward.median();
            std::printf("    the mean's gradient: backward %9.2f us, of roof %5.2f, cuDNN / it %5.2f, library / it %5.2f | step %9.2f us, "
                        "cuDNN / it %5.2f | against cuDNN: dx differs at %llu\n",
                        reducerBackwardUs, backwardRoofUs / reducerBackwardUs, backwardUs / reducerBackwardUs, libraryBackwardUs / reducerBackwardUs,
                        reducerUs + reducerBackwardUs,
                        (forwardUs + backwardUs) / (reducerUs + reducerBackwardUs), static_cast<unsigned long long>(reducerDxDiffers));
        } else if (!c.max) {
            std::printf("    the mean's gradient: not run (%s)\n", reducerBackwardRefused.c_str());
        }
    }
    std::fflush(stdout);
    if (csv != nullptr) {
        std::fprintf(csv,
                     "\"%s\",%s,%llu,%d,%d,%d,%d,%d,%llu,%.3f,%.3f,%.4f,%.3f,%.3f,%.4f,%llu,%.3g,%.5f,%.3f,%.3f,%.3f,%.3f,%llu,%llu,%.3g,%.3f,%.3f,%llu,"
                     "%.3f,%.3f,%.3f,%llu,%llu,%.3f,%.3f,%.3f,%llu,%llu,%.3f,%llu\n",
                     c.name,
                     dtypeName.c_str(),
                     static_cast<unsigned long long>(o.batch), c.height, c.width, c.channels, outH, outW, static_cast<unsigned long long>(sets),
                     forwardUs, forwardRoofUs, forwardRoofUs / forwardUs, backwardUs, backwardRoofUs, backwardRoofUs / backwardUs,
                     static_cast<unsigned long long>(mismatches), worstError, dxSum / dySum, thorForwardUs, thorBackwardUs, thorPlacesUs,
                     thorGatherUs,
                     static_cast<unsigned long long>(thorYDiffers), static_cast<unsigned long long>(thorDxDiffers), thorDxWorst,
                     thorForwardPlacesUs, reducerUs, static_cast<unsigned long long>(reducerDiffers), libraryForwardUs, libraryTrainingForwardUs,
                     libraryBackwardUs, static_cast<unsigned long long>(libraryYDiffers), static_cast<unsigned long long>(libraryDxDiffers),
                     expressionForwardUs, expressionTrainingForwardUs, expressionBackwardUs,
                     static_cast<unsigned long long>(expressionYDiffers), static_cast<unsigned long long>(expressionDxDiffers),
                     reducerBackwardUs, static_cast<unsigned long long>(reducerDxDiffers));
        std::fflush(csv);
    }

    plans.clear();
    stream.synchronize();
    checkCudnn(cudnnDestroyTensorDescriptor(yDescriptor), "destroy the output descriptor");
    checkCudnn(cudnnDestroyTensorDescriptor(xDescriptor), "destroy the input descriptor");
    checkCudnn(cudnnDestroyPoolingDescriptor(pooling), "destroy the pooling descriptor");
}

// ---- the kernels fused with their neighbours ----

void runFusedTable(const Options& o, Stream& stream) {
    using FusedKernelBenchmark::pointwise;
    std::FILE* const csv = o.csv.empty() ? nullptr : std::fopen((o.csv + ".fused.csv").c_str(), "w");
    FusedKernelBenchmark::printHeader(csv);
    for (const std::string& dtypeName : o.dtypes) {
        const DataType dtype = dtypeOf(dtypeName);
        for (const Case& c : cases()) {
            if (!o.cases.empty() && std::string(c.name).find(o.cases) == std::string::npos) continue;
            PoolingShape shape;
            shape.kind = c.max ? PoolingKind::Max : PoolingKind::Average;
            shape.setDTypes(dtype);
            shape.batch = o.batch;
            shape.channels = static_cast<uint64_t>(c.channels);
            shape.rank = 2;
            const int in[2] = {c.height, c.width}, window[2] = {c.window_h, c.window_w}, stride[2] = {c.stride_h, c.stride_w}, padding[2] = {c.padding_h, c.padding_w};
            bool tiles = true;
            for (size_t a = 0; a < 2; ++a) {
                shape.input[a] = static_cast<uint64_t>(in[a]);
                shape.window[a] = static_cast<uint64_t>(window[a]);
                shape.stride[a] = static_cast<uint64_t>(stride[a]);
                shape.padBefore[a] = static_cast<uint64_t>(padding[a]);
                shape.output[a] = poolingOutputExtent(shape.input[a], shape.window[a], shape.stride[a], shape.padBefore[a], shape.padBefore[a]);
                tiles = tiles && stride[a] == window[a] && padding[a] == 0 && shape.output[a] * shape.window[a] == shape.input[a];
            }
            if (tiles && !c.max) continue;  // the reducer's
            const bool places = poolingKeepsPlaces(shape), apart = poolingWindowsAreApart(shape);
            const uint64_t x = poolingInputElements(shape), y = poolingOutputElements(shape), size = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype));
            const uint64_t placesBytes = places ? y * static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(poolingPlacesDType(shape))) : 0;
            const auto row = [&](const std::string& kernels, const std::vector<FusableKernel>& sequence, size_t subject, uint64_t needed) {
                try {
                    FusedKernelBenchmark::print(FusedKernelBenchmark::run(sequence, subject, needed, dtype, o.samples, stream), dtypeName, c.name, o.batch, kernels, csv);
                } catch (const std::exception& e) {
                    std::printf("%-5s %-52s %-34s not run: %s\n", dtypeName.c_str(), c.name, kernels.c_str(), e.what());
                }
            };
            const FusableKernel activation = pointwise("activation", "{x} = {u} > 0.0f ? {u} : 0.0f;", {"u"}, "x", dtype, x);
            const FusableKernel scale = pointwise("scale", "{z} = {y} * 0.5f + 1.0f;", {"y"}, "z", dtype, y);
            const FusableKernel product = pointwise("product", "{dy} = {a} * {b};", {"a", "b"}, "dy", dtype, y);
            // Its operand is the pooling's x: another tensor only where the kernel does not read x.
            const FusableKernel gate = pointwise("gate", "{du} = {x} > 0.0f ? {dx} : 0.0f;", {"dx", "x"}, "du", dtype, x);
            const FusableKernel forward = PoolingForwardKernel::fusable(shape, "x", "y", std::nullopt);
            const FusableKernel backward = PoolingBackwardKernel::fusable(shape, c.max ? std::optional<std::string>(apart ? "x" : "places") : std::nullopt, "dy", "dx");
            row("forward + scale", {forward, scale}, 0, (x + y) * size);
            if (tiles) {
                row("activation + forward", {activation, forward}, 1, (x + y) * size);
                row("activation + forward + scale", {activation, forward, scale}, 1, (x + y) * size);
            }
            if (places) row("forward, places kept, + scale", {PoolingForwardKernel::fusable(shape, "x", "y", "places"), scale}, 0, (x + y) * size + placesBytes);
            row("backward + gate", {backward, gate}, 0, (2 * x + y) * size + placesBytes);
            if (apart) {
                row("product + backward", {product, backward}, 1, ((c.max ? 2 : 1) * x + 2 * y) * size);
                row("product + backward + gate", {product, backward, gate}, 1, (2 * x + 2 * y) * size);
            }
        }
    }
    if (csv != nullptr) std::fclose(csv);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        ScopedGpu scopedGpu(0);
        Stream stream(0);
        if (!o.alone) {
            if (o.fused) runFusedTable(o, stream);
            return 0;
        }
        std::FILE* csv = nullptr;
        if (!o.csv.empty()) {
            csv = std::fopen(o.csv.c_str(), "w");
            if (csv == nullptr) throw std::runtime_error("cannot write " + o.csv);
            std::fprintf(csv, "case,dtype,batch,height,width,channels,out_height,out_width,sets,forward_us,forward_roof_us,forward_of_roof,"
                              "backward_us,backward_roof_us,backward_of_roof,forward_mismatches,forward_worst_error,dx_sum_over_dy_sum,"
                              "prototype_forward_us,prototype_backward_us,prototype_places_us,prototype_gather_us,prototype_y_differs,"
                              "prototype_dx_differs,prototype_dx_worst,prototype_forward_places_us,reducer_forward_us,reducer_y_differs,"
                              "library_forward_us,library_training_forward_us,library_backward_us,library_y_differs,library_dx_differs,"
                              "expression_forward_us,expression_training_forward_us,expression_backward_us,expression_y_differs,"
                              "expression_dx_differs,reducer_backward_us,reducer_dx_differs\n");
        }
        std::printf("thor_pooling_benchmark: cuDNN pooling as the Pooling layer called it, batch %llu, median of %d samples\n",
                    static_cast<unsigned long long>(o.batch), o.samples);
        for (const std::string& dtype : o.dtypes) {
            for (const Case& c : cases()) {
                if (!o.cases.empty() && std::string(c.name).find(o.cases) == std::string::npos) continue;
                runCase(o, c, dtype, stream, csv);
            }
        }
        if (csv != nullptr) std::fclose(csv);
        if (o.fused) runFusedTable(o, stream);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_pooling_benchmark: %s\n", e.what());
        return 1;
    }
}
