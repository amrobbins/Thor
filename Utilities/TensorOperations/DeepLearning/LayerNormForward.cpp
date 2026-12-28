#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/DeepLearning/LayerNormForwardText.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ThorImplementation {
namespace {

using Form = LayerNormForwardKernelForm;
using KernelStitcher::KernelPort;
using KernelStitcher::KernelSource;
using KernelStitcher::PortAccess;

constexpr uint32_t kThreadsPerBlock = 256;
constexpr uint64_t kPacketBytes = 16;
constexpr uint32_t kMaxLanes = 32;
// A warp a row up to 8 packets a thread; from 257 packets a block a row. Until 2416 a warp took 16 packets a thread
// (up to 512 packets): that kernel held 105 (FP32), 106 (FP16) and 158 (BF16) registers a thread, and in the cache it
// ran behind the block form on longer rows (the 2413 sweep, 32 MB, us: BF16 2560 to 4096 features 17.3 to 19.0 against
// 13.5 at 5120; FP32 2048 14.9 against 12.5 at 2560; from DRAM all are equal).
constexpr uint32_t kMaxPacketsPerLane = 8;
constexpr uint64_t kMaxPackets = kMaxLanes * kMaxPacketsPerLane;
constexpr uint64_t kMaxRowBlockPackets = 16 * kThreadsPerBlock;
constexpr uint64_t kElementWarpRowMaxFeatures = 1024;
// The wide kernel reads a row three times, so the rows its blocks have in hand must stay in the cache between the
// reads: its launch is as many blocks as hold this many bytes of x (at least one an SM), each taking rows b, b + grid,
// ... The 2416 sweep (5090, FP32, 256 MB), a block a row at four resident an SM: 680 rows of 82 KB in hand (56 MB) ran
// at 0.67 of a copy's rate and 680 of 131 KB (89 MB) at 0.56, the later reads going back to DRAM. With 16 MiB in hand
// both ran at a copy's rate (the 2417 sweep: 564 -> 378 us and 664 -> 374).
constexpr uint64_t kWideRowsInHandBytes = uint64_t{16} << 20;
// ... but only for a launch the cache does not hold anyway: under this many bytes of x and y every row gets its own
// block, since no read leaves the cache and fewer blocks only wait. The 2417 sweep, FP32 at 32 MB (64 MB of x and y):
// 244 rows of 131 KB on the 170 blocks the bound above gives took 34.0 us against 24.5 a block a row, and 390 rows
// of 82 KB on 204 blocks 25.7 against 23.3. With a block a row (2419) the 244 rows took 23.7, and the 390, 50 more
// than the 340 resident blocks, 28.4: so a block a row up to the resident blocks, and past them the fewest whole rows
// a block that fit one wave (390 rows: 195 blocks of two). The crossover was not measured (64 MB of x and y favour
// a block a row, 512 MB the bound).
constexpr uint64_t kWideCacheHeldBytes = uint64_t{128} << 20;

uint64_t ceilDiv(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }

uint64_t elementBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP32:
            return 4;
        default:
            return 0;
    }
}

const char* elementType(DataType dtype) { return dtype == DataType::FP32 ? "float" : dtype == DataType::FP16 ? "__half" : "__nv_bfloat16"; }

bool isPacketForm(Form form) { return form == Form::RowPackets || form == Form::BlockPackets || form == Form::WidePackets; }

// aligned: every tensor to 16 bytes.
Form formFor(DataType input, DataType output, bool aligned, uint64_t features) {
    const uint64_t row_bytes = features * elementBytes(input);
    if (input != output || !aligned || row_bytes % kPacketBytes != 0)
        return features <= kElementWarpRowMaxFeatures ? Form::WarpElements : Form::BlockElements;
    const uint64_t packets = row_bytes / kPacketBytes;
    return packets <= kMaxPackets ? Form::RowPackets : packets <= kMaxRowBlockPackets ? Form::BlockPackets : Form::WidePackets;
}

bool aligned(const Tensor& input, const Tensor& output, const Tensor& scale, const std::optional<Tensor>& bias) {
    return input.isAligned(kPacketBytes) && output.isAligned(kPacketBytes) && scale.isAligned(kPacketBytes) &&
           (!bias.has_value() || bias->isAligned(kPacketBytes));
}

// Threads a row (RowPackets): the fewest that hold it at one packet each, up to a warp. Nine kernels a type: rows of up to
// 16 packets on 1, 2, 4, 8 or 16 threads, longer ones on a warp with 1, 2, 4 or 8 packets a thread.
uint32_t lanesFor(uint64_t packets) {
    uint32_t lanes = 1;
    while (lanes < kMaxLanes && lanes < packets) lanes *= 2;
    return lanes;
}

// Packets a thread holds, a power of two, where `threads` hold the row.
uint32_t packetsPerThread(uint64_t packets, uint32_t threads, uint32_t least) {
    uint32_t each = least;
    while (static_cast<uint64_t>(each) * threads < packets) each *= 2;
    return each;
}

// The kernel's text, its ports named x, y, scale, bias, meanOut and invStdOut; their tensors are the caller's to name.
KernelSource sourceOf(Form form, DataType input, DataType output, uint64_t rows, uint64_t features) {
    const std::string type = elementType(input);
    const uint64_t packets = features * elementBytes(input) / kPacketBytes;
    std::string name;
    std::vector<std::string> arguments;
    switch (form) {
        case Form::RowPackets: {
            const uint32_t lanes = lanesFor(packets);
            name = "normRowPackets";
            arguments = {type, std::to_string(lanes), std::to_string(packetsPerThread(packets, lanes, 1))};
            break;
        }
        case Form::BlockPackets:
            name = "normBlockPackets";
            arguments = {type, std::to_string(packetsPerThread(packets, kThreadsPerBlock, 2))};
            break;
        case Form::WidePackets:
            name = "normWidePackets";
            arguments = {type};
            break;
        default:
            name = "normElements";
            arguments = {type, elementType(output), form == Form::BlockElements ? "true" : "false"};
            break;
    }
    KernelSource source = annotatedKernel(thor::normforward::kHeaderSource, name, arguments);
    source.label = "row_norm_forward";
    source.channels = features;
    source.block_threads = kThreadsPerBlock;
    source.elements_per_slot = isPacketForm(form) ? static_cast<uint32_t>(kPacketBytes / elementBytes(input)) : 1;
    // Up to 119 registers a thread, and two blocks an SM in the widest forms.
    source.sensitive = true;
    const uint32_t alignment = isPacketForm(form) ? static_cast<uint32_t>(kPacketBytes) : 0;
    const bool reads_once = form == Form::RowPackets || form == Form::BlockPackets;
    source.inputs = {{"x", "x", input, reads_once ? PortAccess::Elementwise : PortAccess::Other, rows * features, alignment},
                     {"scale", "scale", DataType::FP32, PortAccess::Other, features, alignment},
                     {"bias", "bias", DataType::FP32, PortAccess::Other, features, alignment}};
    source.outputs = {{"y", "y", output, PortAccess::Elementwise, rows * features, alignment},
                      {"meanOut", "mean", DataType::FP32, PortAccess::Other, rows, 0},
                      {"invStdOut", "inv_std", DataType::FP32, PortAccess::Other, rows, 0}};
    for (const KernelStitcher::KernelParameter& parameter : source.parameters)
        if (parameter.type.find('*') == std::string::npos) source.scalars.push_back({parameter.type, parameter.name});
    return source;
}

// The wide form's blocks. While the cache holds the launch (kWideCacheHeldBytes): a block a row, or where the rows are more
// than the resident blocks, one wave of blocks with the same number of rows each (to one). Else as many blocks as keep
// their rows in the cache (kWideRowsInHandBytes).
uint64_t wideBlocks(uint64_t rows, uint64_t row_bytes, const DirectConv1dKernel& kernel) {
    if (rows < kWideCacheHeldBytes / (2 * row_bytes)) {
        const uint64_t resident = std::max<uint64_t>(kernel.resident_blocks, 1);
        return ceilDiv(rows, ceilDiv(rows, resident));
    }
    return std::min<uint64_t>(rows, std::max<uint64_t>(kernel.sm_count, kWideRowsInHandBytes / row_bytes));
}

// The launch rule: the blocks, and the values of the parameters after the pointers, in the order the form's kernel has them.
FusableLaunch launchOf(Form form,
                       DataType input,
                       uint64_t rows,
                       uint64_t features,
                       uint64_t rows_per_scale,
                       bool centered,
                       double epsilon,
                       const DirectConv1dKernel& kernel) {
    const uint64_t packets = features * elementBytes(input) / kPacketBytes;
    FusableLaunch launch;
    switch (form) {
        case Form::RowPackets:
            launch.blocks = ceilDiv(rows, kThreadsPerBlock / lanesFor(packets));
            launch.scalars = {static_cast<unsigned int>(rows), static_cast<unsigned int>(packets)};
            break;
        case Form::BlockPackets:
            launch.blocks = rows;
            launch.scalars = {static_cast<unsigned int>(packets)};
            break;
        case Form::WidePackets:
            launch.blocks = wideBlocks(rows, features * elementBytes(input), kernel);
            launch.scalars = {static_cast<unsigned int>(rows), static_cast<unsigned long long>(packets)};
            break;
        case Form::WarpElements:
        case Form::BlockElements:
            launch.blocks = form == Form::BlockElements ? rows : ceilDiv(rows, kThreadsPerBlock / 32);
            launch.scalars = {static_cast<unsigned int>(rows), static_cast<unsigned long long>(features)};
            break;
    }
    launch.scalars.emplace_back(1.0f / static_cast<float>(features));
    launch.scalars.emplace_back(static_cast<float>(epsilon));
    launch.scalars.emplace_back(static_cast<unsigned int>(rows_per_scale));
    launch.scalars.emplace_back(centered);
    return launch;
}

}  // namespace

bool layerNormForwardKernelCovers(DataType ioDataType, uint64_t features) {
    return elementBytes(ioDataType) != 0 && features != 0 && features < (uint64_t{1} << 40);
}

bool layerNormForwardKernelCovers(const Tensor& input, const Tensor& output, uint64_t features) {
    return layerNormForwardKernelCovers(input.getDataType(), features) && layerNormForwardKernelCovers(output.getDataType(), features) &&
           input.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU && output.getPlacement() == input.getPlacement();
}

LayerNormForwardKernelForm layerNormForwardKernelForm(const Tensor& input,
                                                      const Tensor& output,
                                                      const Tensor& scale,
                                                      const std::optional<Tensor>& bias,
                                                      uint64_t features) {
    if (!layerNormForwardKernelCovers(input, output, features))
        throw std::runtime_error("layerNormForwardKernelForm: rows of this type or placement are not the kernels'.");
    return formFor(input.getDataType(), output.getDataType(), aligned(input, output, scale, bias), features);
}

NormForwardKernel::NormForwardKernel(const Tensor& input,
                                     const Tensor& output,
                                     const Tensor& scale,
                                     const std::optional<Tensor>& bias,
                                     uint64_t features)
    : input_dtype_(input.getDataType()),
      output_dtype_(output.getDataType()),
      features_(features),
      device_num_(input.getPlacement().getDeviceNum()),
      form_(layerNormForwardKernelForm(input, output, scale, bias, features)) {
    // The text is the same whatever the rows.
    const KernelStitcher::StitchedKernel kernel = KernelStitcher::stitch({sourceOf(form_, input_dtype_, output_dtype_, 1, features_)}, {});
    kernel_ = compileDirectKernel(kernel.source, kernel.name, 3, device_num_, kThreadsPerBlock);
}

void NormForwardKernel::launch(const Tensor& input,
                               const Tensor& output,
                               const Tensor& scale,
                               const std::optional<Tensor>& bias,
                               const std::optional<Tensor>& mean,
                               const std::optional<Tensor>& inv_std,
                               uint64_t rows,
                               uint64_t rows_per_scale,
                               bool centered,
                               double epsilon,
                               Stream stream) const {
    THOR_THROW_IF_FALSE(stream.isInitialized() && stream.getGpuNum() == device_num_);
    THOR_THROW_IF_FALSE(rows >= 1 && rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    THOR_THROW_IF_FALSE(rows_per_scale >= 1 && rows % rows_per_scale == 0);
    THOR_THROW_IF_FALSE(epsilon > 0.0);
    THOR_THROW_IF_FALSE(centered || !mean.has_value());
    THOR_THROW_IF_FALSE(!isPacketForm(form_) || aligned(input, output, scale, bias));
    const auto pointerOf = [&](const Tensor& tensor, DataType dtype, uint64_t elements) -> const void* {
        THOR_THROW_IF_FALSE(tensor.isInitialized() && tensor.getDataType() == dtype && tensor.getTotalNumElements() >= elements);
        THOR_THROW_IF_FALSE(tensor.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU &&
                            tensor.getPlacement().getDeviceNum() == device_num_);
        return tensor.getMemPtr<void>();
    };
    const auto pointerOrNull = [&](const std::optional<Tensor>& tensor, uint64_t elements) -> const void* {
        return tensor.has_value() ? pointerOf(tensor.value(), DataType::FP32, elements) : nullptr;
    };
    const uint64_t of_scale = rows / rows_per_scale * features_;
    std::array<const void*, 6> pointers = {pointerOf(input, input_dtype_, rows * features_), pointerOf(output, output_dtype_, rows * features_),
                                           pointerOf(scale, DataType::FP32, of_scale), pointerOrNull(bias, of_scale),
                                           pointerOrNull(mean, rows), pointerOrNull(inv_std, rows)};
    FusableLaunch launch = launchOf(form_, input_dtype_, rows, features_, rows_per_scale, centered, epsilon, kernel_);
    std::array<void*, 12> arguments{};
    size_t count = 0;
    for (const void*& pointer : pointers) arguments.at(count++) = &pointer;
    for (FusableLaunch::Scalar& scalar : launch.scalars) arguments.at(count++) = std::visit([](auto& value) { return static_cast<void*>(&value); }, scalar);
    ScopedGpu scopedGpu(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, static_cast<unsigned int>(launch.blocks), 1, 1, kThreadsPerBlock, 1, 1, 0, stream.getStream(),
                            arguments.data(), nullptr));
}

bool normForwardFp8RowsCovers(DataType ioDataType, uint64_t features) {
    const uint64_t bytes = elementBytes(ioDataType);
    return bytes != 0 && features != 0 && features % 16 == 0 && features * bytes / kPacketBytes <= kMaxPackets;
}

NormForwardFp8RowsKernel::NormForwardFp8RowsKernel(DataType io_dtype, DataType fp8, uint64_t features, int device_num)
    : io_dtype_(io_dtype), fp8_(fp8), features_(features), device_num_(device_num) {
    if (!normForwardFp8RowsCovers(io_dtype, features) || (fp8 != DataType::FP8_E4M3 && fp8 != DataType::FP8_E5M2))
        throw std::invalid_argument("A norm writing an FP8 copy takes rows of up to 256 whole packets, features a multiple of 16, into E4M3 or E5M2.");
    const uint64_t packets = features * elementBytes(io_dtype) / kPacketBytes;
    const std::string label = "thor_row_norm_forward_fp8_rows";
    const KernelSource kernel = annotatedKernel(thor::normforward::kHeaderSource,
                                                "normRowPacketsFp8Rows",
                                                {elementType(io_dtype), std::to_string(packetsPerThread(packets, kMaxLanes, 1)),
                                                 fp8 == DataType::FP8_E5M2 ? "true" : "false"});
    ScopedGpu scopedGpu(device_num_);
    kernel_ = compileDirectKernel(standaloneSource(kernel, label, {io_dtype, fp8}), label, 3, device_num_, kThreadsPerBlock);
}

void NormForwardFp8RowsKernel::launch(const Tensor& input,
                                      const std::optional<Tensor>& output,
                                      const Tensor& copy,
                                      const Tensor& copy_scales,
                                      const Tensor& scale,
                                      const std::optional<Tensor>& bias,
                                      const std::optional<Tensor>& mean,
                                      const std::optional<Tensor>& inv_std,
                                      uint64_t rows,
                                      uint64_t rows_per_scale,
                                      bool centered,
                                      double epsilon,
                                      Stream stream) const {
    THOR_THROW_IF_FALSE(stream.isInitialized() && stream.getGpuNum() == device_num_);
    THOR_THROW_IF_FALSE(rows >= 1 && rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    THOR_THROW_IF_FALSE(rows_per_scale >= 1 && rows % rows_per_scale == 0);
    THOR_THROW_IF_FALSE(epsilon > 0.0);
    THOR_THROW_IF_FALSE(centered || !mean.has_value());
    const auto pointerOf = [&](const Tensor& tensor, DataType dtype, uint64_t elements) -> const void* {
        THOR_THROW_IF_FALSE(tensor.isInitialized() && tensor.getDataType() == dtype && tensor.getTotalNumElements() >= elements);
        THOR_THROW_IF_FALSE(tensor.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU &&
                            tensor.getPlacement().getDeviceNum() == device_num_);
        THOR_THROW_IF_FALSE(tensor.isAligned(kPacketBytes));
        return tensor.getMemPtr<void>();
    };
    const auto pointerOrNull = [&](const std::optional<Tensor>& tensor, DataType dtype, uint64_t elements) -> const void* {
        return tensor.has_value() ? pointerOf(tensor.value(), dtype, elements) : nullptr;
    };
    const uint64_t of_scale = rows / rows_per_scale * features_;
    std::array<const void*, 8> pointers = {pointerOf(input, io_dtype_, rows * features_),
                                           pointerOrNull(output, io_dtype_, rows * features_),
                                           pointerOf(copy, fp8_, rows * features_),
                                           pointerOf(copy_scales, DataType::UINT8, thor::rounding::ue8m0ScaleBytes(rows, features_)),
                                           pointerOf(scale, DataType::FP32, of_scale),
                                           pointerOrNull(bias, DataType::FP32, of_scale),
                                           nullptr,
                                           nullptr};
    // The statistics are one float a row: 4-byte aligned.
    for (const auto& [at, statistic] : {std::pair<size_t, const std::optional<Tensor>*>{6, &mean}, {7, &inv_std}}) {
        if (!statistic->has_value()) continue;
        const Tensor& tensor = statistic->value();
        THOR_THROW_IF_FALSE(tensor.isInitialized() && tensor.getDataType() == DataType::FP32 && tensor.getTotalNumElements() >= rows &&
                            tensor.getPlacement() == input.getPlacement());
        pointers[at] = tensor.getMemPtr<void>();
    }
    unsigned int rows32 = static_cast<unsigned int>(rows);
    unsigned int packets = static_cast<unsigned int>(features_ * elementBytes(io_dtype_) / kPacketBytes);
    float inv_features = 1.0f / static_cast<float>(features_);
    float epsilon32 = static_cast<float>(epsilon);
    unsigned int rows_per_scale32 = static_cast<unsigned int>(rows_per_scale);
    bool centered_flag = centered;
    std::array<void*, 14> arguments{};
    size_t count = 0;
    for (const void*& pointer : pointers) arguments.at(count++) = &pointer;
    for (void* scalar : {static_cast<void*>(&rows32), static_cast<void*>(&packets), static_cast<void*>(&inv_features), static_cast<void*>(&epsilon32),
                         static_cast<void*>(&rows_per_scale32), static_cast<void*>(&centered_flag)})
        arguments.at(count++) = scalar;
    // A block a pair of rows of each of a tile's four 32-row quarters: 16 blocks a tile of 128 rows.
    const uint64_t blocks = ceilDiv(rows, 128) * 16;
    ScopedGpu scopedGpu(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, static_cast<unsigned int>(blocks), 1, 1, kThreadsPerBlock, 1, 1, 0, stream.getStream(),
                            arguments.data(), nullptr));
}

FusableKernel fusableNormForward(const NormForwardFusion& norm) {
    if (!layerNormForwardKernelCovers(norm.input_dtype, norm.features) || !layerNormForwardKernelCovers(norm.output_dtype, norm.features) || norm.rows == 0 ||
        norm.rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || (!norm.centered && norm.mean.has_value()) ||
        (norm.rows_per_scale != 0 && norm.rows % norm.rows_per_scale != 0))
        throw std::invalid_argument("A norm's forward to fuse takes 1 to 2^31 - 1 rows of FP16, BF16 or FP32, a mean only where it is centered, and whole samples.");
    const Form form = formFor(norm.input_dtype, norm.output_dtype, true, norm.features);
    FusableKernel fusable;
    KernelSource& source = fusable.source;
    source = sourceOf(form, norm.input_dtype, norm.output_dtype, norm.rows, norm.features);
    source.inputs[0].tensor = norm.input;
    source.inputs[1].tensor = norm.scale;
    source.outputs[0].tensor = norm.output;
    const uint64_t rows_per_scale = norm.rows_per_scale == 0 ? norm.rows : norm.rows_per_scale;
    for (size_t port : {1, 2}) source.inputs[port].elements = norm.rows / rows_per_scale * norm.features;
    // A tensor the kernel may do without is a port where it is there, and else a null pointer, before the other scalars.
    std::vector<KernelStitcher::KernelScalar> absent;
    const auto name = [&](std::vector<KernelPort>& ports, size_t port, const std::optional<std::string>& tensor, const char* type) {
        if (tensor.has_value()) {
            ports[port].tensor = *tensor;
        } else {
            absent.push_back({type, ports[port].name});
            ports.erase(ports.begin() + static_cast<std::ptrdiff_t>(port));
        }
    };
    name(source.inputs, 2, norm.bias, "const float*");
    name(source.outputs, 2, norm.inv_std, "float*");
    name(source.outputs, 1, norm.mean, "float*");
    source.scalars.insert(source.scalars.begin(), absent.begin(), absent.end());
    fusable.launch = [form, nulls = absent.size(), centered = norm.centered, input = norm.input_dtype, rows = norm.rows, rows_per_scale, features = norm.features,
                      epsilon = norm.epsilon](const DirectConv1dKernel& kernel) {
        FusableLaunch launch = launchOf(form, input, rows, features, rows_per_scale, centered, epsilon, kernel);
        launch.scalars.insert(launch.scalars.begin(), nulls, static_cast<const void*>(nullptr));
        return launch;
    };
    return fusable;
}

}  // namespace ThorImplementation
