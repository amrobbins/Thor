#include "Utilities/Expression/DirectConvNd.h"

#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/DirectConvSourceText.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ThorImplementation {
namespace {

// The product of a spec's sizes times `per`, or throws where it passes 2^62.
uint64_t elementsOf(const std::vector<uint64_t>& sizes, uint64_t per) {
    uint64_t elements = per;
    for (uint64_t size : sizes) {
        if (size != 0 && elements > (1ULL << 62) / size) throw std::invalid_argument("Direct convNd: too many elements.");
        elements *= size;
    }
    return elements;
}

constexpr size_t kMaxForwardOperands = 8;

}  // namespace

DirectConvNdForward::DirectConvNdForward(const DirectConvNd::ForwardSpec& spec, int device_num)
    : DirectConvNdForward(DirectConvNd::forwardParts(spec), spec, device_num) {}

namespace {

// The kernels of a forward's parts before the last, each an object of its own.
std::vector<std::unique_ptr<DirectConvNdForward>> earlierForwardParts(const std::vector<DirectConvNd::ForwardSpec>& parts, int device_num) {
    std::vector<std::unique_ptr<DirectConvNdForward>> kernels;
    for (size_t i = 0; i + 1 < parts.size(); ++i) kernels.push_back(std::make_unique<DirectConvNdForward>(parts[i], device_num));
    return kernels;
}

}  // namespace

DirectConvNdForward::DirectConvNdForward(const std::vector<DirectConvNd::ForwardSpec>& parts, const DirectConvNd::ForwardSpec& spec, int device_num)
    : earlier_parts_(earlierForwardParts(parts, device_num)),
      spec_(spec),
      source_(DirectConvNd::emitForward(parts.back())),
      device_num_(device_num),
      kernel_(compileDirectKernel(source_.source, source_.kernel_name,
                                  static_cast<uint32_t>((spec_.ragged.has_value() ? 3 : 2) + spec_.epilogue.channel_operands.size()), device_num,
                                  source_.layout.block_threads, /*register_trim=*/spec_.ragged.has_value())) {}

DirectConvNdForward::~DirectConvNdForward() { releaseDirectKernel(kernel_); }

void DirectConvNdForward::setStepsPerLane(uint32_t steps) {
    steps_per_lane_ = steps;
    for (const std::unique_ptr<DirectConvNdForward>& part : earlier_parts_) part->setStepsPerLane(steps);
}

double DirectConvNdForward::compileMilliseconds() const {
    double milliseconds = kernel_.compile_ms;
    for (const std::unique_ptr<DirectConvNdForward>& part : earlier_parts_) milliseconds += part->compileMilliseconds();
    return milliseconds;
}

uint64_t DirectConvNdForward::partialElements(uint64_t active_rows) const {
    if (!(source_.reads_partial || source_.writes_partial) || spec_.output_dtype == DataType::FP32) return 0;
    return elementsOf(spec_.output_size, active_rows * spec_.channels);
}

uint64_t DirectConvNdForward::partialElementsOf(const DirectConvNd::ForwardSpec& spec, uint64_t active_rows) {
    // The object's source is its last part's (the constructor's).
    if (!DirectConvNd::holdsPartialSums(DirectConvNd::forwardParts(spec).back()) || spec.output_dtype == DataType::FP32) return 0;
    return elementsOf(spec.output_size, active_rows * spec.channels);
}

namespace {

// DirectConvNdForward::launchFor's rule: for a kernel of `layout` whose device holds resident_blocks blocks at once.
DirectConvNdForward::Launch launchOf(const DirectConvNd::ForwardLayout& layout,
                                     uint64_t walk_steps,
                                     uint64_t resident_blocks,
                                     uint32_t set_steps_per_lane,
                                     uint64_t active_rows) {
    constexpr uint32_t kMinLaneSteps = DirectConvNdForward::kMinLaneSteps;
    DirectConvNdForward::Launch launch;
    if (active_rows == 0) return launch;
    if (active_rows > (1ULL << 62) / layout.blocks_per_lane) throw std::invalid_argument("Direct convNd: too many batch items.");
    const uint64_t one_lane_blocks = active_rows * layout.blocks_per_lane;
    const auto ceilDiv = [](uint64_t a, uint64_t b) { return a / b + (a % b != 0); };
    uint64_t steps = set_steps_per_lane;
    // Past 2^31 blocks there is no launch: those lanes are not tried.
    const uint64_t lanes_of_a_launch = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / one_lane_blocks;
    if (steps == 0 && lanes_of_a_launch != 0) {
        const uint64_t resident = std::max<uint64_t>(resident_blocks, 1);
        // Rounds of the device times a lane's length, the least; of equals the fewest lanes. Searched by the rounds:
        // in a count of rounds the most lanes that fit are the shortest, so no other count of lanes in as many rounds
        // costs less, and a round more costs a lane's warm rows over the steps there are to take, which ends the
        // search. (To zip 2242 the search was over every lane length from the whole axis down: the same launch, by
        // 8,042,000 cases run both ways, in as many tries as twice the root of the walk's length, 724 for a walk of
        // 32,768 steps where this takes 2. A dense axis is short; a ragged walk is every active value.)
        const uint64_t most_lanes = std::min(std::max<uint64_t>(1, ceilDiv(walk_steps, kMinLaneSteps - 1) - 1), lanes_of_a_launch);
        const double steps_of_all = static_cast<double>(walk_steps) * static_cast<double>(one_lane_blocks) / static_cast<double>(resident);
        uint64_t best_cost = std::numeric_limits<uint64_t>::max();
        for (uint64_t rounds = ceilDiv(one_lane_blocks, resident);; ++rounds) {
            const uint64_t lanes = std::min(most_lanes, rounds * resident / one_lane_blocks);
            const uint64_t lane_steps = ceilDiv(walk_steps, lanes);
            const uint64_t cost = rounds * (lane_steps + layout.warm_rows);
            if (cost < best_cost) {
                best_cost = cost;
                steps = lane_steps;
            }
            if (lanes == most_lanes) break;
            if (steps_of_all - 1.0 + static_cast<double>((rounds + 1) * layout.warm_rows) >= static_cast<double>(best_cost)) break;
        }
    }
    if (steps == 0) steps = walk_steps;
    steps = std::min<uint64_t>(steps, walk_steps);
    if (steps > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct convNd: the launch needs more than 2^32 steps a lane.");
    launch.steps_per_lane = static_cast<uint32_t>(steps);
    launch.lanes = walk_steps / steps + (walk_steps % steps != 0);
    if (one_lane_blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / launch.lanes)
        throw std::invalid_argument("Direct convNd: the launch needs more than 2^31 blocks.");
    launch.grid_blocks = static_cast<uint32_t>(one_lane_blocks * launch.lanes);
    return launch;
}

}  // namespace

namespace {

// The launch of a walk of packed ragged rows: the active values, one walk of them. A lane is at most half of
// DirectConvNd::kRaggedWalkReach values: a thread tests a row against its row's ends in 32 bits.
DirectConvNdForward::Launch raggedLaunchOf(const DirectConvNd::ForwardLayout& layout, uint64_t active_values, uint64_t resident_blocks, uint32_t set_steps_per_lane) {
    const DirectConvNdForward::Launch launch = launchOf(layout, active_values, resident_blocks, set_steps_per_lane, 1);
    if (launch.steps_per_lane > DirectConvNd::kRaggedWalkReach / 2) throw std::invalid_argument("Direct convNd: a lane of ragged rows is at most 2^29 values.");
    return launch;
}

}  // namespace

DirectConvNdForward::Launch DirectConvNdForward::launchFor(uint64_t active_rows) const {
    // On ragged rows the walk is the active values, and there is one of it.
    if (spec_.ragged.has_value()) {
        if (active_rows == 0) return Launch{};
        return raggedLaunchOf(source_.layout, active_rows, kernel_.resident_blocks, steps_per_lane_);
    }
    return launchOf(source_.layout, spec_.output_size[0], kernel_.resident_blocks, steps_per_lane_, active_rows);
}

void DirectConvNdForward::run(const Tensor& x,
                              const Tensor& filter,
                              const std::vector<Tensor>& channel_operands,
                              Tensor& y,
                              uint64_t active_rows,
                              Stream& stream,
                              Tensor* partial,
                              Tensor* kept_sums,
                              const DirectConvFp8Store* fp8_store) const {
    if (spec_.ragged.has_value()) throw std::invalid_argument("Direct convNd: a spec of ragged rows runs on its offsets (runRagged).");
    if (spec_.kept_sums.has_value() != (kept_sums != nullptr))
        throw std::invalid_argument("Direct convNd: the kept sums' tensor is given exactly where the spec keeps them.");
    if (active_rows >= std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct convNd: too many batch items.");
    launchAll(x, nullptr, filter, channel_operands, y, active_rows, 0, stream, partial, kept_sums, fp8_store);
}

void DirectConvNdForward::runRagged(const Tensor& x,
                                    const Tensor& offsets,
                                    const Tensor& filter,
                                    const std::vector<Tensor>& channel_operands,
                                    Tensor& y,
                                    uint64_t active_values,
                                    uint64_t num_rows,
                                    Stream& stream,
                                    Tensor* partial,
                                    Tensor* kept_sums,
                                    const DirectConvFp8Store* fp8_store) const {
    if (!spec_.ragged.has_value()) throw std::invalid_argument("Direct convNd: runRagged is of a spec of ragged rows.");
    if (spec_.kept_sums.has_value() != (kept_sums != nullptr))
        throw std::invalid_argument("Direct convNd: the kept sums' tensor is given exactly where the spec keeps them.");
    if (active_values == 0) return;
    if (num_rows == 0 || num_rows >= std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Direct convNd: active values need 1 ... 2^32 - 2 rows.");
    if (active_values > (1ULL << 62) / std::max(spec_.channels, DirectConvNd::inputChannels(spec_)))
        throw std::invalid_argument("Direct convNd: too many active elements.");
    requireDirectKernelTensor(offsets, device_num_, spec_.ragged->offsets_dtype, num_rows + 1, "offsets");
    launchAll(x, &offsets, filter, channel_operands, y, active_values, num_rows, stream, partial, kept_sums, fp8_store);
}

void DirectConvNdForward::launchAll(const Tensor& x,
                                    const Tensor* offsets,
                                    const Tensor& filter,
                                    const std::vector<Tensor>& channel_operands,
                                    Tensor& y,
                                    uint64_t active_rows,
                                    uint64_t num_rows,
                                    Stream& stream,
                                    Tensor* partial,
                                    Tensor* kept_sums,
                                    const DirectConvFp8Store* fp8_store) const {
    // Before the launch with nothing to do returns: the tensors are the spec's whatever the launch.
    if (DirectConvText::isFp8DType(spec_.output_dtype) != (fp8_store != nullptr))
        throw std::invalid_argument("Direct convNd: an FP8 output's scale and amax are given exactly where the output is FP8.");
    Tensor amax;  // the FP8 output's, a handle this launch writes through
    if (fp8_store != nullptr) {
        requireDirectKernelTensor(fp8_store->scale, device_num_, DataType::FP32, 1, "the FP8 output's scale");
        requireDirectKernelTensor(fp8_store->amax, device_num_, DataType::FP32, 1, "the FP8 output's amax");
        // The amax of what this launch stores: zero before it, on its stream (nothing stored: zero).
        if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct convNd: the stream is on another GPU.");
        amax = fp8_store->amax;
        amax.memsetAsync(stream, 0, 1);
    }
    if (active_rows == 0) return;
    if (channel_operands.size() != spec_.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct convNd: wrong number of epilogue channel operands.");
    // x has its groups' input channels: with groups of several channels they are not y's. (A ragged spec's sizes are
    // 1, and active_rows its active values.)
    requireDirectKernelTensor(x, device_num_, spec_.input_dtype, elementsOf(spec_.input_size, active_rows * DirectConvNd::inputChannels(spec_)), "x");
    // On a lattice y is the whole grid. The filter is the whole filter, whatever taps of it a kernel has.
    const bool on_lattice = spec_.lattice.has_value();
    requireDirectKernelTensor(y, device_num_, spec_.output_dtype, elementsOf(on_lattice ? spec_.lattice->grid : spec_.output_size, active_rows * spec_.channels),
                              "y");
    requireDirectKernelTensor(filter, device_num_, spec_.filter_dtype, DirectConvNd::filterElements(spec_), "filter");
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireDirectKernelTensor(channel_operands[i], device_num_, spec_.epilogue.channel_operands[i], spec_.channels, "channel operand");
    // Packets are loaded and stored at multiples of their size from the tensor's start.
    if (!x.isAligned(source_.input_packet_bytes) || !y.isAligned(source_.output_packet_bytes))
        throw std::invalid_argument("Direct convNd: x and y must be aligned to their packet size.");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct convNd: the stream is on another GPU.");
    if (channel_operands.size() > kMaxForwardOperands) throw std::invalid_argument("Direct convNd: at most 8 epilogue channel operands.");

    // The sums the parts hand on: in y where it is FP32, else in partial.
    void* partial_pointer = nullptr;
    if (source_.reads_partial || source_.writes_partial) {
        if (spec_.output_dtype == DataType::FP32) {
            partial_pointer = y.getMemPtr<void>();
        } else {
            if (partial == nullptr) throw std::invalid_argument("Direct convNd: a forward in parts with a 16-bit y keeps its sums in partial.");
            requireDirectKernelTensor(*partial, device_num_, DataType::FP32, partialElements(active_rows), "partial");
            partial_pointer = partial->getMemPtr<void>();
        }
    }
    // The sums kept beside y: y's elements, stored like y's.
    void* kept_pointer = nullptr;
    if (kept_sums != nullptr) {
        requireDirectKernelTensor(*kept_sums, device_num_, spec_.kept_sums.value(), elementsOf(spec_.output_size, active_rows * spec_.channels),
                                  "kept sums");
        if (!kept_sums->isAligned(source_.kept_sums_packet_bytes))
            throw std::invalid_argument("Direct convNd: the kept sums must be aligned to their packet size.");
        kept_pointer = kept_sums->getMemPtr<void>();
    }
    std::vector<const void*> operand_pointers;
    for (const Tensor& operand : channel_operands) operand_pointers.push_back(operand.getMemPtr<void>());
    const void* offsets_pointer = offsets != nullptr ? offsets->getMemPtr<void>() : nullptr;
    const void* const scale_pointer = fp8_store != nullptr ? fp8_store->scale.getMemPtr<void>() : nullptr;
    void* const amax_pointer = fp8_store != nullptr ? amax.getMemPtr<void>() : nullptr;
    // The earlier parts store neither y nor the kept sums.
    for (const std::unique_ptr<DirectConvNdForward>& part : earlier_parts_)
        part->launchKernel(x.getMemPtr<void>(), offsets_pointer, filter.getMemPtr<void>(), operand_pointers, y.getMemPtr<void>(), partial_pointer,
                           nullptr, nullptr, nullptr, active_rows, num_rows, stream);
    launchKernel(x.getMemPtr<void>(), offsets_pointer, filter.getMemPtr<void>(), operand_pointers, y.getMemPtr<void>(), partial_pointer, kept_pointer,
                 scale_pointer, amax_pointer, active_rows, num_rows, stream);
}

void DirectConvNdForward::launchKernel(const void* x,
                                       const void* offsets,
                                       const void* filter,
                                       const std::vector<const void*>& operands,
                                       void* y,
                                       void* partial,
                                       void* kept_sums,
                                       const void* y_scale,
                                       void* y_amax,
                                       uint64_t active_rows,
                                       uint64_t num_rows,
                                       Stream& stream) const {
    const Launch launch = launchFor(active_rows);
    const bool ragged = spec_.ragged.has_value();
    const void* x_pointer = x;
    const void* offsets_pointer = offsets;
    const void* filter_pointer = filter;
    void* y_pointer = y;
    void* partial_pointer = partial;
    void* kept_pointer = kept_sums;
    const void* scale_pointer = y_scale;
    void* amax_pointer = y_amax;
    const void* operand_pointers[kMaxForwardOperands];
    // Dense: the active batch items. Ragged: the active values, then the rows.
    unsigned long long values_argument = active_rows;
    unsigned int rows_argument = static_cast<unsigned int>(ragged ? num_rows : active_rows);
    unsigned int steps_argument = launch.steps_per_lane;
    unsigned int first_part_tap_argument = source_.first_part_tap;

    void* arguments[12 + kMaxForwardOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    if (ragged) arguments[count++] = &offsets_pointer;
    arguments[count++] = &filter_pointer;
    for (size_t i = 0; i < operands.size(); ++i) {
        operand_pointers[i] = operands[i];
        arguments[count++] = &operand_pointers[i];
    }
    arguments[count++] = &y_pointer;
    // A part's kernel has the partial sums after y.
    if (source_.reads_partial || source_.writes_partial) arguments[count++] = &partial_pointer;
    // The kernel that stores y has the kept sums after them.
    if (source_.keeps_sums) {
        if (kept_pointer == nullptr) throw std::invalid_argument("Direct convNd: the kernel that keeps the sums has no tensor for them.");
        arguments[count++] = &kept_pointer;
    }
    // And an FP8 y's scale and amax after those.
    if (source_.stores_fp8) {
        if (scale_pointer == nullptr || amax_pointer == nullptr)
            throw std::invalid_argument("Direct convNd: the kernel that stores FP8 has no scale or amax.");
        arguments[count++] = &scale_pointer;
        arguments[count++] = &amax_pointer;
    }
    if (ragged) arguments[count++] = &values_argument;
    arguments[count++] = &rows_argument;
    arguments[count++] = &steps_argument;
    // A part alike others of its filter is their one kernel: which taps are this one's is the launch's.
    if (source_.tap_at_launch) arguments[count++] = &first_part_tap_argument;

    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, source_.layout.block_threads, 1, 1, 0, stream, arguments, nullptr));
}

DirectConvNdInputGradient::DirectConvNdInputGradient(const DirectConvNd::ForwardSpec& forward, int device_num, DirectConvNd::StridedGradientKernels kernels) {
    for (const DirectConvNd::ForwardSpec& spec : DirectConvNd::inputGradientSpecs(forward, kernels)) {
        kernels_.push_back(std::make_unique<DirectConvNdForward>(spec, device_num));
    }
}

void DirectConvNdInputGradient::run(const Tensor& dz, const Tensor& filter, Tensor& dx, uint64_t active_rows, Stream& stream, Tensor* partial) const {
    // Every kernel reads dZ and the filter and writes its own elements of dX: together, all of them.
    static const std::vector<Tensor> no_operands;
    for (const std::unique_ptr<DirectConvNdForward>& kernel : kernels_) kernel->run(dz, filter, no_operands, dx, active_rows, stream, partial);
}

void DirectConvNdInputGradient::runRagged(const Tensor& dz,
                                          const Tensor& offsets,
                                          const Tensor& filter,
                                          Tensor& dx,
                                          uint64_t active_values,
                                          uint64_t num_rows,
                                          Stream& stream,
                                          Tensor* partial) const {
    static const std::vector<Tensor> no_operands;
    for (const std::unique_ptr<DirectConvNdForward>& kernel : kernels_)
        kernel->runRagged(dz, offsets, filter, no_operands, dx, active_values, num_rows, stream, partial);
}

uint64_t DirectConvNdInputGradient::partialElements(uint64_t active_rows) const {
    uint64_t elements = 0;
    for (const std::unique_ptr<DirectConvNdForward>& kernel : kernels_) elements = std::max(elements, kernel->partialElements(active_rows));
    return elements;
}

double DirectConvNdInputGradient::compileMilliseconds() const {
    double total = 0.0;
    for (const std::unique_ptr<DirectConvNdForward>& kernel : kernels_) total += kernel->compileMilliseconds();
    return total;
}

DirectConvNdGradient::DirectConvNdGradient(const DirectConvNd::GradientSpec& spec, int device_num)
    : DirectConvNdGradient(DirectConvNd::gradientParts(spec), spec, device_num) {}

namespace {

// Whether the first of a gradient's parts is a walk of its own for dZ: it has no sums, and more parts follow.
bool firstPartIsDz(const std::vector<DirectConvNd::GradientSpec>& parts) { return parts.size() >= 2 && !parts.front().filter_gradient; }

// The forward kernels that leave dZ's kernel the partial sums of Z, each a kernel of its own.
std::vector<std::unique_ptr<DirectConvNdForward>> zKernelsOf(const DirectConvNd::GradientSpec& spec, int device_num) {
    std::vector<std::unique_ptr<DirectConvNdForward>> kernels;
    for (const DirectConvNd::ForwardSpec& part : DirectConvNd::gradientZParts(spec)) kernels.push_back(std::make_unique<DirectConvNdForward>(part, device_num));
    return kernels;
}

// The parts between the walk for dZ (where there is one) and the last, each a kernel of its own: the sums' earlier walks.
std::vector<std::unique_ptr<DirectConvNdGradient>> earlierSums(const std::vector<DirectConvNd::GradientSpec>& parts, int device_num) {
    std::vector<std::unique_ptr<DirectConvNdGradient>> kernels;
    for (size_t i = firstPartIsDz(parts) ? 1 : 0; i + 1 < parts.size(); ++i) kernels.push_back(std::make_unique<DirectConvNdGradient>(parts[i], device_num));
    return kernels;
}

}  // namespace

DirectConvNdGradient::DirectConvNdGradient(const std::vector<DirectConvNd::GradientSpec>& parts, const DirectConvNd::GradientSpec& spec, int device_num)
    : z_kernels_(zKernelsOf(spec, device_num)),
      dz_kernel_(firstPartIsDz(parts) ? new DirectConvNdGradient(parts.front(), device_num) : nullptr),
      sums_kernels_(earlierSums(parts, device_num)),
      spec_(spec),
      source_(DirectConvNd::emitGradient(parts.back())),
      device_num_(device_num),
      kernel_(compileDirectKernel(source_.source, source_.kernel_name,
                                  static_cast<uint32_t>(3 + spec_.forward.epilogue.channel_operands.size() + (source_.reads_result ? 1 : 0) +
                                                        (spec_.forward.ragged.has_value() ? 1 : 0)),
                                  device_num, source_.layout.block_threads, /*register_trim=*/spec_.forward.ragged.has_value())) {
    if (!spec_.filter_gradient) return;
    try {
        finish_ = compileDirectKernel(source_.finish_source, source_.finish_kernel_name, 1, device_num, DirectConvNd::kGradientFinishBlockThreads);
    } catch (...) {
        releaseDirectKernel(kernel_);
        throw;
    }
}

DirectConvNdGradient::~DirectConvNdGradient() {
    releaseDirectKernel(kernel_);
    if (spec_.filter_gradient) releaseDirectKernel(finish_);
}

void DirectConvNdGradient::setStepsPerLane(uint32_t steps) {
    steps_per_lane_ = steps;
    for (const std::unique_ptr<DirectConvNdGradient>& kernel : sums_kernels_) kernel->setStepsPerLane(steps);
}
void DirectConvNdGradient::setRowsPerSet(uint32_t rows) {
    rows_per_set_ = rows;
    for (const std::unique_ptr<DirectConvNdGradient>& kernel : sums_kernels_) kernel->setRowsPerSet(rows);
}

DirectConvNdGradient::Launch DirectConvNdGradient::launchFor(uint64_t active_rows) const {
    Launch launch;
    if (spec_.forward.ragged.has_value()) {
        // The walk is the active values, one of it; a thread's set is its lane's.
        if (active_rows == 0) return launch;
        static_cast<DirectConvNdForward::Launch&>(launch) = raggedLaunchOf(source_.layout, active_rows, kernel_.resident_blocks, steps_per_lane_);
        launch.sets = spec_.filter_gradient ? launch.lanes * source_.sets_per_lane : 0;
        return launch;
    }
    static_cast<DirectConvNdForward::Launch&>(launch) =
        launchOf(source_.layout, spec_.forward.output_size[0], kernel_.resident_blocks, steps_per_lane_, active_rows);
    if (active_rows == 0) return launch;
    const auto ceilOf = [](uint64_t a, uint64_t b) { return a / b + (a % b != 0); };
    // launchOf has checked that active_rows times a batch item's blocks fits a launch.
    const uint64_t lane_blocks = source_.layout.blocks_per_lane;
    const uint64_t resident = std::max<uint64_t>(kernel_.resident_blocks, 1);
    // Without sums there are no sets: a thread takes one batch item.
    uint64_t rows = spec_.filter_gradient ? std::min<uint64_t>(rows_per_set_, active_rows) : 1;
    if (rows == 0) {
        rows = 1;
        // The most items a set, at `lanes` lanes a batch item, that keep rounds times items. A launch of r items a
        // thread has at least one round, so no r past the rounds at one item keeps the product.
        const auto mostAt = [&](uint64_t lanes) {
            const uint64_t at_one = ceilOf(active_rows * lanes * lane_blocks, resident);
            uint64_t most = 1;
            for (uint64_t r = 2; r <= DirectConvNd::kGradientMaxRowsPerSet && r <= at_one && r <= active_rows; ++r) {
                if (ceilOf(ceilOf(active_rows, r) * lanes * lane_blocks, resident) * r == at_one) most = r;
            }
            return most;
        };
        const uint64_t rounds = ceilOf(active_rows * launch.lanes * lane_blocks, resident);
        const bool one_lane = launch.lanes == 1;
        if (one_lane ? rounds >= DirectConvNd::kGradientRowsMinRounds : (steps_per_lane_ == 0 && rounds >= DirectConvNd::kGradientOneLaneMinRounds)) {
            const uint64_t most = mostAt(1);
            if (most >= 2) {
                rows = most;
                launch.lanes = 1;
                launch.steps_per_lane = static_cast<uint32_t>(spec_.forward.output_size[0]);
            }
        }
        if (rows == 1 && !one_lane && rounds >= DirectConvNd::kGradientLanesMinRounds) rows = mostAt(launch.lanes);
    }
    const uint64_t groups = ceilOf(active_rows, rows);
    const uint64_t item_blocks = launch.lanes * lane_blocks;
    launch.rows_per_set = static_cast<uint32_t>(rows);
    launch.grid_blocks = static_cast<uint32_t>(groups * item_blocks);
    launch.sets = spec_.filter_gradient ? groups * launch.lanes * source_.sets_per_lane : 0;
    return launch;
}

namespace {

// `sums`: the sums a thread stores beside the bias' (GradientSource::sums).
uint64_t scratchElementsOf(const DirectConvNdGradient::Launch& launch, uint64_t sums, uint64_t channels) {
    const uint64_t per_set = (sums + 1) * channels;
    if (launch.sets >= std::numeric_limits<uint32_t>::max() || launch.sets > (1ULL << 62) / per_set)
        throw std::invalid_argument("Direct convNd: too many sets of gradient sums.");
    return launch.sets * per_set;
}

}  // namespace

uint64_t DirectConvNdGradient::scratchElements(uint64_t active_rows) const {
    if (active_rows == 0) return 0;
    // The kernels use the scratch one after another: Z's partial sums until dZ's kernel has read them (a sum for
    // every element of dZ; an FP32 dZ holds them itself), then each kernel of the sums its own sets.
    uint64_t elements = 0;
    if (source_.reads_partial && spec_.forward.output_dtype != DataType::FP32)
        elements = elementsOf(spec_.forward.output_size, active_rows * spec_.forward.channels);
    if (dz_kernel_ != nullptr) elements = std::max(elements, dz_kernel_->scratchElements(active_rows));
    if (spec_.filter_gradient) elements = std::max(elements, scratchElementsOf(launchFor(active_rows), source_.sums, spec_.forward.channels));
    for (const std::unique_ptr<DirectConvNdGradient>& kernel : sums_kernels_) elements = std::max(elements, kernel->scratchElements(active_rows));
    return elements;
}

void DirectConvNdGradient::run(const Tensor& x,
                               const Tensor& filter,
                               const std::vector<Tensor>& channel_operands,
                               const Tensor& dy,
                               Tensor& dz,
                               Tensor& dw,
                               Tensor& dbias,
                               Tensor& scratch,
                               uint64_t active_rows,
                               Stream& stream,
                               const Tensor* result) const {
    if (spec_.forward.ragged.has_value()) throw std::invalid_argument("Direct convNd: a gradient of ragged rows runs on its offsets (runRagged).");
    runAll(x, nullptr, filter, channel_operands, dy, dz, dw, dbias, scratch, active_rows, 0, stream, result);
}

void DirectConvNdGradient::runRagged(const Tensor& x,
                                     const Tensor& offsets,
                                     const Tensor& filter,
                                     const std::vector<Tensor>& channel_operands,
                                     const Tensor& dy,
                                     Tensor& dz,
                                     Tensor& dw,
                                     Tensor& dbias,
                                     Tensor& scratch,
                                     uint64_t active_values,
                                     uint64_t num_rows,
                                     Stream& stream,
                                     const Tensor* result) const {
    if (!spec_.forward.ragged.has_value()) throw std::invalid_argument("Direct convNd: runRagged is of a gradient of ragged rows.");
    if (active_values == 0) return;
    if (num_rows == 0 || num_rows >= std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Direct convNd: active values need 1 ... 2^32 - 2 rows.");
    if (active_values > (1ULL << 62) / std::max(spec_.forward.channels, DirectConvNd::inputChannels(spec_.forward)))
        throw std::invalid_argument("Direct convNd: too many active elements.");
    requireDirectKernelTensor(offsets, device_num_, spec_.forward.ragged->offsets_dtype, num_rows + 1, "offsets");
    runAll(x, &offsets, filter, channel_operands, dy, dz, dw, dbias, scratch, active_values, num_rows, stream, result);
}

void DirectConvNdGradient::runAll(const Tensor& x,
                                  const Tensor* offsets,
                                  const Tensor& filter,
                                  const std::vector<Tensor>& channel_operands,
                                  const Tensor& dy,
                                  Tensor& dz,
                                  Tensor& dw,
                                  Tensor& dbias,
                                  Tensor& scratch,
                                  uint64_t active_rows,
                                  uint64_t num_rows,
                                  Stream& stream,
                                  const Tensor* result) const {
    // Z's partial sums where it is taken in parts: forward kernels, which leave them in the scratch, or in dZ itself
    // where it is FP32 (their y), for dZ's kernel to go on from.
    for (const std::unique_ptr<DirectConvNdForward>& kernel : z_kernels_) {
        if (offsets != nullptr) {
            kernel->runRagged(x, *offsets, filter, channel_operands, dz, active_rows, num_rows, stream, &scratch);
        } else {
            kernel->run(x, filter, channel_operands, dz, active_rows, stream, &scratch);
        }
    }
    // dZ where it has a walk of its own; then the sums from x and that dZ: their kernels have no derivative, so what
    // they are given as dY is what they sum. Each kernel of the sums is followed by its finish, which has read the
    // scratch before the next kernel writes it (one stream).
    // With the derivative taken at the result there is no walk for dZ: the first kernel of the sums takes it from dY
    // and the result, and where it stores it those after it sum from what it stored.
    if (dz_kernel_ != nullptr)
        dz_kernel_->runKernel(x, offsets, filter, channel_operands, dy, dz, dw, dbias, scratch, active_rows, num_rows, stream, result);
    bool stored = dz_kernel_ != nullptr;
    for (const std::unique_ptr<DirectConvNdGradient>& kernel : sums_kernels_) {
        kernel->runKernel(x, offsets, filter, channel_operands, stored ? dz : dy, dz, dw, dbias, scratch, active_rows, num_rows, stream, result);
        stored = stored || kernel->source_.stores_dz;
    }
    runKernel(x, offsets, filter, channel_operands, stored ? dz : dy, dz, dw, dbias, scratch, active_rows, num_rows, stream, result);
}

void DirectConvNdGradient::runKernel(const Tensor& x,
                                     const Tensor* offsets,
                                     const Tensor& filter,
                                     const std::vector<Tensor>& channel_operands,
                                     const Tensor& dy,
                                     Tensor& dz,
                                     Tensor& dw,
                                     Tensor& dbias,
                                     Tensor& scratch,
                                     uint64_t active_rows,
                                     uint64_t num_rows,
                                     Stream& stream,
                                     const Tensor* result) const {
    if (active_rows == 0) return;
    // (A ragged spec's sizes are 1, and active_rows its active values.)
    const bool ragged = offsets != nullptr;
    if (!ragged && active_rows >= std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct convNd: too many batch items.");
    const DirectConvNd::ForwardSpec& f = spec_.forward;
    if (channel_operands.size() != f.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct convNd: wrong number of epilogue channel operands.");
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct convNd: at most 8 epilogue channel operands.");
    const uint64_t y_elements = elementsOf(f.output_size, active_rows * f.channels);
    requireDirectKernelTensor(x, device_num_, f.input_dtype, elementsOf(f.input_size, active_rows * DirectConvNd::inputChannels(f)), "x");
    requireDirectKernelTensor(dy, device_num_, f.output_dtype, y_elements, "dy");
    const void* filter_pointer = nullptr;
    const void* operand_pointers[kMaxOperands] = {};
    if (source_.sums_z) {
        requireDirectKernelTensor(filter, device_num_, f.filter_dtype, f.channels * source_.filter_taps, "filter");
        filter_pointer = filter.getMemPtr<void>();
    }
    // The derivative's operands, at Z or at the result.
    if (source_.sums_z || source_.reads_result) {
        for (size_t i = 0; i < channel_operands.size(); ++i) {
            requireDirectKernelTensor(channel_operands[i], device_num_, f.epilogue.channel_operands[i], f.channels, "channel operand");
            operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        }
    }
    const void* result_pointer = nullptr;
    if (source_.reads_result) {
        if (result == nullptr) throw std::invalid_argument("Direct convNd: a gradient whose derivative is taken at the result is given the result.");
        requireDirectKernelTensor(*result, device_num_, f.output_dtype, y_elements, "result");
        if (!result->isAligned(source_.output_packet_bytes)) throw std::invalid_argument("Direct convNd: the result must be aligned to its packet size.");
        result_pointer = result->getMemPtr<void>();
    }
    void* dz_pointer = nullptr;
    if (source_.stores_dz) {
        requireDirectKernelTensor(dz, device_num_, f.output_dtype, y_elements, "dz");
        dz_pointer = dz.getMemPtr<void>();
    }
    void* scratch_pointer = nullptr;
    void* dw_pointer = nullptr;
    void* dbias_pointer = nullptr;
    const Launch launch = launchFor(active_rows);
    if (source_.reads_partial) {
        // Z's partial sums, where the forward kernels before this one left them: the kernel has them in the place of
        // the sums it does not have.
        if (f.output_dtype == DataType::FP32) {
            scratch_pointer = dz_pointer;
        } else {
            requireDirectKernelTensor(scratch, device_num_, DataType::FP32, y_elements, "scratch");
            scratch_pointer = scratch.getMemPtr<void>();
        }
    }
    if (spec_.filter_gradient) {
        requireDirectKernelTensor(scratch, device_num_, DataType::FP32, scratchElementsOf(launch, source_.sums, f.channels), "scratch");
        requireDirectKernelTensor(dw, device_num_, spec_.filter_gradient_dtype, f.channels * source_.filter_taps, "dw");
        scratch_pointer = scratch.getMemPtr<void>();
        dw_pointer = dw.getMemPtr<void>();
        if (source_.bias_gradient) {
            requireDirectKernelTensor(dbias, device_num_, spec_.bias_gradient_dtype, f.channels, "dbias");
            dbias_pointer = dbias.getMemPtr<void>();
        }
    }
    // A thread loads and stores packets of its channels, at multiples of their size from a tensor's start.
    if (!x.isAligned(source_.input_packet_bytes) || !dy.isAligned(source_.output_packet_bytes) ||
        (source_.stores_dz && !dz.isAligned(source_.output_packet_bytes)))
        throw std::invalid_argument("Direct convNd: x, dy and dz must be aligned to their packet size.");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct convNd: the stream is on another GPU.");

    const void* x_pointer = x.getMemPtr<void>();
    const void* offsets_pointer = ragged ? offsets->getMemPtr<void>() : nullptr;
    const void* dy_pointer = dy.getMemPtr<void>();
    // Dense: the active batch items, then the steps and the items a set. Ragged: the active values, the rows, the steps.
    unsigned long long values_argument = active_rows;
    unsigned int rows_argument = static_cast<unsigned int>(ragged ? num_rows : active_rows);
    unsigned int steps_argument = launch.steps_per_lane;
    unsigned int rows_per_set_argument = launch.rows_per_set;
    unsigned int first_part_tap_argument = source_.first_part_tap;
    void* arguments[11 + kMaxOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    if (ragged) arguments[count++] = &offsets_pointer;
    arguments[count++] = &filter_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) arguments[count++] = &operand_pointers[i];
    arguments[count++] = &dy_pointer;
    if (source_.reads_result) arguments[count++] = &result_pointer;
    arguments[count++] = &dz_pointer;
    arguments[count++] = &scratch_pointer;
    if (ragged) arguments[count++] = &values_argument;
    arguments[count++] = &rows_argument;
    arguments[count++] = &steps_argument;
    if (!ragged) arguments[count++] = &rows_per_set_argument;
    // A kernel alike others of its filter is their one kernel: which taps are this one's is the launch's.
    if (source_.tap_at_launch) arguments[count++] = &first_part_tap_argument;
    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, source_.layout.block_threads, 1, 1, 0, stream, arguments, nullptr));
    if (!spec_.filter_gradient) return;

    const void* sums_pointer = scratch_pointer;
    unsigned int sets_argument = static_cast<unsigned int>(launch.sets);
    // The finish of such a kernel has its first tap after its sets (gradientSumsFinishSource).
    unsigned int first_tap_argument = source_.first_tap;
    void* finish_arguments[5] = {&sums_pointer, &dw_pointer, &dbias_pointer, &sets_argument, nullptr};
    if (source_.tap_at_launch) finish_arguments[4] = &first_tap_argument;
    const uint64_t block_threads = DirectConvNd::kGradientFinishBlockThreads;
    const uint64_t blocks = source_.finish_threads / block_threads + (source_.finish_threads % block_threads != 0);
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) throw std::invalid_argument("Direct convNd: the finish has too many blocks.");
    CU_CHECK(cuLaunchKernel(finish_.function, static_cast<uint32_t>(blocks), 1, 1, DirectConvNd::kGradientFinishBlockThreads, 1, 1, 0, stream,
                            finish_arguments, nullptr));
}

}  // namespace ThorImplementation
