#include "Utilities/Expression/DirectConvNd.h"

#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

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

}  // namespace

DirectConvNdForward::DirectConvNdForward(const DirectConvNd::ForwardSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConvNd::emitForward(spec)),
      device_num_(device_num),
      kernel_(compileDirectKernel(source_.source, source_.kernel_name, static_cast<uint32_t>(2 + spec_.epilogue.channel_operands.size()),
                                  device_num, source_.layout.block_threads)) {}

DirectConvNdForward::~DirectConvNdForward() { releaseDirectKernel(kernel_); }

void DirectConvNdForward::setStepsPerLane(uint32_t steps) { steps_per_lane_ = steps; }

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
    uint64_t steps = set_steps_per_lane;
    if (steps == 0) {
        const uint64_t resident = std::max<uint64_t>(resident_blocks, 1);
        // Rounds of the device times a lane's length; lane lengths from the whole axis down, so the fewest lanes win
        // a tie. Past 2^31 blocks there is no launch: those lanes are not tried.
        uint64_t best_cost = std::numeric_limits<uint64_t>::max();
        for (uint64_t lanes = 1; lanes <= walk_steps;) {
            const uint64_t lane_steps = walk_steps / lanes + (walk_steps % lanes != 0);
            if (lanes > 1 && lane_steps < kMinLaneSteps) break;
            if (one_lane_blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / lanes) break;
            const uint64_t blocks = one_lane_blocks * lanes;
            const uint64_t cost = (blocks / resident + (blocks % resident != 0)) * (lane_steps + layout.warm_rows);
            if (cost < best_cost) {
                best_cost = cost;
                steps = lane_steps;
            }
            if (lane_steps == 1) break;
            // The fewest lanes whose length is shorter.
            lanes = walk_steps / (lane_steps - 1) + (walk_steps % (lane_steps - 1) != 0);
        }
        if (steps == 0) steps = walk_steps;
    }
    steps = std::min<uint64_t>(steps, walk_steps);
    launch.steps_per_lane = static_cast<uint32_t>(steps);
    launch.lanes = walk_steps / steps + (walk_steps % steps != 0);
    if (one_lane_blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / launch.lanes)
        throw std::invalid_argument("Direct convNd: the launch needs more than 2^31 blocks.");
    launch.grid_blocks = static_cast<uint32_t>(one_lane_blocks * launch.lanes);
    return launch;
}

}  // namespace

DirectConvNdForward::Launch DirectConvNdForward::launchFor(uint64_t active_rows) const {
    return launchOf(source_.layout, spec_.output_size[0], kernel_.resident_blocks, steps_per_lane_, active_rows);
}

void DirectConvNdForward::run(const Tensor& x,
                              const Tensor& filter,
                              const std::vector<Tensor>& channel_operands,
                              Tensor& y,
                              uint64_t active_rows,
                              Stream& stream) const {
    if (active_rows == 0) return;
    if (active_rows >= std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct convNd: too many batch items.");
    if (channel_operands.size() != spec_.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct convNd: wrong number of epilogue channel operands.");
    requireDirectKernelTensor(x, device_num_, spec_.input_dtype, elementsOf(spec_.input_size, active_rows * spec_.channels), "x");
    requireDirectKernelTensor(y, device_num_, spec_.output_dtype, elementsOf(spec_.output_size, active_rows * spec_.channels), "y");
    requireDirectKernelTensor(filter, device_num_, spec_.filter_dtype, spec_.channels * source_.layout.taps, "filter");
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireDirectKernelTensor(channel_operands[i], device_num_, spec_.epilogue.channel_operands[i], spec_.channels, "channel operand");
    // Packets are loaded and stored at multiples of their size from the tensor's start.
    if (!x.isAligned(source_.input_packet_bytes) || !y.isAligned(source_.output_packet_bytes))
        throw std::invalid_argument("Direct convNd: x and y must be aligned to their packet size.");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct convNd: the stream is on another GPU.");

    const Launch launch = launchFor(active_rows);

    const void* x_pointer = x.getMemPtr<void>();
    const void* filter_pointer = filter.getMemPtr<void>();
    void* y_pointer = y.getMemPtr<void>();
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct convNd: at most 8 epilogue channel operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned int rows_argument = static_cast<unsigned int>(active_rows);
    unsigned int steps_argument = launch.steps_per_lane;

    void* arguments[5 + kMaxOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    arguments[count++] = &filter_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) {
        operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        arguments[count++] = &operand_pointers[i];
    }
    arguments[count++] = &y_pointer;
    arguments[count++] = &rows_argument;
    arguments[count++] = &steps_argument;

    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, source_.layout.block_threads, 1, 1, 0, stream, arguments, nullptr));
}

DirectConvNdGradient::DirectConvNdGradient(const DirectConvNd::GradientSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConvNd::emitGradient(spec)),
      device_num_(device_num),
      kernel_(compileDirectKernel(source_.source, source_.kernel_name, static_cast<uint32_t>(3 + spec_.forward.epilogue.channel_operands.size()),
                                  device_num, source_.layout.block_threads)) {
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
    if (rows_kernel_compiled_.load()) releaseDirectKernel(rows_kernel_);
}

const DirectConv1dKernel& DirectConvNdGradient::rowsKernel() const {
    if (!spec_.filter_gradient) throw std::logic_error("Direct convNd: the gradient kernel without sums has no second kernel.");
    std::call_once(rows_kernel_once_, [this] {
        rows_kernel_ = compileDirectKernel(source_.rows_source, source_.rows_kernel_name,
                                           static_cast<uint32_t>(3 + spec_.forward.epilogue.channel_operands.size()), device_num_,
                                           source_.layout.block_threads);
        rows_kernel_compiled_.store(true);
    });
    return rows_kernel_;
}

double DirectConvNdGradient::compileMilliseconds() const {
    return kernel_.compile_ms + finish_.compile_ms + (rows_kernel_compiled_.load() ? rows_kernel_.compile_ms : 0.0);
}

void DirectConvNdGradient::prepare(uint64_t active_rows) const { (void)kernelOf(launchFor(active_rows)); }

void DirectConvNdGradient::setStepsPerLane(uint32_t steps) { steps_per_lane_ = steps; }
void DirectConvNdGradient::setRowsPerSet(uint32_t rows) { rows_per_set_ = rows; }
void DirectConvNdGradient::setLoopKernel(bool every_launch) { loop_kernel_ = every_launch; }

DirectConvNdGradient::Launch DirectConvNdGradient::launchFor(uint64_t active_rows) const {
    Launch launch;
    // Without sums there are no sets, and one kernel.
    const bool every_launch_loops = loop_kernel_ && spec_.filter_gradient;
    const uint64_t one_item_resident = every_launch_loops ? rowsKernel().resident_blocks : kernel_.resident_blocks;
    static_cast<DirectConvNdForward::Launch&>(launch) =
        launchOf(source_.layout, spec_.forward.output_size[0], one_item_resident, steps_per_lane_, active_rows);
    launch.loop_kernel = every_launch_loops;
    if (active_rows == 0) return launch;
    const auto ceilOf = [](uint64_t a, uint64_t b) { return a / b + (a % b != 0); };
    // launchOf has checked that active_rows times a batch item's blocks fits a launch.
    const uint64_t lane_blocks = source_.layout.blocks_per_lane;
    uint64_t rows = spec_.filter_gradient ? std::min<uint64_t>(rows_per_set_, active_rows) : 1;
    if (rows == 0) {
        rows = 1;
        const uint64_t rounds = ceilOf(active_rows * launch.lanes * lane_blocks, std::max<uint64_t>(one_item_resident, 1));
        const bool one_lane = launch.lanes == 1;
        if (spec_.forward.input_size.size() == 2 &&
            (one_lane ? rounds >= DirectConvNd::kGradientRowsMinRounds : (steps_per_lane_ == 0 && rounds >= DirectConvNd::kGradientOneLaneMinRounds))) {
            // At one lane, of the second kernel's blocks: the most items a set that keep rounds times items. A launch
            // of r items a thread has at least one round, so no r past the rounds at one item keeps the product.
            const uint64_t resident = std::max<uint64_t>(rowsKernel().resident_blocks, 1);
            const uint64_t at_one = ceilOf(active_rows * lane_blocks, resident);
            uint64_t most = 1;
            for (uint64_t r = 2; r <= DirectConvNd::kGradientMaxRowsPerSet && r <= at_one && r <= active_rows; ++r) {
                if (ceilOf(ceilOf(active_rows, r) * lane_blocks, resident) * r == at_one) most = r;
            }
            if (most >= 2) {
                rows = most;
                launch.lanes = 1;
                launch.steps_per_lane = static_cast<uint32_t>(spec_.forward.output_size[0]);
            }
        }
    }
    const uint64_t groups = ceilOf(active_rows, rows);
    const uint64_t item_blocks = launch.lanes * lane_blocks;
    launch.rows_per_set = static_cast<uint32_t>(rows);
    launch.loop_kernel = every_launch_loops || rows > 1;
    launch.grid_blocks = static_cast<uint32_t>(groups * item_blocks);
    launch.sets = spec_.filter_gradient ? groups * launch.lanes * source_.sets_per_lane : 0;
    return launch;
}

namespace {

uint64_t scratchElementsOf(const DirectConvNdGradient::Launch& launch, uint64_t taps, uint64_t channels) {
    const uint64_t per_set = (taps + 1) * channels;
    if (launch.sets >= std::numeric_limits<uint32_t>::max() || launch.sets > (1ULL << 62) / per_set)
        throw std::invalid_argument("Direct convNd: too many sets of gradient sums.");
    return launch.sets * per_set;
}

}  // namespace

uint64_t DirectConvNdGradient::scratchElements(uint64_t active_rows) const {
    if (!spec_.filter_gradient || active_rows == 0) return 0;
    return scratchElementsOf(launchFor(active_rows), source_.layout.taps, spec_.forward.channels);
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
                               Stream& stream) const {
    if (active_rows == 0) return;
    if (active_rows >= std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct convNd: too many batch items.");
    const DirectConvNd::ForwardSpec& f = spec_.forward;
    if (channel_operands.size() != f.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct convNd: wrong number of epilogue channel operands.");
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct convNd: at most 8 epilogue channel operands.");
    const uint64_t y_elements = elementsOf(f.output_size, active_rows * f.channels);
    requireDirectKernelTensor(x, device_num_, f.input_dtype, elementsOf(f.input_size, active_rows * f.channels), "x");
    requireDirectKernelTensor(dy, device_num_, f.output_dtype, y_elements, "dy");
    const void* filter_pointer = nullptr;
    const void* operand_pointers[kMaxOperands] = {};
    if (source_.sums_z) {
        requireDirectKernelTensor(filter, device_num_, f.filter_dtype, f.channels * source_.layout.taps, "filter");
        filter_pointer = filter.getMemPtr<void>();
        for (size_t i = 0; i < channel_operands.size(); ++i) {
            requireDirectKernelTensor(channel_operands[i], device_num_, f.epilogue.channel_operands[i], f.channels, "channel operand");
            operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        }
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
    if (spec_.filter_gradient) {
        requireDirectKernelTensor(scratch, device_num_, DataType::FP32, scratchElementsOf(launch, source_.layout.taps, f.channels), "scratch");
        requireDirectKernelTensor(dw, device_num_, spec_.filter_gradient_dtype, f.channels * source_.layout.taps, "dw");
        scratch_pointer = scratch.getMemPtr<void>();
        dw_pointer = dw.getMemPtr<void>();
        if (source_.bias_gradient) {
            requireDirectKernelTensor(dbias, device_num_, spec_.bias_gradient_dtype, f.channels, "dbias");
            dbias_pointer = dbias.getMemPtr<void>();
        }
    }
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct convNd: the stream is on another GPU.");

    const void* x_pointer = x.getMemPtr<void>();
    const void* dy_pointer = dy.getMemPtr<void>();
    unsigned int rows_argument = static_cast<unsigned int>(active_rows);
    unsigned int steps_argument = launch.steps_per_lane;
    unsigned int rows_per_set_argument = launch.rows_per_set;
    const bool loops = launch.loop_kernel;
    void* arguments[8 + kMaxOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    arguments[count++] = &filter_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) arguments[count++] = &operand_pointers[i];
    arguments[count++] = &dy_pointer;
    arguments[count++] = &dz_pointer;
    arguments[count++] = &scratch_pointer;
    arguments[count++] = &rows_argument;
    arguments[count++] = &steps_argument;
    if (loops) arguments[count++] = &rows_per_set_argument;
    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernelOf(launch).function, launch.grid_blocks, 1, 1, source_.layout.block_threads, 1, 1, 0, stream, arguments, nullptr));
    if (!spec_.filter_gradient) return;

    const void* sums_pointer = scratch_pointer;
    unsigned int sets_argument = static_cast<unsigned int>(launch.sets);
    void* finish_arguments[] = {&sums_pointer, &dw_pointer, &dbias_pointer, &sets_argument};
    const uint64_t block_threads = DirectConvNd::kGradientFinishBlockThreads;
    const uint64_t blocks = source_.finish_threads / block_threads + (source_.finish_threads % block_threads != 0);
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) throw std::invalid_argument("Direct convNd: the finish has too many blocks.");
    CU_CHECK(cuLaunchKernel(finish_.function, static_cast<uint32_t>(blocks), 1, 1, DirectConvNd::kGradientFinishBlockThreads, 1, 1, 0, stream,
                            finish_arguments, nullptr));
}

}  // namespace ThorImplementation
