// The NCW and the channels-last direct conv1d kernels in one run, on the same rows: depthwise, same padding, stride 1,
// bias + ReLU (a bias alone with --epilogue=bias). Each kernel is its class, launched as the class launches it: the
// forward, and the backward with dX and dW, with dX alone and with dW alone, cold (rotating over sets of tensors of
// three times the L2 together) and warm
// (the same set every run: in L2 where a set fits, set_mib against the L2 in the first line). The channels-last specs
// are filled as DirectConv1dStage fills them; the NCW ones as thor_conv1d_benchmark did, with the backward's neighbors
// by its rule (to 64 taps; the channels-last ones go to 96).
//
//   thor_conv1d_kernel_compare [--taps=1,3,7,15,31,47,63] [--dtypes=bf16,fp32] [--shapes=16x512x2048,4x512x2048]
//                              [--modes=fwd,bwd,bwd_dx,bwd_dw,bwd_split] [--csv=<file>]
//                              [--epilogue=bias_relu|bias] [--layouts=ncw,channels_last]
//                              [--cl-packet=1|2|4|8] [--cl-pass=1|2|4|8|16] [--cl-forward-pass=1|2|4|8|16]
//                              [--cl-forward-together=1|2|4|8|16]
//
// --epilogue=bias gives both layouts' kernels a bias and no activation: the backward then has no derivative to take,
// so it does not sum Z again, and its time against the default's is what summing Z again costs.
// bwd_split, channels-last alone and only where asked for: dX and dW by a kernel each, after one that makes dZ where the
// epilogue has a derivative (DirectConv1d::planChannelsLastBackward), at any tap count; bwd is one kernel at any tap
// count. Which of them the layer takes is DirectConv1d::channelsLastBackwardSplits. The row's
// blocks and lanes are dW's kernel's, its registers the most of any kernel, its launches all of them.
// The --cl- flags are for measuring the channels-last kernels. The backward: the most channels a strand takes in place
// of the rule's (preferredMaxPacketElements) and the steps a pass in place of the rule's (preferredValuesPerPass). The
// forward: the outputs a pass in place of the rule's (preferredValuesPerStep), and the outputs whose sums it takes side by
// side in place of the rule's (preferredSumsTogether).
// block_threads is the threads of the row's blocks, and blocks_per_sm counts blocks of that size.
// lanes, launches and scratch_mib are the launch's: its lanes, 2 where a finish kernel follows the main one, and the
// scratch the two share. finish_us is the finish kernel alone, on the scratch the last run left (0 where there is
// none): what cold_us and warm_us hold of it.
// A shape is N x C x W; of the defaults, N 4 is the one whose sets fit the RTX 5090's L2. The NCW kernels stay in the
// tree though no layer runs them (Convolution1d is channels-last): this is where they are measured.

#include "benchmarks/DirectKernelTiming.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConv1dSource.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::DirectKernelTiming;

namespace {

struct Shape {
    uint64_t n, c, w;
};

// One instance of a row's tensors in one layout: x, y (the backward's dY) and dX.
struct Set {
    Tensor x, y, dx;
};

struct Row {
    std::string layout, dtype, mode;
    Shape shape{};
    uint32_t taps = 0;
    double cold_us = 0.0, warm_us = 0.0, set_mib = 0.0;
    uint32_t blocks = 0, blocks_per_sm = 0, registers = 0, packet = 0, launches = 1, block_threads = 256;
    uint64_t lanes = 0;
    double scratch_mib = 0.0, finish_us = 0.0;
    size_t instances = 0;
    double compile_ms = 0.0;
};

// A forward kernel of either layout: cold over the sets, then warm on the first.
template <typename Conv>
void timeForward(Row& row, const Conv& conv, std::vector<Set>& sets, const Tensor& filter, const std::vector<Tensor>& operands, Stream& stream) {
    const uint64_t n = row.shape.n;
    size_t next = 0;
    const auto cold = [&]() {
        Set& set = sets[next++ % sets.size()];
        conv.run(set.x, filter, operands, set.y, n, stream);
    };
    const auto warm = [&]() { conv.run(sets[0].x, filter, operands, sets[0].y, n, stream); };
    row.cold_us = medianMicroseconds(cold, stream);
    row.warm_us = medianMicroseconds(warm, stream);
    row.blocks = static_cast<uint32_t>(conv.launchFor(n).grid_blocks);
    row.lanes = conv.launchFor(n).lanes;
    row.blocks_per_sm = conv.blocksPerSm();
    row.registers = conv.registersPerThread();
    row.packet = conv.packetElements();
    row.compile_ms = conv.compileMilliseconds();
}

// A backward kernel of either layout, its second launch included where it has one.
template <typename Conv>
void timeBackward(Row& row,
                  const Conv& conv,
                  std::vector<Set>& sets,
                  const Tensor& filter,
                  const std::vector<Tensor>& operands,
                  Tensor& dw,
                  Tensor& dbias,
                  Stream& stream) {
    const uint64_t n = row.shape.n;
    Tensor scratch = randomTensor(DataType::FP32, {std::max<uint64_t>(conv.scratchElements(n), 4)}, stream);
    stream.synchronize();
    size_t next = 0;
    const auto cold = [&]() {
        Set& set = sets[next++ % sets.size()];
        conv.run(set.x, set.y, filter, operands, set.dx, dw, dbias, scratch, n, stream);
    };
    const auto warm = [&]() { conv.run(sets[0].x, sets[0].y, filter, operands, sets[0].dx, dw, dbias, scratch, n, stream); };
    row.cold_us = medianMicroseconds(cold, stream);
    row.warm_us = medianMicroseconds(warm, stream);
    row.blocks = static_cast<uint32_t>(conv.launchFor(n).grid_blocks);
    row.lanes = conv.launchFor(n).lanes;
    row.launches = conv.needsFinish(n) ? 2 : 1;
    if (conv.needsFinish(n)) {
        const auto finish = [&]() { conv.finish(scratch, dw, dbias, n, stream); };
        row.finish_us = medianMicroseconds(finish, stream);
    }
    row.scratch_mib = static_cast<double>(conv.scratchElements(n)) * 4.0 / 1048576.0;
    row.blocks_per_sm = conv.blocksPerSm();
    row.registers = conv.registersPerThread();
    row.packet = conv.packetElements();
    row.compile_ms = conv.compileMilliseconds();
}

// The backward by a kernel a gradient (bwd_split).
void timeSplitBackward(Row& row,
                       const ChannelsLastDirectConv1dBackwardKernels& conv,
                       std::vector<Set>& sets,
                       const Tensor& filter,
                       const std::vector<Tensor>& operands,
                       Tensor& dw,
                       Tensor& dbias,
                       Stream& stream) {
    const uint64_t n = row.shape.n;
    Tensor scratch = randomTensor(DataType::FP32, {std::max<uint64_t>(conv.scratchElements(n), 4)}, stream);
    stream.synchronize();
    size_t next = 0;
    const auto runOn = [&](Set& set) { conv.run(set.x, set.y, filter, operands, set.dx, dw, dbias, scratch, n, stream); };
    row.cold_us = medianMicroseconds([&]() { runOn(sets[next++ % sets.size()]); }, stream);
    row.warm_us = medianMicroseconds([&]() { runOn(sets[0]); }, stream);
    row.scratch_mib = static_cast<double>(conv.scratchElements(n)) * 4.0 / 1048576.0;
    const ChannelsLastDirectConv1dBackward& first = *conv.gradients().front();
    row.blocks = static_cast<uint32_t>(first.launchFor(n).grid_blocks);
    row.lanes = first.launchFor(n).lanes;
    row.blocks_per_sm = first.blocksPerSm();
    row.packet = first.packetElements();
    row.launches = 0;
    for (const ChannelsLastDirectConv1dForward* forward : {conv.preactivationGradient(), conv.inputGradient()}) {
        if (forward == nullptr) continue;
        ++row.launches;
        row.registers = std::max(row.registers, forward->registersPerThread());
        row.compile_ms += forward->compileMilliseconds();
    }
    for (const auto& gradient : conv.gradients()) {
        row.launches += gradient->needsFinish(n) ? 2 : 1;
        row.registers = std::max(row.registers, gradient->registersPerThread());
        row.compile_ms += gradient->compileMilliseconds();
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<uint32_t> taps_list = {1, 3, 7, 15, 31, 47, 63};
    std::vector<std::string> dtype_names = {"bf16", "fp32"};
    std::vector<Shape> shapes = {Shape{16, 512, 2048}, Shape{4, 512, 2048}};
    std::vector<std::string> mode_names = {"fwd", "bwd", "bwd_dx", "bwd_dw"};
    std::vector<std::string> layout_names = {"ncw", "channels_last"};
    std::string csv_path;
    uint32_t cl_packet = 0, cl_pass = 0, cl_forward_pass = 0, cl_forward_together = 0;  // 0: the rule
    bool activation = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--taps=", 0) == 0) {
            taps_list.clear();
            for (const std::string& item : splitList(arg.substr(7), ',')) taps_list.push_back(static_cast<uint32_t>(std::stoul(item)));
        } else if (arg.rfind("--dtypes=", 0) == 0) {
            dtype_names = splitList(arg.substr(9), ',');
        } else if (arg.rfind("--shapes=", 0) == 0) {
            shapes.clear();
            for (const std::string& item : splitList(arg.substr(9), ',')) {
                const std::vector<std::string> dims = splitList(item, 'x');
                if (dims.size() != 3) {
                    std::fprintf(stderr, "--shapes takes NxCxW, not %s\n", item.c_str());
                    return 2;
                }
                shapes.push_back(Shape{std::stoull(dims[0]), std::stoull(dims[1]), std::stoull(dims[2])});
            }
        } else if (arg.rfind("--csv=", 0) == 0) {
            csv_path = arg.substr(6);
        } else if (arg.rfind("--modes=", 0) == 0) {
            mode_names = splitList(arg.substr(8), ',');
            for (const std::string& name : mode_names) {
                if (name != "fwd" && name != "bwd" && name != "bwd_dx" && name != "bwd_dw" && name != "bwd_split") {
                    std::fprintf(stderr, "--modes takes fwd, bwd, bwd_dx, bwd_dw and bwd_split, not %s\n", name.c_str());
                    return 2;
                }
            }
        } else if (arg.rfind("--layouts=", 0) == 0) {
            layout_names = splitList(arg.substr(10), ',');
            for (const std::string& name : layout_names) {
                if (name != "ncw" && name != "channels_last") {
                    std::fprintf(stderr, "--layouts takes ncw and channels_last, not %s\n", name.c_str());
                    return 2;
                }
            }
        } else if (arg.rfind("--cl-packet=", 0) == 0) {
            cl_packet = static_cast<uint32_t>(std::stoul(arg.substr(12)));
            if (cl_packet != 1 && cl_packet != 2 && cl_packet != 4 && cl_packet != 8) {
                std::fprintf(stderr, "--cl-packet takes 1, 2, 4 or 8\n");
                return 2;
            }
        } else if (arg.rfind("--cl-pass=", 0) == 0) {
            cl_pass = static_cast<uint32_t>(std::stoul(arg.substr(10)));
            if (cl_pass != 1 && cl_pass != 2 && cl_pass != 4 && cl_pass != 8 && cl_pass != 16) {
                std::fprintf(stderr, "--cl-pass takes 1, 2, 4, 8 or 16\n");
                return 2;
            }
        } else if (arg.rfind("--cl-forward-pass=", 0) == 0) {
            cl_forward_pass = static_cast<uint32_t>(std::stoul(arg.substr(18)));
            if (cl_forward_pass != 1 && cl_forward_pass != 2 && cl_forward_pass != 4 && cl_forward_pass != 8 && cl_forward_pass != 16) {
                std::fprintf(stderr, "--cl-forward-pass takes 1, 2, 4, 8 or 16\n");
                return 2;
            }
        } else if (arg.rfind("--cl-forward-together=", 0) == 0) {
            cl_forward_together = static_cast<uint32_t>(std::stoul(arg.substr(22)));  // the spec's validation refuses what is no count
        } else if (arg.rfind("--epilogue=", 0) == 0) {
            const std::string name = arg.substr(11);
            if (name != "bias_relu" && name != "bias") {
                std::fprintf(stderr, "--epilogue takes bias_relu or bias\n");
                return 2;
            }
            activation = name == "bias_relu";
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    const int gpu = 0;
    Stream stream(gpu);
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, gpu);
    const uint64_t l2_bytes = static_cast<uint64_t>(properties.l2CacheSize);
    std::printf("# thor_conv1d_kernel_compare: %s, L2 %.0f MiB\n", properties.name, static_cast<double>(l2_bytes) / 1048576.0);
    const auto ruleOr = [](uint32_t value) { return value == 0 ? std::string("rule") : std::to_string(value); };
    std::printf("# channels-last backward: packet=%s pass=%s; forward: pass=%s together=%s; epilogue=%s\n", ruleOr(cl_packet).c_str(),
                ruleOr(cl_pass).c_str(), ruleOr(cl_forward_pass).c_str(), ruleOr(cl_forward_together).c_str(),
                activation ? "bias_relu" : "bias");
    const std::string header =
        "layout,dtype,n,c,w,taps,mode,cold_us,warm_us,blocks,blocks_per_sm,registers,packet,instances,set_mib,compile_ms,lanes,launches,scratch_mib,finish_us,block_threads";
    std::printf("%s\n", header.c_str());
    std::FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
    if (csv != nullptr) std::fprintf(csv, "%s\n", header.c_str());

    std::vector<Row> rows;
    const auto report = [&](const Row& row) {
        const std::string line =
            format("%s,%s,%lu,%lu,%lu,%u,%s,%.3f,%.3f,%u,%u,%u,%u,%zu,%.1f,%.1f,%lu,%u,%.2f,%.3f,%u", row.layout.c_str(), row.dtype.c_str(),
                   static_cast<unsigned long>(row.shape.n), static_cast<unsigned long>(row.shape.c), static_cast<unsigned long>(row.shape.w),
                   row.taps, row.mode.c_str(), row.cold_us, row.warm_us, row.blocks, row.blocks_per_sm, row.registers, row.packet,
                   row.instances, row.set_mib, row.compile_ms, static_cast<unsigned long>(row.lanes), row.launches, row.scratch_mib,
                   row.finish_us, row.block_threads);
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
        if (csv != nullptr) {
            std::fprintf(csv, "%s\n", line.c_str());
            std::fflush(csv);
        }
        rows.push_back(row);
    };
    // A kernel one layout does not have is a line of its own, not the end of the run.
    const auto attempt = [&](const Row& row, const std::function<void(Row&)>& time) {
        if (std::find(layout_names.begin(), layout_names.end(), row.layout) == layout_names.end()) return;
        Row timed = row;
        try {
            time(timed);
            report(timed);
        } catch (const std::exception& error) {
            std::printf("# %s %s n=%lu taps=%u %s: %s\n", row.layout.c_str(), row.dtype.c_str(), static_cast<unsigned long>(row.shape.n),
                        row.taps, row.mode.c_str(), error.what());
            std::fflush(stdout);
        }
    };

    struct Mode {
        const char* name;
        bool dx, dw;
    };
    const auto wanted = [&](const char* name) { return std::find(mode_names.begin(), mode_names.end(), name) != mode_names.end(); };
    std::vector<Mode> backward_modes;
    for (const Mode& mode : {Mode{"bwd", true, true}, Mode{"bwd_dx", true, false}, Mode{"bwd_dw", false, true}}) {
        if (wanted(mode.name)) backward_modes.push_back(mode);
    }

    for (const Shape& shape : shapes) {
        for (const std::string& dtype_name : dtype_names) {
            if (dtype_name != "bf16" && dtype_name != "fp32") {
                std::fprintf(stderr, "--dtypes takes bf16 and fp32, not %s\n", dtype_name.c_str());
                return 2;
            }
            const DataType dtype = dtype_name == "bf16" ? DataType::BF16 : DataType::FP32;
            const uint64_t element_bytes = dtype == DataType::BF16 ? 2 : 4;
            const uint64_t set_bytes = 3 * shape.n * shape.c * shape.w * element_bytes;
            const size_t instances = static_cast<size_t>(std::clamp<uint64_t>((3 * l2_bytes + set_bytes - 1) / std::max<uint64_t>(set_bytes, 1), 1, 16));
            std::vector<Set> ncw_sets, last_sets;
            for (size_t i = 0; i < instances; ++i) {
                const std::vector<uint64_t> ncw = {shape.n, shape.c, shape.w};
                const std::vector<uint64_t> last = {shape.n, shape.w, shape.c};
                ncw_sets.push_back(Set{randomTensor(dtype, ncw, stream), randomTensor(dtype, ncw, stream), randomTensor(dtype, ncw, stream)});
                last_sets.push_back(Set{randomTensor(dtype, last, stream), randomTensor(dtype, last, stream), randomTensor(dtype, last, stream)});
            }
            Tensor bias = randomTensor(dtype, {shape.c}, stream);
            Tensor dbias = randomTensor(DataType::FP32, {shape.c}, stream);
            const std::vector<Tensor> operands = {bias};
            stream.synchronize();

            for (uint32_t taps : taps_list) {
                if (taps == 0 || taps > DirectConv1d::kMaxChannelsLastKernelWidth) {
                    std::printf("# %u taps: the dense kernels have 1 to %u\n", taps,
                                static_cast<uint32_t>(DirectConv1d::kMaxChannelsLastKernelWidth));
                    continue;
                }
                Tensor ncw_filter = randomTensor(dtype, {shape.c, 1, taps}, stream);
                Tensor last_filter = randomTensor(dtype, {shape.c, taps, 1}, stream);
                Tensor ncw_dw = randomTensor(DataType::FP32, {shape.c, 1, taps}, stream);
                Tensor last_dw = randomTensor(DataType::FP32, {shape.c, taps, 1}, stream);
                stream.synchronize();

                DirectConv1d::DenseForwardSpec ncw_spec;
                ncw_spec.input_dtype = ncw_spec.filter_dtype = ncw_spec.output_dtype = dtype;
                ncw_spec.channels = shape.c;
                ncw_spec.channels_per_group = 1;
                ncw_spec.outputs_per_group = 1;
                ncw_spec.input_width = shape.w;
                ncw_spec.output_width = shape.w;
                ncw_spec.kernel_width = taps;
                ncw_spec.stride = 1;
                ncw_spec.dilation = 1;
                ncw_spec.pre_padding = (taps - 1) / 2;
                ncw_spec.epilogue = activation ? DirectConv1d::Epilogue::biasRelu(dtype) : DirectConv1d::Epilogue::bias(dtype);

                DirectConv1d::ChannelsLastForwardSpec last_spec;
                last_spec.input_dtype = last_spec.filter_dtype = last_spec.output_dtype = dtype;
                last_spec.channels = shape.c;
                last_spec.input_width = shape.w;
                last_spec.output_width = shape.w;
                last_spec.kernel_width = taps;
                last_spec.stride = 1;
                last_spec.dilation = 1;
                last_spec.pre_padding = (taps - 1) / 2;
                last_spec.epilogue = activation ? DirectConv1d::Epilogue::biasRelu(dtype) : DirectConv1d::Epilogue::bias(dtype);

                Row row;
                row.dtype = dtype_name;
                row.shape = shape;
                row.taps = taps;
                row.instances = instances;
                row.set_mib = static_cast<double>(set_bytes) / 1048576.0;

                if (wanted("fwd")) {
                    row.mode = "fwd";
                    row.layout = "ncw";
                    attempt(row, [&](Row& timed) {
                        DenseDirectConv1dForward conv(ncw_spec, gpu);
                        timeForward(timed, conv, ncw_sets, ncw_filter, operands, stream);
                    });
                    row.layout = "channels_last";
                    attempt(row, [&](Row& timed) {
                        DirectConv1d::ChannelsLastForwardSpec spec = last_spec;
                        spec.values_per_step = cl_forward_pass;
                        spec.sums_together = cl_forward_together;
                        ChannelsLastDirectConv1dForward conv(spec, gpu);
                        timed.block_threads = conv.threadsPerBlock();
                        timeForward(timed, conv, last_sets, last_filter, operands, stream);
                    });
                }

                for (const Mode& mode : backward_modes) {
                    row.mode = mode.name;
                    row.layout = "ncw";
                    attempt(row, [&](Row& timed) {
                        DirectConv1d::DenseBackwardSpec spec;
                        spec.forward = ncw_spec;
                        spec.input_gradient = mode.dx;
                        spec.filter_gradient = mode.dw;
                        if (!DirectConv1d::denseBackwardExists(spec)) throw std::runtime_error("the NCW backward has no such kernel");
                        spec.neighbors = DirectConv1d::preferredNeighbors(spec);
                        DenseDirectConv1dBackward conv(spec, gpu);
                        timeBackward(timed, conv, ncw_sets, ncw_filter, operands, ncw_dw, dbias, stream);
                    });
                    row.layout = "channels_last";
                    attempt(row, [&](Row& timed) {
                        DirectConv1d::ChannelsLastBackwardSpec spec;
                        spec.forward = last_spec;
                        spec.input_gradient = mode.dx;
                        spec.filter_gradient = mode.dw;
                        spec.forward.max_packet_elements = cl_packet != 0 ? cl_packet : DirectConv1d::preferredMaxPacketElements(spec);
                        spec.values_per_pass = cl_pass;
                        ChannelsLastDirectConv1dBackward conv(spec, gpu);
                        timeBackward(timed, conv, last_sets, last_filter, operands, last_dw, dbias, stream);
                    });
                }

                if (wanted("bwd_split")) {
                    row.mode = "bwd_split";
                    row.layout = "channels_last";
                    attempt(row, [&](Row& timed) {
                        DirectConv1d::ChannelsLastBackwardSpec spec;
                        spec.forward = last_spec;
                        spec.forward.max_packet_elements = cl_packet != 0 ? cl_packet : DirectConv1d::preferredMaxPacketElements(spec);
                        spec.values_per_pass = cl_pass;
                        const ChannelsLastDirectConv1dBackwardKernels conv(spec, gpu, /*split=*/true);
                        timeSplitBackward(timed, conv, last_sets, last_filter, operands, last_dw, dbias, stream);
                    });
                }
            }
        }
    }
    if (csv != nullptr) std::fclose(csv);

    // Side by side: channels-last over NCW, cold and warm.
    std::printf("\nSummary (microseconds; ratio: channels-last / NCW)\n");
    std::printf("%-5s %3s %5s %5s %5s %-7s | %9s %9s %6s | %9s %9s %6s\n", "dtype", "n", "c", "w", "taps", "mode", "ncw cold", "last cold",
                "ratio", "ncw warm", "last warm", "ratio");
    for (const Row& ncw : rows) {
        if (ncw.layout != "ncw") continue;
        for (const Row& last : rows) {
            if (last.layout != "channels_last" || last.dtype != ncw.dtype || last.mode != ncw.mode || last.taps != ncw.taps ||
                last.shape.n != ncw.shape.n || last.shape.c != ncw.shape.c || last.shape.w != ncw.shape.w) {
                continue;
            }
            std::printf("%-5s %3lu %5lu %5lu %5u %-7s | %9.2f %9.2f %6.3f | %9.2f %9.2f %6.3f\n", ncw.dtype.c_str(),
                        static_cast<unsigned long>(ncw.shape.n), static_cast<unsigned long>(ncw.shape.c),
                        static_cast<unsigned long>(ncw.shape.w), ncw.taps, ncw.mode.c_str(), ncw.cold_us, last.cold_us,
                        last.cold_us / ncw.cold_us, ncw.warm_us, last.warm_us, last.warm_us / ncw.warm_us);
        }
    }
    return 0;
}
