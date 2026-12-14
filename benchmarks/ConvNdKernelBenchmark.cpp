// Thor's direct depthwise convolution kernels of rank 2 and 3 (DirectConvNdForward), kernel by kernel, on the depthwise
// shapes thor_conv_production_benchmark runs through the Convolution2d and Convolution3d layers: the same case names,
// so a row here stands beside the layer's cuDNN row of that run (its fwd_us and fwd_tbps; the layer's forward is the
// convolution and then the epilogue's kernel, this kernel is both). The 9x9 and 11x11 rows are this benchmark's
// own: they are where the window kernel ends.
//
//   thor_convnd_kernel_benchmark [--cases=NAME[,NAME...]] [--dtypes=bf16,fp32] [--epilogue=bias_relu|bias] [--csv=<file>]
//                                [--pass=forward|dx|gradient] [--form=ring|window] [--window=M] [--window-block=T]
//                                [--packet=1|2|4|8] [--lane-steps=K] [--set-rows=R] [--loop-kernel] [--tile=T | --tile=TxT]
//                                [--block-packets=K] [--filter=registers|shared] [--ahead=1|2|3|4] [--max-instances=64]
//
// --cases keeps the cases whose name holds one of the texts. --pass=dx times the gradient of x from dZ in place of
// the forward (DirectConvNd::inputGradientSpec: no epilogue; the cases with a stride are lines saying it is not
// written). --pass=gradient times the gradient kernel and its finish (DirectConvNdGradient: dZ, dW and dBias from x
// and dY; with --epilogue=bias there is no activation, so no Z is summed and no dZ stored; its tbps is of x, filter, dY
// and the dZ it stores). The backward of a layer is the two together. --form is the kernel (DirectConvNd::ForwardForm; DirectConvNd::preferredForm where it is not given).
// The other flags are for measuring a kernel against its rules; a case a setting does not fit is a line saying so.
//   both kernels:  --packet, the most channels a thread takes (DirectConvNd::packetElements); --lane-steps, the
//                  steps a lane takes (DirectConvNdForward::launchFor).
//   --pass=gradient: --set-rows=R, the batch items a thread takes into one set of sums
//                  (DirectConvNdGradient::launchFor; 1 is the one-item kernel at the lanes rule's launch, more
//                  the kernel with the loop over them); --loop-kernel, every launch on the kernel with the loop
//                  (DirectConvNdGradient::setLoopKernel: with --set-rows=1, its walk against the one-item kernel's).
//   window kernel: --window=M, the outputs of the last axis a thread takes, which also makes --packet the channels
//                  it takes and not their most (DirectConvNd::preferredWindow where it is not given);
//                  --window-block=T, a block's threads (DirectConvNd::kWindowBlockThreads). Each implies
//                  --form=window.
//   ring kernel:   --tile with --block-packets, the block (the outputs it takes on each inner axis and its packets
//                  of channels, in place of DirectConvNd::preferredBlock); --filter, where the filter's taps are
//                  (registers up to DirectConvNd::kFilterRegisterBudget); --ahead, the steps ahead a row's loads are
//                  issued (DirectConvNd::kPreferredRowsAhead).
//
// cold_us: every run on another of `instances` sets of x and y, which together are at least 3 x L2 where
// --max-instances allows (rotation_mib says what a row got). warm_us: one set every run. Each is the median of 9
// passes of about 2 ms of runs. tbps is (x + filter + y bytes) / time, as the production benchmark's fwd_tbps.

#include "benchmarks/DirectKernelTiming.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConvNd.h"
#include "Utilities/Expression/DirectConvNdSource.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::DirectKernelTiming;

namespace {

struct Shape {
    std::string name;
    uint64_t n = 0, c = 0;
    std::vector<uint64_t> size;
    std::vector<uint32_t> filter;
    uint32_t stride = 1, dilation = 1;
};

std::string joined(const std::vector<uint64_t>& values) {
    std::string text;
    for (size_t i = 0; i < values.size(); ++i) text += (i == 0 ? "" : "x") + std::to_string(values[i]);
    return text;
}

std::string joined(const std::vector<uint32_t>& values) { return joined(std::vector<uint64_t>(values.begin(), values.end())); }

// The production benchmark's depthwise cases of rank 2 and 3 (its production and sweep suites), by its names.
std::vector<Shape> shapes() {
    std::vector<Shape> out = {
        {"mbv2_dw3x3_c144_56", 32, 144, {56, 56}, {3, 3}},
        {"mbv2_dw3x3_c576_14", 32, 576, {14, 14}, {3, 3}},
        {"cnx_dw7x7_c96_56", 32, 96, {56, 56}, {7, 7}},
        {"cnx_dw7x7_c384_14", 32, 384, {14, 14}, {7, 7}},
        {"vid_dw3x3x3_c128_8x28", 8, 128, {8, 28, 28}, {3, 3, 3}},
        {"vid_dw3x3x3_c64_16x56", 4, 64, {16, 56, 56}, {3, 3, 3}},
    };
    const auto sweep = [&](uint64_t n, uint64_t c, std::vector<uint64_t> size, std::vector<uint32_t> filter, uint32_t stride, uint32_t dilation) {
        Shape shape;
        shape.name = format("sw%zud_n%lu_c%lu-%lu_%s_k%s_s%u_d%u_g%lu_same", size.size(), static_cast<unsigned long>(n), static_cast<unsigned long>(c),
                            static_cast<unsigned long>(c), joined(size).c_str(), joined(filter).c_str(), stride, dilation, static_cast<unsigned long>(c));
        shape.n = n;
        shape.c = c;
        shape.size = std::move(size);
        shape.filter = std::move(filter);
        shape.stride = stride;
        shape.dilation = dilation;
        out.push_back(shape);
    };
    for (uint64_t c : {32, 96, 384, 1024}) {
        for (uint32_t k : {3, 5, 7}) sweep(32, c, {28, 28}, {k, k}, 1, 1);
    }
    for (uint64_t c : {96, 384}) {
        for (uint32_t k : {9, 11}) sweep(32, c, {28, 28}, {k, k}, 1, 1);
    }
    sweep(32, 96, {56, 56}, {3, 3}, 2, 1);
    sweep(32, 384, {28, 28}, {3, 3}, 1, 2);
    sweep(8, 64, {8, 28, 28}, {3, 3, 3}, 1, 1);
    sweep(8, 64, {8, 28, 28}, {5, 5, 5}, 1, 1);
    return out;
}

// One instance of a row's tensors.
struct Set {
    Tensor x, y;
};

// One instance of a gradient row's tensors.
struct GradientSet {
    Tensor x, dy, dz;
};

struct Row {
    std::string name, dtype;
    Shape shape;
    double cold_us = 0.0, warm_us = 0.0, bytes = 0.0, rotation_mib = 0.0, compile_ms = 0.0, scratch_mib = 0.0;
    size_t instances = 0;
    DirectConvNd::ForwardLayout layout;
    uint32_t registers = 0, blocks_per_sm = 0, blocks = 0, steps_per_lane = 0, rows_per_set = 1;
    uint64_t lanes = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> case_filters;
    std::vector<std::string> dtype_names = {"bf16", "fp32"};
    std::string csv_path;
    bool activation = true;
    bool gradient = false;   // --pass=dx
    bool sums_pass = false;  // --pass=gradient
    bool loop_kernel = false;
    uint32_t packet = 8, block_packets = 0, lane_steps = 0, set_rows = 0, ahead = 0, window_outputs = 0, window_block = 0;
    std::optional<DirectConvNd::ForwardForm> form;
    std::vector<uint32_t> tile;
    std::optional<bool> filter_in_registers;
    uint64_t max_instances = 64;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto number = [&](size_t prefix) { return static_cast<uint32_t>(std::stoul(arg.substr(prefix))); };
        if (arg.rfind("--cases=", 0) == 0) {
            case_filters = splitList(arg.substr(8), ',');
        } else if (arg.rfind("--dtypes=", 0) == 0) {
            dtype_names = splitList(arg.substr(9), ',');
        } else if (arg.rfind("--csv=", 0) == 0) {
            csv_path = arg.substr(6);
        } else if (arg.rfind("--epilogue=", 0) == 0) {
            const std::string name = arg.substr(11);
            if (name != "bias_relu" && name != "bias") {
                std::fprintf(stderr, "--epilogue takes bias_relu or bias\n");
                return 2;
            }
            activation = name == "bias_relu";
        } else if (arg.rfind("--pass=", 0) == 0) {
            const std::string name = arg.substr(7);
            if (name != "forward" && name != "dx" && name != "gradient") {
                std::fprintf(stderr, "--pass takes forward, dx or gradient\n");
                return 2;
            }
            gradient = name == "dx";
            sums_pass = name == "gradient";
        } else if (arg.rfind("--window-block=", 0) == 0) {
            window_block = number(15);
            if (window_block == 0 || window_block % 32 != 0 || window_block > DirectConvNd::kMaxBlockThreads) {
                std::fprintf(stderr, "--window-block takes a multiple of 32 up to %u\n", DirectConvNd::kMaxBlockThreads);
                return 2;
            }
            form = DirectConvNd::ForwardForm::Window;
        } else if (arg.rfind("--form=", 0) == 0) {
            const std::string name = arg.substr(7);
            if (name != "ring" && name != "window") {
                std::fprintf(stderr, "--form takes ring or window\n");
                return 2;
            }
            form = name == "window" ? DirectConvNd::ForwardForm::Window : DirectConvNd::ForwardForm::Ring;
        } else if (arg.rfind("--window=", 0) == 0) {
            window_outputs = number(9);
            if (window_outputs == 0 || window_outputs > DirectConvNd::kWindowMaxOutputs) {
                std::fprintf(stderr, "--window takes 1 to %u\n", DirectConvNd::kWindowMaxOutputs);
                return 2;
            }
            form = DirectConvNd::ForwardForm::Window;
        } else if (arg.rfind("--packet=", 0) == 0) {
            packet = number(9);
            if (packet != 1 && packet != 2 && packet != 4 && packet != 8) {
                std::fprintf(stderr, "--packet takes 1, 2, 4 or 8\n");
                return 2;
            }
        } else if (arg.rfind("--tile=", 0) == 0) {
            tile.clear();
            for (const std::string& item : splitList(arg.substr(7), 'x')) tile.push_back(static_cast<uint32_t>(std::stoul(item)));
        } else if (arg.rfind("--block-packets=", 0) == 0) {
            block_packets = number(16);
        } else if (arg.rfind("--filter=", 0) == 0) {
            const std::string name = arg.substr(9);
            if (name != "registers" && name != "shared") {
                std::fprintf(stderr, "--filter takes registers or shared\n");
                return 2;
            }
            filter_in_registers = name == "registers";
        } else if (arg.rfind("--lane-steps=", 0) == 0) {
            lane_steps = number(13);
        } else if (arg.rfind("--set-rows=", 0) == 0) {
            set_rows = number(11);
        } else if (arg == "--loop-kernel") {
            loop_kernel = true;
        } else if (arg.rfind("--ahead=", 0) == 0) {
            ahead = number(8);
            if (ahead == 0 || ahead > DirectConvNd::kMaxRowsAhead) {
                std::fprintf(stderr, "--ahead takes 1 to %u\n", DirectConvNd::kMaxRowsAhead);
                return 2;
            }
        } else if (arg.rfind("--max-instances=", 0) == 0) {
            max_instances = std::max<uint64_t>(1, std::stoull(arg.substr(16)));
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }
    if (tile.empty() != (block_packets == 0)) {
        std::fprintf(stderr, "--tile and --block-packets are set together\n");
        return 2;
    }
    if (form != DirectConvNd::ForwardForm::Ring && (!tile.empty() || filter_in_registers.has_value() || ahead != 0)) {
        std::fprintf(stderr, "--tile, --block-packets, --filter and --ahead are the ring kernel's: give them with --form=ring\n");
        return 2;
    }
    if (form != DirectConvNd::ForwardForm::Window && (window_outputs != 0 || window_block != 0)) {
        std::fprintf(stderr, "--window and --window-block are the window kernel's\n");
        return 2;
    }
    if ((set_rows != 0 || loop_kernel) && !sums_pass) {
        std::fprintf(stderr, "--set-rows and --loop-kernel are the gradient kernel's: give them with --pass=gradient\n");
        return 2;
    }
    const auto formName = [](DirectConvNd::ForwardForm f) { return f == DirectConvNd::ForwardForm::Window ? "window" : "ring"; };

    const int gpu = 0;
    Stream stream(gpu);
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, gpu);
    const uint64_t l2_bytes = static_cast<uint64_t>(properties.l2CacheSize);
    std::printf("# thor_convnd_kernel_benchmark: %s, L2 %.0f MiB\n", properties.name, static_cast<double>(l2_bytes) / 1048576.0);
    const auto ruleOr = [](uint32_t value) { return value == 0 ? std::string("rule") : std::to_string(value); };
    std::printf("# packet=%u block=%s filter=%s lane_steps=%s set_rows=%s ahead=%s epilogue=%s form=%s window=%s window_block=%s pass=%s loop_kernel=%d\n", packet,
                tile.empty() ? "rule" : (joined(tile) + " x " + std::to_string(block_packets) + " packets").c_str(),
                filter_in_registers.has_value() ? (filter_in_registers.value() ? "registers" : "shared") : "rule", ruleOr(lane_steps).c_str(),
                ruleOr(set_rows).c_str(), ruleOr(ahead).c_str(), gradient ? "none" : activation ? "bias_relu" : "bias", form.has_value() ? formName(form.value()) : "rule",
                ruleOr(window_outputs).c_str(), ruleOr(window_block).c_str(), gradient ? "dx" : sums_pass ? "gradient" : "forward", loop_kernel ? 1 : 0);
    const std::string header =
        "case,dtype,n,c,size,filter,stride,dilation,cold_us,warm_us,cold_tbps,warm_tbps,packet,block_packets,tile,slab,loads_per_row,"
        "ring_rows,rows_ahead,filter_in_registers,block_threads,shared_bytes,registers,blocks_per_sm,blocks,lanes,steps_per_lane,instances,"
        "rotation_mib,compile_ms,form,window_outputs,window_values,scratch_mib,rows_per_set";
    std::printf("%s\n", header.c_str());
    std::FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
    if (csv != nullptr) std::fprintf(csv, "%s\n", header.c_str());

    std::vector<Row> rows;
    for (const Shape& shape : shapes()) {
        if (!case_filters.empty() &&
            std::none_of(case_filters.begin(), case_filters.end(), [&](const std::string& text) { return shape.name.find(text) != std::string::npos; })) {
            continue;
        }
        for (const std::string& dtype_name : dtype_names) {
            if (dtype_name != "bf16" && dtype_name != "fp32") {
                std::fprintf(stderr, "--dtypes takes bf16 and fp32, not %s\n", dtype_name.c_str());
                return 2;
            }
            const DataType dtype = dtype_name == "bf16" ? DataType::BF16 : DataType::FP32;
            const uint64_t element_bytes = dtype == DataType::BF16 ? 2 : 4;
            const size_t rank = shape.size.size();

            // Same padding, the smaller half before, as the layer resolves it.
            DirectConvNd::ForwardSpec spec;
            spec.input_dtype = spec.filter_dtype = spec.output_dtype = dtype;
            spec.channels = shape.c;
            spec.input_size = shape.size;
            spec.kernel = shape.filter;
            uint64_t in_positions = 1, out_positions = 1, taps = 1;
            for (size_t axis = 0; axis < rank; ++axis) {
                const uint64_t out = (shape.size[axis] - 1) / shape.stride + 1;
                const uint64_t reach = static_cast<uint64_t>(shape.dilation) * (shape.filter[axis] - 1);
                const uint64_t needed = (out - 1) * shape.stride + reach + 1;
                const uint64_t padding = needed > shape.size[axis] ? needed - shape.size[axis] : 0;
                spec.output_size.push_back(out);
                spec.stride.push_back(shape.stride);
                spec.dilation.push_back(shape.dilation);
                spec.pre_padding.push_back(static_cast<uint32_t>(padding / 2));
                in_positions *= shape.size[axis];
                out_positions *= out;
                taps *= shape.filter[axis];
            }
            spec.epilogue = activation ? DirectConvNd::Epilogue::biasRelu(dtype) : DirectConvNd::Epilogue::bias(dtype);
            if (gradient) {
                // The kernel's x is dZ and its y is dX.
                try {
                    spec = DirectConvNd::inputGradientSpec(spec);
                } catch (const std::exception& error) {
                    std::printf("# %s %s: %s\n", shape.name.c_str(), dtype_name.c_str(), error.what());
                    continue;
                }
                std::swap(in_positions, out_positions);
            }
            spec.form = form;
            spec.window_outputs = window_outputs;
            spec.window_block_threads = window_block;
            spec.max_packet_elements = packet;
            spec.tile = tile;
            spec.packets_per_block = block_packets;
            spec.filter_in_registers = filter_in_registers;
            spec.rows_ahead = ahead;

            Row row;
            row.name = shape.name;
            row.dtype = dtype_name;
            row.shape = shape;
            try {
                const uint64_t x_bytes = shape.n * in_positions * shape.c * element_bytes;
                const uint64_t y_bytes = shape.n * out_positions * shape.c * element_bytes;
                const uint64_t set_bytes = x_bytes + y_bytes + (sums_pass && activation ? y_bytes : 0);
                row.bytes = static_cast<double>(set_bytes + shape.c * taps * element_bytes);
                row.instances = static_cast<size_t>(std::clamp<uint64_t>((3 * l2_bytes + set_bytes - 1) / set_bytes, 1, max_instances));
                row.rotation_mib = static_cast<double>(row.instances * set_bytes) / 1048576.0;
                std::vector<uint64_t> x_dims = {shape.n}, y_dims = {shape.n}, filter_dims = {shape.c};
                x_dims.insert(x_dims.end(), spec.input_size.begin(), spec.input_size.end());
                x_dims.push_back(shape.c);
                y_dims.insert(y_dims.end(), spec.output_size.begin(), spec.output_size.end());
                y_dims.push_back(shape.c);
                filter_dims.insert(filter_dims.end(), shape.filter.begin(), shape.filter.end());
                filter_dims.push_back(1);

                if (sums_pass) {
                    DirectConvNd::GradientSpec gradient_spec;
                    gradient_spec.forward = spec;
                    gradient_spec.store_dz = activation;
                    DirectConvNdGradient conv(gradient_spec, gpu);
                    conv.setStepsPerLane(lane_steps);
                    conv.setRowsPerSet(set_rows);
                    conv.setLoopKernel(loop_kernel);
                    std::vector<GradientSet> sets;
                    for (size_t i = 0; i < row.instances; ++i)
                        sets.push_back(GradientSet{randomTensor(dtype, x_dims, stream), randomTensor(dtype, y_dims, stream), randomTensor(dtype, y_dims, stream)});
                    Tensor filter = randomTensor(dtype, filter_dims, stream);
                    const std::vector<Tensor> operands = {randomTensor(dtype, {shape.c}, stream)};
                    Tensor dw = randomTensor(DataType::FP32, filter_dims, stream);
                    Tensor dbias = randomTensor(DataType::FP32, {shape.c}, stream);
                    // One scratch, as a stream's scratch pool hands the same one out.
                    Tensor scratch = randomTensor(DataType::FP32, {std::max<uint64_t>(conv.scratchElements(shape.n), 1)}, stream);
                    stream.synchronize();
                    size_t next = 0;
                    const auto cold = [&]() {
                        GradientSet& set = sets[next++ % sets.size()];
                        conv.run(set.x, filter, operands, set.dy, set.dz, dw, dbias, scratch, shape.n, stream);
                    };
                    const auto warm = [&]() { conv.run(sets[0].x, filter, operands, sets[0].dy, sets[0].dz, dw, dbias, scratch, shape.n, stream); };
                    row.cold_us = medianMicroseconds(cold, stream);
                    row.warm_us = medianMicroseconds(warm, stream);
                    row.layout = conv.layout();
                    // Of the kernel the launch ran: the one with the loop over batch items past one a set.
                    const DirectConvNdGradient::Launch launch = conv.launchFor(shape.n);
                    row.registers = conv.registersPerThread(launch);
                    row.blocks_per_sm = conv.blocksPerSm(launch);
                    row.compile_ms = conv.compileMilliseconds();
                    row.blocks = launch.grid_blocks;
                    row.lanes = launch.lanes;
                    row.steps_per_lane = launch.steps_per_lane;
                    row.rows_per_set = launch.rows_per_set;
                    row.scratch_mib = static_cast<double>(conv.scratchElements(shape.n)) * 4.0 / 1048576.0;
                } else {
                DirectConvNdForward conv(spec, gpu);
                conv.setStepsPerLane(lane_steps);
                std::vector<Set> sets;
                for (size_t i = 0; i < row.instances; ++i) sets.push_back(Set{randomTensor(dtype, x_dims, stream), randomTensor(dtype, y_dims, stream)});
                Tensor filter = randomTensor(dtype, filter_dims, stream);
                std::vector<Tensor> operands;
                if (!gradient) operands.push_back(randomTensor(dtype, {shape.c}, stream));
                stream.synchronize();

                size_t next = 0;
                const auto cold = [&]() {
                    Set& set = sets[next++ % sets.size()];
                    conv.run(set.x, filter, operands, set.y, shape.n, stream);
                };
                const auto warm = [&]() { conv.run(sets[0].x, filter, operands, sets[0].y, shape.n, stream); };
                row.cold_us = medianMicroseconds(cold, stream);
                row.warm_us = medianMicroseconds(warm, stream);
                row.layout = conv.layout();
                row.registers = conv.registersPerThread();
                row.blocks_per_sm = conv.blocksPerSm();
                row.compile_ms = conv.compileMilliseconds();
                const DirectConvNdForward::Launch launch = conv.launchFor(shape.n);
                row.blocks = launch.grid_blocks;
                row.lanes = launch.lanes;
                row.steps_per_lane = launch.steps_per_lane;
                }
            } catch (const std::exception& error) {
                // A block a case does not fit, or a kernel the device does not hold, is a line of its own.
                std::printf("# %s %s: %s\n", shape.name.c_str(), dtype_name.c_str(), error.what());
                std::fflush(stdout);
                continue;
            }
            const std::string line = format(
                "%s,%s,%lu,%lu,%s,%s,%u,%u,%.3f,%.3f,%.3f,%.3f,%u,%u,%s,%s,%u,%u,%u,%d,%u,%u,%u,%u,%u,%lu,%u,%zu,%.0f,%.1f,%s,%u,%u,%.2f,%u", row.name.c_str(),
                row.dtype.c_str(), static_cast<unsigned long>(shape.n), static_cast<unsigned long>(shape.c), joined(shape.size).c_str(),
                joined(shape.filter).c_str(), shape.stride, shape.dilation, row.cold_us, row.warm_us, row.bytes / row.cold_us * 1.0e-6,
                row.bytes / row.warm_us * 1.0e-6, row.layout.packet_elements, row.layout.packets_per_block, joined(row.layout.tile).c_str(),
                joined(row.layout.slab).c_str(), row.layout.loads_per_row, row.layout.ring_rows, row.layout.rows_ahead,
                row.layout.filter_in_registers ? 1 : 0,
                row.layout.block_threads, row.layout.shared_bytes, row.registers, row.blocks_per_sm, row.blocks, static_cast<unsigned long>(row.lanes),
                row.steps_per_lane, row.instances, row.rotation_mib, row.compile_ms, formName(row.layout.form), row.layout.window_outputs,
                row.layout.window_values, row.scratch_mib, row.rows_per_set);
            std::printf("%s\n", line.c_str());
            std::fflush(stdout);
            if (csv != nullptr) {
                std::fprintf(csv, "%s\n", line.c_str());
                std::fflush(csv);
            }
            rows.push_back(row);
        }
    }
    if (csv != nullptr) std::fclose(csv);

    std::printf("\nSummary (microseconds; TB/s of %s)\n", gradient ? "dZ + filter + dX" : sums_pass ? "x + filter + dY + the dZ stored" : "x + filter + y");
    std::printf("%-46s %-5s | %9s %7s | %9s %7s | %s\n", "case", "dtype", "cold", "TB/s", "warm", "TB/s", "thread (window kernel) or block (ring kernel)");
    for (const Row& row : rows) {
        std::printf("%-46s %-5s | %9.2f %7.3f | %9.2f %7.3f | ", row.name.c_str(), row.dtype.c_str(), row.cold_us, row.bytes / row.cold_us * 1.0e-6,
                    row.warm_us, row.bytes / row.warm_us * 1.0e-6);
        if (row.layout.form == DirectConvNd::ForwardForm::Window) {
            std::printf("window: %u outputs x %u channels, %u values, %u registers, %u blocks of %u\n", row.layout.window_outputs,
                        row.layout.packet_elements, row.layout.window_values, row.registers, row.blocks, row.layout.block_threads);
        } else {
            std::printf("ring: %s x %u packets of %u, %u threads, %u blocks\n", joined(row.layout.tile).c_str(), row.layout.packets_per_block,
                        row.layout.packet_elements, row.layout.block_threads, row.blocks);
        }
    }
    return 0;
}
