#include "Utilities/Expression/DirectConv1dSource.h"

#include "Utilities/Common/DeviceMathSource.h"
#include "Utilities/Common/RoundingSource.h"
#include "Utilities/Expression/DirectConvSourceText.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

// The text both direct generators write (DirectConvSourceText.h).
namespace ThorImplementation::DirectConvText {

bool isValueDType(DataType dtype) { return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16; }

bool isFp8DType(DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; }

uint32_t elementBytes(DataType dtype) { return dtype == DataType::FP32 ? 4U : isFp8DType(dtype) ? 1U : 2U; }

std::string storageType(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return "float";
        case DataType::FP16:
            return "__half";
        case DataType::BF16:
            return "__nv_bfloat16";
        case DataType::FP8_E4M3:
            return "__nv_fp8_e4m3";
        case DataType::FP8_E5M2:
            return "__nv_fp8_e5m2";
        case DataType::UINT32:
            return "unsigned int";
        case DataType::UINT64:
            return "unsigned long long";
        case DataType::INT64:
            return "long long";
        default:
            throw std::invalid_argument("Direct conv1d: unsupported dtype.");
    }
}

// A storage value as FP32.
std::string decode(const std::string& expr, DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return expr;
        case DataType::FP16:
            return "__half2float(" + expr + ")";
        case DataType::BF16:
            return "__bfloat162float(" + expr + ")";
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return "static_cast<float>(" + expr + ")";
        default:
            throw std::invalid_argument("Direct conv1d: unsupported value dtype.");
    }
}

// An FP32 value as storage, by Thor's round-to-nearest rule (thor/Rounding.h). A convolution's output is a plain
// store, not an accumulation, so it is never stochastically rounded.
std::string encode(const std::string& expr, DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return expr;
        case DataType::FP16:
            return "thor::rounding::toFp16(" + expr + ")";
        case DataType::BF16:
            return "thor::rounding::toBf16(" + expr + ")";
        case DataType::FP8_E4M3:
            return "thor::rounding::toE4m3(" + expr + ")";
        case DataType::FP8_E5M2:
            return "thor::rounding::toE5m2(" + expr + ")";
        default:
            throw std::invalid_argument("Direct conv1d: unsupported value dtype.");
    }
}

// Two FP32 values as one pair of a 16-bit or FP8 format: one conversion for both. a is the element at the lower address.
std::string encodePair(const std::string& a, const std::string& b, DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
            return "thor::rounding::toFp16x2(" + a + ", " + b + ")";
        case DataType::BF16:
            return "thor::rounding::toBf16x2(" + a + ", " + b + ")";
        case DataType::FP8_E4M3:
            return "thor::rounding::toE4m3x2(" + a + ", " + b + ")";
        case DataType::FP8_E5M2:
            return "thor::rounding::toE5m2x2(" + a + ", " + b + ")";
        default:
            throw std::invalid_argument("Direct conv1d: unsupported pair dtype.");
    }
}

std::string decodeFp8Pair(const std::string& pair) { return "static_cast<float2>(" + pair + ")"; }

std::string pairType(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
            return "__half2";
        case DataType::BF16:
            return "__nv_bfloat162";
        case DataType::FP8_E4M3:
            return "__nv_fp8x2_e4m3";
        case DataType::FP8_E5M2:
            return "__nv_fp8x2_e5m2";
        default:
            throw std::invalid_argument("Direct conv1d: unsupported pair dtype.");
    }
}

// The type one packet is loaded and stored as (the fused emitter's chunk types).
std::string packetType(uint32_t packet_bytes, DataType dtype) {
    if (packet_bytes == elementBytes(dtype)) return storageType(dtype);
    switch (packet_bytes) {
        case 16:
            return "float4";
        case 8:
            return "unsigned long long";
        case 4:
            return "unsigned int";
        case 2:
            return "unsigned short";
        default:
            throw std::logic_error("Direct conv1d: unsupported packet size.");
    }
}

// Element `lane` of a packet variable, as an lvalue of the storage type.
std::string packetLane(const std::string& packet, uint32_t packet_bytes, DataType dtype, uint32_t lane, bool for_write) {
    if (packet_bytes == elementBytes(dtype)) return packet;
    if (packet_bytes == 16 && dtype == DataType::FP32) {
        static const char* const components[4] = {"x", "y", "z", "w"};
        return packet + "." + components[lane];
    }
    return std::string("reinterpret_cast<") + (for_write ? "" : "const ") + storageType(dtype) + "*>(&" + packet + ")[" +
           std::to_string(lane) + "]";
}

void replaceAll(std::string& text, const std::string& from, const std::string& to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
}

std::string substitute(std::string text, uint32_t lane, size_t operands) {
    const std::string suffix = "_" + std::to_string(lane);
    replaceAll(text, "{acc}", "acc" + suffix);
    for (size_t i = 0; i < operands; ++i) replaceAll(text, "{e" + std::to_string(i) + "}", "e" + std::to_string(i) + suffix);
    // Value operands (the wide ragged forward's): vN_j, declared by the kernel before the epilogue.
    for (size_t i = 0; i < kMaxValueOperands; ++i) replaceAll(text, "{v" + std::to_string(i) + "}", "v" + std::to_string(i) + suffix);
    replaceAll(text, "{j}", suffix);
    return text;
}

// The epilogue's derivative at z: its statements written to ss, then the expression returned. operand(i) names channel
// operand i; `site` (an identifier) keeps the statements' names apart from those of every other place it is taken.
std::string derivativeAt(std::ostringstream& ss,
                         const std::string& indent,
                         const DirectConv1d::Epilogue& epilogue,
                         const std::string& z,
                         const std::function<std::string(size_t)>& operand,
                         const std::string& site) {
    const auto fill = [&](std::string text) {
        replaceAll(text, "{acc}", z);
        for (size_t i = 0; i < epilogue.channel_operands.size(); ++i) replaceAll(text, "{e" + std::to_string(i) + "}", operand(i));
        replaceAll(text, "{j}", "_" + site);
        return text;
    };
    for (const std::string& statement : epilogue.derivative_statements) ss << indent << fill(statement) << "\n";
    return fill(epilogue.derivative);
}

// From acc_0 ... acc_{P-1} (FP32): the epilogue, then one packet stored at `address` (a pointer to the output dtype).
// 16-bit outputs are converted two at a time.
std::vector<std::string> epilogueResults(std::ostringstream& ss, const std::string& indent, uint32_t P, const DirectConv1d::Epilogue& epilogue) {
    const size_t operands = epilogue.channel_operands.size();
    std::vector<std::string> results;
    for (uint32_t j = 0; j < P; ++j) {
        results.push_back("r_" + std::to_string(j));
        for (const std::string& statement : epilogue.statements) ss << indent << substitute(statement, j, operands) << "\n";
        ss << indent << "const float " << results.back() << " = " << substitute(epilogue.result, j, operands) << ";\n";
    }
    return results;
}

void epilogueAndStore(std::ostringstream& ss,
                      const std::string& indent,
                      uint32_t P,
                      const DirectConv1d::Epilogue& epilogue,
                      DataType output_dtype,
                      const std::string& address) {
    // An FP8 tensor is stored by blocks, with its scales, by the block store (Fp8BlockStore): not by this store.
    if (isFp8DType(output_dtype)) throw std::logic_error("Direct conv: the convolution kernels store no FP8 output.");
    const uint32_t out_bytes = P * elementBytes(output_dtype);
    const std::string out_packet = packetType(out_bytes, output_dtype);
    (void)epilogueResults(ss, indent, P, epilogue);
    ss << indent << out_packet << " y_out;\n";
    if (P >= 2 && elementBytes(output_dtype) == 2) {
        for (uint32_t j = 0; j < P; j += 2) {
            ss << indent << "reinterpret_cast<" << pairType(output_dtype) << "*>(&y_out)[" << j / 2 << "] = "
               << encodePair("r_" + std::to_string(j), "r_" + std::to_string(j + 1), output_dtype) << ";\n";
        }
    } else {
        for (uint32_t j = 0; j < P; ++j) {
            ss << indent << packetLane("y_out", out_bytes, output_dtype, j, /*for_write=*/true) << " = "
               << encode("r_" + std::to_string(j), output_dtype) << ";\n";
        }
    }
    if (out_bytes == elementBytes(output_dtype)) {
        ss << indent << "*(" << address << ") = y_out;\n";
    } else {
        ss << indent << "*reinterpret_cast<" << out_packet << "*>(" << address << ") = y_out;\n";
    }
}

// One packet of dtype, declared as `name`, from P FP32 values (value(j)). 16-bit elements are converted two at a time.
void encodePacket(std::ostringstream& ss,
                  const std::string& indent,
                  uint32_t P,
                  DataType dtype,
                  const std::string& name,
                  const std::function<std::string(uint32_t)>& value) {
    const uint32_t bytes = P * elementBytes(dtype);
    ss << indent << packetType(bytes, dtype) << " " << name << ";\n";
    if (P >= 2 && dtype != DataType::FP32) {
        for (uint32_t j = 0; j < P; j += 2) {
            ss << indent << "reinterpret_cast<" << pairType(dtype) << "*>(&" << name << ")[" << j / 2 << "] = "
               << encodePair(value(j), value(j + 1), dtype) << ";\n";
        }
    } else {
        for (uint32_t j = 0; j < P; ++j) {
            ss << indent << packetLane(name, bytes, dtype, j, /*for_write=*/true) << " = " << encode(value(j), dtype) << ";\n";
        }
    }
}

// "<the packet of packet_bytes at address (a pointer to dtype)> = ", to be followed by a packet value.
std::string storeAt(const std::string& address, uint32_t packet_bytes, DataType dtype) {
    if (packet_bytes == elementBytes(dtype)) return "*(" + address + ") = ";
    return "*reinterpret_cast<" + packetType(packet_bytes, dtype) + "*>(" + address + ") = ";
}

// The JIT includes for the formats a kernel converts, and "thor/Math.h": an epilogue may call Thor's device math (GELU's
// normcdf). That header is small and includes nothing, so every direct kernel takes it.
std::string formatIncludes(const std::vector<DataType>& dtypes) {
    bool fp16 = false;
    bool bf16 = false;
    bool fp8 = false;
    for (DataType dtype : dtypes) {
        fp16 = fp16 || dtype == DataType::FP16;
        bf16 = bf16 || dtype == DataType::BF16;
        fp8 = fp8 || isFp8DType(dtype);
    }
    std::string text;
    if (fp16) text += "#include <cuda_fp16.h>\n";
    if (bf16) text += "#include <cuda_bf16.h>\n";
    // FP8's section includes cuda_fp8.h itself, and brings FP16's.
    text += thor::rounding::jitInclude(fp16, bf16, fp8);
    text += thor::math::jitInclude();
    return text;
}

}  // namespace ThorImplementation::DirectConvText

namespace ThorImplementation::DirectConv1d {
using namespace DirectConvText;
namespace {

constexpr uint64_t kWarpSize = 32;

// Slots of a window that takes V values per pass: room for the R - 1 taps kept and the V newest, a multiple of V so
// that the slots come round after slots / V passes. V = 1: R.
uint32_t windowSlots(uint32_t R, uint32_t V) { return V * ((R + V - 1 + V - 1) / V); }

}  // namespace

Epilogue Epilogue::none() { return Epilogue{}; }

Epilogue Epilogue::bias(DataType bias_dtype) { return Epilogue{{bias_dtype}, {}, "({acc} + {e0})", "", 0}; }

Epilogue Epilogue::biasRelu(DataType bias_dtype) {
    // max(z + b, 0): the derivative at zero is taken as 0. The result is positive exactly where z + b is (but for a
    // positive value that rounds to zero when it is stored).
    Epilogue epilogue{{bias_dtype}, {}, "fmaxf({acc} + {e0}, 0.0f)", "(({acc} + {e0}) > 0.0f ? 1.0f : 0.0f)", 0};
    epilogue.result_derivative = "({y} > 0.0f ? 1.0f : 0.0f)";
    return epilogue;
}

void validate(const RaggedForwardSpec& spec) {
    if (!isValueDType(spec.input_dtype) || !isValueDType(spec.filter_dtype) || !isValueDType(spec.output_dtype))
        throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 values, filter and output.");
    for (DataType dtype : spec.epilogue.channel_operands) {
        if (!isValueDType(dtype)) throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 channel operands.");
    }
    if (spec.offsets_dtype != DataType::UINT32 && spec.offsets_dtype != DataType::UINT64)
        throw std::invalid_argument("Direct conv1d row offsets must be UINT32 or UINT64.");
    if (spec.channels == 0 || spec.channels > (1ULL << 31)) throw std::invalid_argument("Direct conv1d channels must be 1 ... 2^31.");
    // A fold holds no taps and takes wider filters (kMaxFoldKernelWidth), and so does the wide form (isWide).
    const uint32_t widest = spec.fold ? kMaxFoldKernelWidth : kMaxWideKernelWidth;
    if (spec.kernel_width == 0 || spec.kernel_width > widest)
        throw std::invalid_argument("Direct conv1d kernel width must be 1 ... " + std::to_string(widest) + (spec.fold ? " for a fold." : "."));
    const bool wide = isWide(spec), walks = spec.taps == Taps::WALK;
    if (walks && !walkTapsApply(spec))
        throw std::invalid_argument("Direct conv1d walk taps are not a fold's, and take at most " +
                                    std::to_string(kMaxChannelsLastKernelWidth) + " taps.");
    if (spec.reversed_filter && !wide && !walks) throw std::invalid_argument("Direct conv1d: only a wide filter and walk taps are read reversed.");
    if (!spec.epilogue.value_operands.empty() && !wide && !walks)
        throw std::invalid_argument("Direct conv1d: only the wide ragged forward and walk taps take value operands.");
    if (spec.epilogue.value_operands.size() > kMaxValueOperands)
        throw std::invalid_argument("Direct conv1d: at most " + std::to_string(kMaxValueOperands) + " value operands.");
    for (DataType dtype : spec.epilogue.value_operands) {
        if (!isValueDType(dtype)) throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 value operands.");
    }
    if (spec.dilation == 0 || spec.dilation > (1U << 20)) throw std::invalid_argument("Direct conv1d dilation must be 1 ... 2^20.");
    // A chunk's pre_padding is its whole filter's.
    const uint64_t span = static_cast<uint64_t>(spec.dilation) * ((spec.tap_chunk ? kMaxFoldKernelWidth : spec.kernel_width) - 1);
    if (spec.pre_padding > span)
        throw std::invalid_argument("Direct conv1d pre_padding must be at most dilation * (kernel_width - 1).");
    if (spec.tap_chunk && !spec.fold) throw std::invalid_argument("Direct conv1d: only a fold is a chunk of taps.");
    if (spec.running_sum && !spec.tap_chunk) throw std::invalid_argument("Direct conv1d: only a chunk of taps continues a running sum.");
    // A fold's planes of one value, and the elements between two of its taps, are element offsets in the source.
    if (spec.fold && static_cast<uint64_t>(spec.kernel_width) * spec.channels > (1ULL << 31))
        throw std::invalid_argument("Direct conv1d: a fold's planes are at most 2^31 elements a value.");
    if (spec.epilogue.result.empty()) throw std::invalid_argument("Direct conv1d epilogue result must not be empty.");
    if (spec.max_packet_elements != 1 && spec.max_packet_elements != 2 && spec.max_packet_elements != 4 && spec.max_packet_elements != 8)
        throw std::invalid_argument("Direct conv1d max_packet_elements must be 1, 2, 4 or 8.");
    if (spec.taps != Taps::GATHER && spec.taps != Taps::WINDOW && !walks) throw std::invalid_argument("Direct conv1d: unknown tap form.");
    if (spec.taps == Taps::WINDOW && !windowTapsApply(spec))
        throw std::invalid_argument("Direct conv1d window taps need dilation 1 and a kernel width of 2 ... " + std::to_string(kMaxKernelWidth) +
                                    ".");
    if (spec.values_per_step != 1 && spec.values_per_step != 2 && spec.values_per_step != 4 && spec.values_per_step != 8 &&
        spec.values_per_step != 16)
        throw std::invalid_argument("Direct conv1d values_per_step must be 1, 2, 4, 8 or 16.");
    if (spec.values_per_step != 1 && spec.taps == Taps::GATHER && !(wide && spec.dilation == 1))
        throw std::invalid_argument("Direct conv1d values_per_step above 1 needs window or walk taps, or a wide filter at dilation 1.");
    if (spec.fold && spec.taps != Taps::GATHER) throw std::invalid_argument("Direct conv1d: a fold takes gather taps.");
    if (spec.keep_preactivation && !spec.fold) throw std::invalid_argument("Direct conv1d: only a fold keeps its pre-activation.");
    if (spec.fold_group_channels != 0 && (!spec.fold || spec.channels % spec.fold_group_channels != 0))
        throw std::invalid_argument("Direct conv1d: a fold's group channels divide its channels.");
}

bool isWide(const RaggedForwardSpec& spec) {
    return !spec.fold && spec.taps != Taps::WALK && spec.kernel_width > kMaxKernelWidth;
}

bool windowTapsApply(const RaggedForwardSpec& spec) {
    return spec.dilation == 1 && spec.kernel_width >= 2 && spec.kernel_width <= kMaxKernelWidth && !isWide(spec);
}

bool walkTapsApply(const RaggedForwardSpec& spec) {
    return !spec.fold && spec.kernel_width >= 1 && spec.kernel_width <= kMaxChannelsLastKernelWidth;
}

uint64_t laneSlots(const RaggedForwardSpec& spec) {
    const uint64_t packets_per_row = spec.channels / packetElements(spec);
    if (spec.taps == Taps::GATHER) return packets_per_row;
    return (packets_per_row + kWarpSize - 1) / kWarpSize * kWarpSize;
}

namespace {
// Whether walk taps are the ones to use, from min_taps taps without a dilation.
bool walkTapsPreferred(const RaggedForwardSpec& spec, uint32_t min_taps) {
    if (spec.dilation > 1) min_taps = spec.dilation <= kWalkSmallDilation ? kWalkMinTapsDilated : kWalkMinTapsFarApart;
    return walkTapsApply(spec) && spec.kernel_width >= min_taps;
}
}  // namespace

Taps preferredTaps(const RaggedForwardSpec& spec) {
    if (walkTapsPreferred(spec, kWalkMinTaps)) return Taps::WALK;
    if (!windowTapsApply(spec) || spec.kernel_width < 4) return Taps::GATHER;
    RaggedForwardSpec window = spec;
    window.taps = Taps::WINDOW;
    const uint64_t slots = laneSlots(window);
    const uint64_t idle = slots - window.channels / packetElements(window);
    return idle * 4 > slots ? Taps::GATHER : Taps::WINDOW;
}

uint32_t packetElements(const RaggedForwardSpec& spec) {
    validate(spec);
    uint32_t widest = std::max(elementBytes(spec.input_dtype), elementBytes(spec.output_dtype));
    // A wide filter is read by tap in FP32, a packet of it a load, and so are its value operands.
    const bool wide = isWide(spec);
    if (wide) {
        widest = std::max(widest, 4U);
    }
    for (DataType dtype : spec.epilogue.value_operands) widest = std::max(widest, elementBytes(dtype));
    uint32_t packet = 1;
    // A fold's packet stays within a group of its planes.
    const uint64_t group = spec.fold_group_channels != 0 ? spec.fold_group_channels : spec.channels;
    // A fold and a wide filter hold no taps: the tap budget does not bound their packets.
    const uint32_t most = wide ? std::min(spec.max_packet_elements, kWidePacketElements) : spec.max_packet_elements;
    while (packet * 2 <= most && spec.channels % (packet * 2) == 0 && group % (packet * 2) == 0 &&
           packet * 2 * widest <= 16 && (spec.fold || wide || packet * 2 * spec.kernel_width <= kPacketTapBudget)) {
        packet *= 2;
    }
    return packet;
}

namespace {

// A ragged forward with walk taps as the dense one whose passes it takes. Its rows are the offsets', so the widths say nothing.
ChannelsLastForwardSpec walkShape(const RaggedForwardSpec& spec) {
    ChannelsLastForwardSpec shape;
    shape.input_dtype = spec.input_dtype;
    shape.filter_dtype = spec.filter_dtype;
    shape.output_dtype = spec.output_dtype;
    shape.channels = spec.channels;
    shape.input_width = shape.output_width = 1ULL << 31;
    shape.kernel_width = spec.kernel_width;
    shape.dilation = spec.dilation;
    shape.pre_padding = spec.pre_padding;
    shape.epilogue = spec.epilogue;
    shape.max_packet_elements = spec.max_packet_elements;
    shape.reversed_filter = spec.reversed_filter;
    return shape;
}

}  // namespace

uint32_t preferredValuesPerStep(const RaggedForwardSpec& spec) {
    if (spec.taps == Taps::WALK) return preferredValuesPerStep(walkShape(spec));
    // A wide filter: its values share their taps' loads where the taps are adjacent values.
    if (isWide(spec)) return spec.dilation == 1 ? kWideValuesPerStep : 1;
    if (spec.taps != Taps::WINDOW) return 1;
    return spec.kernel_width <= 8 ? 4 : 8;
}

namespace {
RaggedForwardSource emitRaggedWalk(const RaggedForwardSpec& spec);
}  // namespace

RaggedForwardSource emitRaggedForward(const RaggedForwardSpec& spec) {
    validate(spec);
    if (spec.taps == Taps::WALK) return emitRaggedWalk(spec);
    const uint32_t P = packetElements(spec);
    const uint32_t R = spec.kernel_width;
    const size_t operands = spec.epilogue.channel_operands.size();
    const uint32_t in_bytes = P * elementBytes(spec.input_dtype);
    const uint32_t out_bytes = P * elementBytes(spec.output_dtype);
    const std::string in_type = storageType(spec.input_dtype);
    const std::string out_type = storageType(spec.output_dtype);
    const std::string in_packet = packetType(in_bytes, spec.input_dtype);

    RaggedForwardSource out;
    out.kernel_name = spec.fold ? "thor_direct_conv1d_ragged_fold" : "thor_direct_conv1d_ragged_forward";
    out.packet_elements = P;
    out.packets_per_row = spec.channels / P;
    out.lane_slots = laneSlots(spec);
    out.input_packet_bytes = in_bytes;
    out.output_packet_bytes = out_bytes;
    const uint32_t V = spec.values_per_step;
    const uint32_t W = windowSlots(R, V);  // R for V = 1
    out.values_per_step = V;
    out.window_slots = spec.taps == Taps::WINDOW ? W : 0;

    const bool wide = isWide(spec);
    const size_t value_operands = spec.epilogue.value_operands.size();
    std::vector<DataType> dtypes = {spec.input_dtype, spec.output_dtype};
    if (!spec.fold && !wide) dtypes.push_back(spec.filter_dtype);
    dtypes.insert(dtypes.end(), spec.epilogue.channel_operands.begin(), spec.epilogue.channel_operands.end());
    dtypes.insert(dtypes.end(), spec.epilogue.value_operands.begin(), spec.epilogue.value_operands.end());

    std::ostringstream ss;
    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << in_type << "* x, const " << storageType(spec.offsets_dtype) << "* offsets";
    // A wide filter is read by tap, in FP32.
    if (!spec.fold) ss << ", const " << (wide ? std::string("float") : storageType(spec.filter_dtype)) << "* filter";
    if (spec.running_sum) ss << ", const float* s";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(spec.epilogue.channel_operands[i]) << "* e" << i;
    for (size_t i = 0; i < value_operands; ++i) ss << ", const " << storageType(spec.epilogue.value_operands[i]) << "* v" << i;
    ss << ", " << out_type << "* y" << (spec.keep_preactivation ? ", " + out_type + "* z" : std::string())
       << ", unsigned long long active_values, unsigned int num_rows, unsigned int values_per_lane"
       << (spec.tap_chunk ? ", unsigned int first_tap" : "") << ") {\n";
    ss << "  constexpr long long CHANNELS = " << spec.channels << "LL;\n";
    ss << "  constexpr unsigned long long PACKETS_PER_ROW = " << out.packets_per_row << "ULL;\n";
    ss << "  constexpr unsigned long long LANE_SLOTS = " << out.lane_slots << "ULL;\n";
    ss << "  constexpr unsigned int PACKET = " << P << "U;\n";
    ss << "  constexpr unsigned long long TAPS = " << R << "ULL;\n";
    if (spec.tap_chunk) {
        // The chunk's first tap is the whole filter's tap first_tap: PRE values back from there.
        ss << "  const long long PRE = " << spec.pre_padding << "LL - static_cast<long long>(first_tap) * " << spec.dilation << "LL;\n";
    } else {
        ss << "  constexpr long long PRE = " << spec.pre_padding << "LL;\n";
    }
    ss << "  constexpr long long SPAN = " << static_cast<uint64_t>(spec.dilation) * (R - 1) << "LL;\n";
    // A fold's x has R planes of CHANNELS elements per value.
    if (spec.fold) ss << "  constexpr long long PLANES = " << static_cast<uint64_t>(R) * spec.channels << "LL;\n";
    ss << "\n";

    // The strand's lane and channel packet.
    ss << "  const unsigned long long strand = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    ss << "  const unsigned long long lane = strand / LANE_SLOTS;\n";
    ss << "  const unsigned long long slot = strand % LANE_SLOTS;\n";
    if (out.lane_slots != out.packets_per_row) ss << "  if (slot >= PACKETS_PER_ROW) return;\n";
    ss << "  const unsigned int c0 = static_cast<unsigned int>(slot) * PACKET;\n";
    ss << "  const long long active = static_cast<long long>(active_values);\n";
    ss << "  const long long t_begin = static_cast<long long>(lane * values_per_lane);\n";
    ss << "  if (t_begin >= active) return;\n";
    ss << "  const long long t_end = (t_begin + values_per_lane < active) ? (t_begin + values_per_lane) : active;\n\n";

    // The strand's filter taps and channel operands, read once. A wide filter's taps are read as they are used.
    for (uint32_t j = 0; !spec.fold && !wide && j < P; ++j) {
        for (uint32_t k = 0; k < R; ++k) {
            ss << "  const float w" << k << "_" << j << " = "
               << decode("filter[static_cast<unsigned long long>(c0 + " + std::to_string(j) + "U) * TAPS + " + std::to_string(k) + "ULL]",
                         spec.filter_dtype)
               << ";\n";
        }
    }
    for (size_t i = 0; i < operands; ++i) {
        for (uint32_t j = 0; j < P; ++j) {
            ss << "  const float e" << i << "_" << j << " = "
               << decode("e" + std::to_string(i) + "[c0 + " + std::to_string(j) + "U]", spec.epilogue.channel_operands[i]) << ";\n";
        }
    }
    ss << "\n";

    // The row holding t_begin: offsets[row] <= t_begin < offsets[row + 1]. offsets[0] is 0 and offsets[num_rows] is
    // active_values, so the search never leaves [0, num_rows]; empty rows are never selected.
    ss << "  unsigned int row = 0U;\n";
    ss << "  unsigned int row_above = num_rows;\n";
    ss << "  while (row_above - row > 1U) {\n";
    ss << "    const unsigned int middle = row + ((row_above - row) >> 1);\n";
    ss << "    if (static_cast<long long>(offsets[middle]) <= t_begin) row = middle; else row_above = middle;\n";
    ss << "  }\n";
    ss << "  long long row_begin = static_cast<long long>(offsets[row]);\n";
    ss << "  long long row_end = static_cast<long long>(offsets[row + 1U]);\n\n";

    // Planes laid by group: the packet's group starts (c0 / m) * R * m into a value's planes, and a plane is m wide.
    const long long plane_step = static_cast<long long>(spec.fold && spec.fold_group_channels != 0 ? spec.fold_group_channels : spec.channels);
    if (spec.fold && plane_step != static_cast<long long>(spec.channels)) {
        ss << "  const " << in_type << "* const x_packet = x + c0 + static_cast<unsigned long long>(c0 / " << plane_step << "U) * "
           << static_cast<unsigned long long>(R - 1) * static_cast<unsigned long long>(plane_step) << "ULL;\n";
    } else {
        ss << "  const " << in_type << "* const x_packet = x + c0;\n";
    }
    ss << "  " << out_type << "* const y_packet = y + c0;\n";
    if (spec.keep_preactivation) ss << "  " << out_type << "* const z_packet = z + c0;\n";
    if (spec.running_sum) ss << "  const float* const s_packet = s + c0;\n";
    if (wide) ss << "  const float* const w_packet = filter + c0;  // tap k of the packet's channels: k * CHANNELS on\n";
    for (size_t i = 0; i < value_operands; ++i) {
        ss << "  const " << storageType(spec.epilogue.value_operands[i]) << "* const v" << i << "_packet = v" << i << " + c0;\n";
    }
    // Value t's packet is at element `at` of x_packet and y_packet. `at` steps with t, so no address is a product.
    ss << "  long long at = t_begin * CHANNELS;\n";
    // A fold's x steps by its own value size. A chunk's starts PRE values back (PRE is not a constant there), so its
    // loads are constants off x_at like any fold's.
    if (spec.fold) ss << "  long long x_at = " << (spec.tap_chunk ? "(t_begin - PRE)" : "t_begin") << " * PLANES;\n";

    const long long channels = static_cast<long long>(spec.channels);
    // The packet `values` values after value t's (negative: before); a fold's from the plane of `tap`. Only read where
    // the caller checked the row.
    const auto loadAt = [&](long long values, uint32_t tap = 0) {
        const std::string address =
            spec.fold ? "x_packet + (x_at + (" + std::to_string(values * R * channels + static_cast<long long>(tap) * plane_step) + "LL))"
                      : "x_packet + (at + (" + std::to_string(values * channels) + "LL))";
        if (in_bytes == elementBytes(spec.input_dtype)) return "*(" + address + ")";
        return "*reinterpret_cast<const " + in_packet + "*>(" + address + ")";
    };
    // Element j of a loaded packet variable, in FP32.
    const auto decoded = [&](const std::string& packet, uint32_t j) {
        return decode(packetLane(packet, in_bytes, spec.input_dtype, j, /*for_write=*/false), spec.input_dtype);
    };
    const auto advanceRow = [&](const std::string& indent) {
        ss << indent << "while (t >= row_end && row + 1U < num_rows) {\n";
        ss << indent << "  ++row;\n";
        ss << indent << "  row_begin = row_end;\n";
        ss << indent << "  row_end = static_cast<long long>(offsets[row + 1U]);\n";
        ss << indent << "}\n";
    };
    // What follows value t's sums acc_j: the pre-activation's store where it is kept, the epilogue, one packet store.
    // 16-bit outputs are converted two at a time.
    std::function<void(const std::string&)> storeResult;
    // Value t's convolution in FP32 (taps in ascending order, tap(k, j) being tap k of packet element j), then
    // storeResult.
    // The running sum of value t's packet, loaded: element j as text. Four elements a load where the packet has them.
    const auto loadRunningSum = [&](const std::string& indent) {
        std::vector<std::string> values;
        static const char* const components[4] = {"x", "y", "z", "w"};
        for (uint32_t j = 0; j < P; ++j) {
            if (P % 4 == 0) {
                if (j % 4 == 0) {
                    ss << indent << "const float4 s" << j / 4 << " = *reinterpret_cast<const float4*>(s_packet + (at + " << j << "LL));\n";
                }
                values.push_back("s" + std::to_string(j / 4) + "." + components[j % 4]);
            } else {
                ss << indent << "const float s" << j << " = s_packet[at + " << j << "LL];\n";
                values.push_back("s" + std::to_string(j));
            }
        }
        return values;
    };
    const auto resultAndStore = [&](const std::string& indent, const auto& tap) {
        const std::vector<std::string> sums = spec.running_sum ? loadRunningSum(indent) : std::vector<std::string>();
        for (uint32_t j = 0; j < P; ++j) {
            const std::string suffix = "_" + std::to_string(j);
            if (spec.fold) {
                ss << indent << "float acc" << suffix << " = " << (spec.running_sum ? sums[j] : tap(0U, j)) << ";\n";
                for (uint32_t k = spec.running_sum ? 0 : 1; k < R; ++k) {
                    ss << indent << "acc" << suffix << " = acc" << suffix << " + " << tap(k, j) << ";\n";
                }
                continue;
            }
            ss << indent << "float acc" << suffix << " = w0" << suffix << " * " << tap(0U, j) << ";\n";
            for (uint32_t k = 1; k < R; ++k) {
                ss << indent << "acc" << suffix << " = fmaf(w" << k << suffix << ", " << tap(k, j) << ", acc" << suffix << ");\n";
            }
        }
        storeResult(indent);
    };
    const auto storeResultImpl = [&](const std::string& indent) {
        if (spec.keep_preactivation) {
            // The sums before the epilogue, as the output stores them.
            encodePacket(ss, indent, P, spec.output_dtype, "z_out", [](uint32_t j) { return "acc_" + std::to_string(j); });
            ss << indent << storeAt("z_packet + at", out_bytes, spec.output_dtype) << "z_out;\n";
        }
        epilogueAndStore(ss, indent, P, spec.epilogue, spec.output_dtype, "y_packet + at");
    };
    storeResult = storeResultImpl;

    // A chunk's x_at already starts PRE values back.
    const long long pre = spec.tap_chunk ? 0 : static_cast<long long>(spec.pre_padding);
    if (spec.fold && R > kMaxKernelWidth) {
        // A wide fold: the taps a chunk at a time. Tap k of value t is TAP_STRIDE elements after tap k - 1 (dilation
        // values on, one plane up) and dilation values after it along the row, so a chunk's loads are constants off
        // the chunk's first tap. Inside the row every load is issued; at a row's ends each tap is checked.
        const uint32_t chunk_taps = kFoldTapChunk;
        const long long tap_stride = static_cast<long long>(spec.dilation) * static_cast<long long>(R) * channels + plane_step;
        const long long dilation = static_cast<long long>(spec.dilation);
        const auto chunkLoad = [&](uint32_t i) {
            const std::string address = "x_packet + (tap_at + (" + std::to_string(static_cast<long long>(i) * tap_stride) + "LL))";
            if (in_bytes == elementBytes(spec.input_dtype)) return "*(" + address + ")";
            return "*reinterpret_cast<const " + in_packet + "*>(" + address + ")";
        };
        // `taps` taps from the one at tap_at (value tap_position of the row), added to acc_j in ascending order. The
        // first chunk starts the sums with tap 0.
        const auto chunk = [&](const std::string& indent, uint32_t taps, bool first) {
            ss << indent << "{\n";
            for (uint32_t i = 0; i < taps; ++i) ss << indent << "  " << in_packet << " x" << i << "{};\n";
            ss << indent << "  if (inside) {\n";
            for (uint32_t i = 0; i < taps; ++i) ss << indent << "    x" << i << " = " << chunkLoad(i) << ";\n";
            ss << indent << "  } else {\n";
            for (uint32_t i = 0; i < taps; ++i) {
                const std::string position = "tap_position + " + std::to_string(static_cast<long long>(i) * dilation) + "LL";
                ss << indent << "    if (" << position << " >= row_begin && " << position << " < row_end) x" << i << " = " << chunkLoad(i) << ";\n";
            }
            ss << indent << "  }\n";
            for (uint32_t j = 0; j < P; ++j) {
                const std::string sum = "acc_" + std::to_string(j);
                for (uint32_t i = 0; i < taps; ++i) {
                    const std::string value = decoded("x" + std::to_string(i), j);
                    if (first && i == 0) {
                        ss << indent << "  " << sum << " = " << value << ";\n";
                    } else {
                        ss << indent << "  " << sum << " = " << sum << " + " << value << ";\n";
                    }
                }
            }
            ss << indent << "}\n";
        };
        const std::string chunk_step = "tap_at += " + std::to_string(static_cast<long long>(chunk_taps) * tap_stride) + "LL, tap_position += " +
                                       std::to_string(static_cast<long long>(chunk_taps) * dilation) + "LL";
        ss << "  for (long long t = t_begin; t < t_end; ++t, at += CHANNELS, x_at += PLANES) {\n";
        advanceRow("    ");
        ss << "    const long long p0 = t - PRE;\n";
        ss << "    const bool inside = p0 >= row_begin && p0 + SPAN < row_end;\n";
        // Tap 0 of value t: PRE values back, in plane 0.
        ss << "    long long tap_at = x_at - " << pre * static_cast<long long>(R) * channels << "LL;\n";
        ss << "    long long tap_position = p0;\n";
        ss << "   ";
        for (uint32_t j = 0; j < P; ++j) ss << " float acc_" << j << ";";
        ss << "\n";
        if (spec.running_sum) {
            const std::vector<std::string> sums = loadRunningSum("    ");
            for (uint32_t j = 0; j < P; ++j) ss << "    acc_" << j << " = " << sums[j] << ";\n";
        }
        chunk("    ", chunk_taps, /*first=*/!spec.running_sum);
        ss << "    " << chunk_step << ";\n";
        ss << "    for (unsigned int chunk = 1U; chunk < " << R / chunk_taps << "U; ++chunk, " << chunk_step << ") {\n";
        chunk("      ", chunk_taps, /*first=*/false);
        ss << "    }\n";
        if (R % chunk_taps != 0) chunk("    ", R % chunk_taps, /*first=*/false);
        storeResult("    ");
        ss << "  }\n";
    } else if (wide) {
        // A wide filter: the taps a chunk at a time, a packet of x and a packet of the filter by tap for each. Tap k of
        // value t is dilation values after tap k - 1 and its weights one tap (CHANNELS elements) on in the filter, or
        // back where the filter is read reversed, so a chunk's loads are constants off its first tap. Inside the row
        // every load of x is issued; at a row's ends each tap is checked. The products are added in ascending taps,
        // starting from tap 0's: the sum the kernels that hold their taps make.
        const uint32_t chunk_taps = kWideTapChunk;
        const long long dilation = static_cast<long long>(spec.dilation);
        const long long tap_stride = dilation * channels;
        const long long weight_stride = spec.reversed_filter ? -channels : channels;
        const uint32_t w_bytes = P * 4U;
        const std::string w_packet_type = packetType(w_bytes, DataType::FP32);
        const auto chunkLoad = [&](uint32_t i) {
            const std::string address = "x_packet + (tap_at + (" + std::to_string(static_cast<long long>(i) * tap_stride) + "LL))";
            if (in_bytes == elementBytes(spec.input_dtype)) return "*(" + address + ")";
            return "*reinterpret_cast<const " + in_packet + "*>(" + address + ")";
        };
        const auto weightLoad = [&](uint32_t i) {
            const std::string address = "w_packet + (w_at + (" + std::to_string(static_cast<long long>(i) * weight_stride) + "LL))";
            if (w_bytes == 4U) return "*(" + address + ")";
            return "*reinterpret_cast<const " + w_packet_type + "*>(" + address + ")";
        };
        const auto weight = [&](uint32_t i, uint32_t j) {
            return packetLane("w" + std::to_string(i), w_bytes, DataType::FP32, j, /*for_write=*/false);
        };
        const auto chunk = [&](const std::string& indent, uint32_t taps, bool first) {
            ss << indent << "{\n";
            for (uint32_t i = 0; i < taps; ++i) ss << indent << "  " << in_packet << " x" << i << "{};\n";
            ss << indent << "  if (inside) {\n";
            for (uint32_t i = 0; i < taps; ++i) ss << indent << "    x" << i << " = " << chunkLoad(i) << ";\n";
            ss << indent << "  } else {\n";
            for (uint32_t i = 0; i < taps; ++i) {
                const std::string position = "tap_position + " + std::to_string(static_cast<long long>(i) * dilation) + "LL";
                ss << indent << "    if (" << position << " >= row_begin && " << position << " < row_end) x" << i << " = " << chunkLoad(i) << ";\n";
            }
            ss << indent << "  }\n";
            for (uint32_t i = 0; i < taps; ++i) ss << indent << "  const " << w_packet_type << " w" << i << " = " << weightLoad(i) << ";\n";
            for (uint32_t j = 0; j < P; ++j) {
                const std::string sum = "acc_" + std::to_string(j);
                for (uint32_t i = 0; i < taps; ++i) {
                    const std::string value = decoded("x" + std::to_string(i), j);
                    if (first && i == 0) {
                        ss << indent << "  " << sum << " = " << weight(i, j) << " * " << value << ";\n";
                    } else {
                        ss << indent << "  " << sum << " = fmaf(" << weight(i, j) << ", " << value << ", " << sum << ");\n";
                    }
                }
            }
            ss << indent << "}\n";
        };
        const std::string chunk_step = "tap_at += " + std::to_string(static_cast<long long>(chunk_taps) * tap_stride) + "LL, tap_position += " +
                                       std::to_string(static_cast<long long>(chunk_taps) * dilation) + "LL, w_at += " +
                                       std::to_string(static_cast<long long>(chunk_taps) * weight_stride) + "LL";
        // The value operands at the value `ahead` values after t, for the epilogue.
        const auto valueOperands = [&](const std::string& indent, uint32_t ahead) {
            for (size_t i = 0; i < value_operands; ++i) {
                const DataType dtype = spec.epilogue.value_operands[i];
                const uint32_t bytes = P * elementBytes(dtype);
                const std::string name = "v" + std::to_string(i);
                const std::string address =
                    ahead == 0 ? name + "_packet + at" : name + "_packet + (at + (" + std::to_string(static_cast<long long>(ahead) * channels) + "LL))";
                ss << indent << "const " << packetType(bytes, dtype) << " " << name << "_loaded = "
                   << (bytes == elementBytes(dtype) ? "*(" + address + ")" : "*reinterpret_cast<const " + packetType(bytes, dtype) + "*>(" + address + ")")
                   << ";\n";
                for (uint32_t j = 0; j < P; ++j) {
                    ss << indent << "const float " << name << "_" << j << " = "
                       << decode(packetLane(name + "_loaded", bytes, dtype, j, /*for_write=*/false), dtype) << ";\n";
                }
            }
        };
        // Tap 0 of value t: PRE values back; its weights are the filter's first tap, or its last.
        const auto firstTap = [&](const std::string& indent) {
            ss << indent << "long long tap_at = at - " << pre * channels << "LL;\n";
            ss << indent << "long long tap_position = p0;\n";
            ss << indent << "long long w_at = " << (spec.reversed_filter ? static_cast<long long>(R - 1) * channels : 0LL) << "LL;\n";
        };
        // One value: its taps a chunk at a time, the epilogue, the store.
        const auto single = [&](const std::string& indent) {
            ss << indent << "const long long p0 = t - PRE;\n";
            ss << indent << "const bool inside = p0 >= row_begin && p0 + SPAN < row_end;\n";
            firstTap(indent);
            ss << indent;
            for (uint32_t j = 0; j < P; ++j) ss << "float acc_" << j << "; ";
            ss << "\n";
            chunk(indent, chunk_taps, /*first=*/true);
            ss << indent << chunk_step << ";\n";
            ss << indent << "for (unsigned int chunk = 1U; chunk < " << R / chunk_taps << "U; ++chunk, " << chunk_step << ") {\n";
            chunk(indent + "  ", chunk_taps, /*first=*/false);
            ss << indent << "}\n";
            if (R % chunk_taps != 0) chunk(indent, R % chunk_taps, /*first=*/false);
            valueOperands(indent, 0);
            storeResult(indent);
        };
        if (V == 1) {
            ss << "  for (long long t = t_begin; t < t_end; ++t, at += CHANNELS) {\n";
            advanceRow("    ");
            single("    ");
            ss << "  }\n";
        } else {
            // V values a pass (dilation 1): values t ... t + V - 1 of one row read the taps' values p0 ... p0 + R + V - 2
            // between them, so a chunk of `taps` taps is taps + V - 1 loads of x, decoded once, and `taps` of the filter
            // for taps * V * P multiply-adds, the V sums side by side. Each sum is the one value's sum in its order:
            // bitwise equal to one value a pass. Where a row or a lane has fewer than V values left, the pass computes
            // V all the same (its loads are checked against the row, so it reads nothing outside it) and stores the ones
            // left: no value goes a tap a load.
            const auto passChunk = [&](const std::string& indent, uint32_t taps, bool first) {
                const uint32_t loads = taps + V - 1;
                ss << indent << "{\n";
                for (uint32_t m = 0; m < loads; ++m) ss << indent << "  " << in_packet << " x" << m << "{};\n";
                ss << indent << "  if (inside) {\n";
                for (uint32_t m = 0; m < loads; ++m) ss << indent << "    x" << m << " = " << chunkLoad(m) << ";\n";
                ss << indent << "  } else {\n";
                for (uint32_t m = 0; m < loads; ++m) {
                    const std::string position = "tap_position + " + std::to_string(m) + "LL";
                    ss << indent << "    if (" << position << " >= row_begin && " << position << " < row_end) x" << m << " = " << chunkLoad(m) << ";\n";
                }
                ss << indent << "  }\n";
                for (uint32_t i = 0; i < taps; ++i) ss << indent << "  const " << w_packet_type << " w" << i << " = " << weightLoad(i) << ";\n";
                for (uint32_t m = 0; m < loads; ++m) {
                    for (uint32_t j = 0; j < P; ++j) {
                        ss << indent << "  const float d" << m << "_" << j << " = " << decoded("x" + std::to_string(m), j) << ";\n";
                    }
                }
                for (uint32_t i = 0; i < taps; ++i) {
                    for (uint32_t v = 0; v < V; ++v) {
                        for (uint32_t j = 0; j < P; ++j) {
                            const std::string sum = "a" + std::to_string(v) + "_" + std::to_string(j);
                            const std::string value = "d" + std::to_string(v + i) + "_" + std::to_string(j);
                            if (first && i == 0) {
                                ss << indent << "  " << sum << " = " << weight(i, j) << " * " << value << ";\n";
                            } else {
                                ss << indent << "  " << sum << " = fmaf(" << weight(i, j) << ", " << value << ", " << sum << ");\n";
                            }
                        }
                    }
                }
                ss << indent << "}\n";
            };
            ss << "  long long t = t_begin;\n";
            ss << "  while (t < t_end) {\n";
            advanceRow("    ");
            ss << "    const long long run_end = row_end < t_end ? row_end : t_end;\n";
            ss << "    for (; t < run_end; t += " << V << "LL, at += " << static_cast<long long>(V) * channels << "LL) {\n";
            ss << "      const long long left = run_end - t;  // values this pass stores: " << V << ", or the row's or the lane's last\n";
            ss << "      const long long p0 = t - PRE;\n";
            ss << "      const bool inside = p0 >= row_begin && p0 + " << (static_cast<uint64_t>(R - 1) + V - 1) << "LL < row_end;\n";
            firstTap("      ");
            for (uint32_t v = 0; v < V; ++v) {
                ss << "     ";
                for (uint32_t j = 0; j < P; ++j) ss << " float a" << v << "_" << j << ";";
                ss << "\n";
            }
            passChunk("      ", chunk_taps, /*first=*/true);
            ss << "      " << chunk_step << ";\n";
            ss << "      for (unsigned int chunk = 1U; chunk < " << R / chunk_taps << "U; ++chunk, " << chunk_step << ") {\n";
            passChunk("        ", chunk_taps, /*first=*/false);
            ss << "      }\n";
            if (R % chunk_taps != 0) passChunk("      ", R % chunk_taps, /*first=*/false);
            for (uint32_t v = 0; v < V; ++v) {
                ss << "      " << (v == 0 ? std::string("{") : "if (left > " + std::to_string(v) + "LL) {") << "\n";
                for (uint32_t j = 0; j < P; ++j) ss << "        float acc_" << j << " = a" << v << "_" << j << ";\n";
                valueOperands("        ", v);
                epilogueAndStore(ss, "        ", P, spec.epilogue, spec.output_dtype,
                                 v == 0 ? std::string("y_packet + at") : "y_packet + (at + (" + std::to_string(static_cast<long long>(v) * channels) + "LL))");
                ss << "      }\n";
            }
            ss << "    }\n";
            // The last pass may have stepped past the run's end.
            ss << "    if (t > run_end) {\n";
            ss << "      t = run_end;\n";
            ss << "      at = t * CHANNELS;\n";
            ss << "    }\n";
            ss << "  }\n";
        }
    } else if (spec.taps == Taps::GATHER) {
        ss << "  for (long long t = t_begin; t < t_end; ++t, at += CHANNELS" << (spec.fold ? ", x_at += PLANES" : "") << ") {\n";
        advanceRow("    ");
        // The taps: tap k is the value at p0 + k * dilation, zero outside the row.
        ss << "    const long long p0 = t - PRE;\n";
        for (uint32_t k = 0; k < R; ++k) ss << "    " << in_packet << " x" << k << "{};\n";
        ss << "    if (p0 >= row_begin && p0 + SPAN < row_end) {\n";
        for (uint32_t k = 0; k < R; ++k) {
            ss << "      x" << k << " = " << loadAt(static_cast<long long>(k) * spec.dilation - pre, k) << ";\n";
        }
        ss << "    } else {\n";
        for (uint32_t k = 0; k < R; ++k) {
            const long long step = static_cast<long long>(k) * spec.dilation;
            const std::string position = "p0 + " + std::to_string(step) + "LL";
            ss << "      if (" << position << " >= row_begin && " << position << " < row_end) x" << k << " = " << loadAt(step - pre, k)
               << ";\n";
        }
        ss << "    }\n";
        resultAndStore("    ", [&](uint32_t k, uint32_t j) { return decoded("x" + std::to_string(k), j); });
        ss << "  }\n";
    } else {
        // The window: R slots of P decoded taps. In phase f, tap k is slot (f + k) % R, so the slot that held the
        // oldest tap of one value takes the newest tap of the next and nothing is moved.
        // With V values per pass the window has W slots and a pass's base slot moves on by V.
        const auto slot = [&](uint32_t index, uint32_t j) { return "s" + std::to_string(index % W) + "_" + std::to_string(j); };
        const auto decodeInto = [&](const std::string& indent, uint32_t index, const std::string& packet) {
            for (uint32_t j = 0; j < P; ++j) ss << indent << slot(index, j) << " = " << decoded(packet, j) << ";\n";
        };
        // Loads the packet `values` values after t's into a slot when in_row holds, else zeroes the slot.
        const auto fillSlot = [&](const std::string& indent, uint32_t index, long long values, const std::string& in_row) {
            ss << indent << "if (" << in_row << ") {\n";
            ss << indent << "  const " << in_packet << " v = " << loadAt(values) << ";\n";
            decodeInto(indent + "  ", index, "v");
            ss << indent << "} else {\n";
            for (uint32_t j = 0; j < P; ++j) ss << indent << "  " << slot(index, j) << " = 0.0f;\n";
            ss << indent << "}\n";
        };
        for (uint32_t index = 0; index < W; ++index) {
            ss << " ";
            for (uint32_t j = 0; j < P; ++j) ss << " float " << slot(index, j) << " = 0.0f;";
            ss << "\n";
        }
        ss << "  long long t = t_begin;\n";
        ss << "  while (t < t_end) {\n";
        advanceRow("    ");
        // A lane's first value and each row's first value: taps 0 ... R-2 of t. Inside the row, the R - 1 loads are
        // issued before any is used, so they are in flight together; at a row's edges each tap is checked.
        ss << "    {\n";
        ss << "      const long long p0 = t - PRE;\n";
        ss << "      if (p0 >= row_begin && p0 + " << (R - 2) << "LL < row_end) {\n";
        for (uint32_t k = 0; k + 1 < R; ++k) {
            ss << "        const " << in_packet << " v" << k << " = " << loadAt(static_cast<long long>(k) - pre) << ";\n";
        }
        for (uint32_t k = 0; k + 1 < R; ++k) decodeInto("        ", k, "v" + std::to_string(k));
        ss << "      } else {\n";
        for (uint32_t k = 0; k + 1 < R; ++k) {
            const std::string position = "p0 + " + std::to_string(k) + "LL";
            fillSlot("        ", k, static_cast<long long>(k) - pre, position + " >= row_begin && " + position + " < row_end");
        }
        ss << "      }\n";
        ss << "    }\n";
        // To the end of the row or of the lane: one load per value, the newest tap. It is never before the row
        // (pre_padding <= R - 1), so only the row's end is checked.
        const long long ahead = static_cast<long long>(R - 1) - pre;
        ss << "    const long long run_end = row_end < t_end ? row_end : t_end;\n";
        ss << "    for (;;) {\n";
        for (uint32_t phase = 0; V == 1 && phase < R; ++phase) {
            ss << "      {\n";
            fillSlot("        ", phase + R - 1, ahead, "t + " + std::to_string(ahead) + "LL < row_end");
            resultAndStore("        ", [&](uint32_t k, uint32_t j) { return slot(phase + k, j); });
            ss << "      }\n";
            ss << "      ++t;\n";
            ss << "      at += CHANNELS;\n";
            ss << "      if (t >= run_end) break;\n";
        }
        // V values per pass, t ... t + V - 1. In the pass with base slot b, tap k of value t + v is slot b + v + k and
        // the newest tap of value t + v goes to slot b + R - 1 + v.
        for (uint32_t base = 0; V > 1 && base < W; base += V) {
            ss << "      {\n";
            // The V newest packets, loaded before anything waits for one of them. Past the row's end: zeros.
            for (uint32_t v = 0; v < V; ++v) ss << "        " << in_packet << " n" << v << "{};\n";
            ss << "        if (t + " << (ahead + V - 1) << "LL < row_end) {\n";
            for (uint32_t v = 0; v < V; ++v) ss << "          n" << v << " = " << loadAt(ahead + v) << ";\n";
            ss << "        } else {\n";
            for (uint32_t v = 0; v < V; ++v) {
                ss << "          if (t + " << (ahead + v) << "LL < row_end) n" << v << " = " << loadAt(ahead + v) << ";\n";
            }
            ss << "        }\n";
            // The V sums side by side, each in ascending taps. Taps below R - V are in the window already: those
            // multiply-adds do not wait for the loads.
            const uint32_t first_new = R > V ? R - V : 0;
            for (uint32_t k = 0; k < R; ++k) {
                if (k == first_new) {
                    for (uint32_t v = 0; v < V; ++v) decodeInto("        ", base + R - 1 + v, "n" + std::to_string(v));
                }
                for (uint32_t v = 0; v < V; ++v) {
                    for (uint32_t j = 0; j < P; ++j) {
                        const std::string sum = "a" + std::to_string(v) + "_" + std::to_string(j);
                        const std::string weight = "w" + std::to_string(k) + "_" + std::to_string(j);
                        if (k == 0) {
                            ss << "        float " << sum << " = " << weight << " * " << slot(base + v, j) << ";\n";
                        } else {
                            ss << "        " << sum << " = fmaf(" << weight << ", " << slot(base + v + k, j) << ", " << sum << ");\n";
                        }
                    }
                }
            }
            // A value past the row's or the lane's end is not stored.
            for (uint32_t v = 0; v < V; ++v) {
                ss << "        " << (v == 0 ? std::string("{") : "if (t + " + std::to_string(v) + "LL < run_end) {") << "\n";
                for (uint32_t j = 0; j < P; ++j) ss << "          float acc_" << j << " = a" << v << "_" << j << ";\n";
                epilogueAndStore(ss, "          ", P, spec.epilogue, spec.output_dtype,
                                 "y_packet + (at + (" + std::to_string(static_cast<long long>(v) * channels) + "LL))");
                ss << "        }\n";
            }
            ss << "      }\n";
            ss << "      t += " << V << "LL;\n";
            ss << "      at += " << static_cast<long long>(V) * channels << "LL;\n";
            ss << "      if (t >= run_end) break;\n";
        }
        ss << "    }\n";
        if (V > 1) {
            // The last pass may have stepped past the run's end.
            ss << "    if (t > run_end) {\n";
            ss << "      t = run_end;\n";
            ss << "      at = t * CHANNELS;\n";
            ss << "    }\n";
        }
        ss << "  }\n";
    }
    ss << "}\n";

    out.source = ss.str();
    return out;
}

void validate(const DenseForwardSpec& spec) {
    if (!isValueDType(spec.input_dtype) || !isValueDType(spec.filter_dtype) || !isValueDType(spec.output_dtype))
        throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 values, filter and output.");
    for (DataType dtype : spec.epilogue.channel_operands) {
        if (!isValueDType(dtype)) throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 channel operands.");
    }
    if (!spec.epilogue.value_operands.empty())
        throw std::invalid_argument("Direct conv1d: only the wide ragged forward takes value operands.");
    if (spec.channels == 0 || spec.channels > (1ULL << 31)) throw std::invalid_argument("Direct conv1d channels must be 1 ... 2^31.");
    if (spec.outputs_per_group == 0 || spec.channels % spec.outputs_per_group != 0)
        throw std::invalid_argument("Direct conv1d outputs_per_group must divide the output channels.");
    if (spec.channels_per_group == 0 || spec.channels_per_group > (1ULL << 31) / (spec.channels / spec.outputs_per_group))
        throw std::invalid_argument("Direct conv1d input channels must be 1 ... 2^31.");
    if (spec.input_width == 0 || spec.input_width > (1ULL << 31) || spec.output_width == 0 || spec.output_width > (1ULL << 31))
        throw std::invalid_argument("Direct conv1d widths must be 1 ... 2^31.");
    if (spec.kernel_width == 0 || spec.kernel_width > kMaxKernelWidth)
        throw std::invalid_argument("Direct conv1d kernel width must be 1 ... " + std::to_string(kMaxKernelWidth) + ".");
    if (spec.stride == 0 || spec.stride > (1U << 16)) throw std::invalid_argument("Direct conv1d stride must be 1 ... 2^16.");
    if (spec.dilation == 0 || spec.dilation > (1U << 20)) throw std::invalid_argument("Direct conv1d dilation must be 1 ... 2^20.");
    if (spec.channels_per_group * spec.kernel_width > kMaxTapsPerOutput)
        throw std::invalid_argument("Direct conv1d covers at most " + std::to_string(kMaxTapsPerOutput) +
                                    " filter taps per output channel (channels_per_group * kernel_width).");
    if (spec.pre_padding > static_cast<uint64_t>(spec.dilation) * (spec.kernel_width - 1))
        throw std::invalid_argument("Direct conv1d pre_padding must be at most dilation * (kernel_width - 1).");
    if (spec.epilogue.result.empty()) throw std::invalid_argument("Direct conv1d epilogue result must not be empty.");
    if (spec.max_packet_elements != 1 && spec.max_packet_elements != 2 && spec.max_packet_elements != 4 && spec.max_packet_elements != 8)
        throw std::invalid_argument("Direct conv1d max_packet_elements must be 1, 2, 4 or 8.");
}

uint32_t packetElements(const DenseForwardSpec& spec) {
    validate(spec);
    const uint32_t widest = std::max(elementBytes(spec.input_dtype), elementBytes(spec.output_dtype));
    uint32_t packet = 1;
    while (packet * 2 <= spec.max_packet_elements && spec.input_width % (packet * 2) == 0 && spec.output_width % (packet * 2) == 0 &&
           packet * 2 * widest <= 16) {
        packet *= 2;
    }
    return packet;
}

DenseForwardSource emitDenseForward(const DenseForwardSpec& spec) {
    validate(spec);
    const uint32_t P = packetElements(spec);
    const uint32_t R = spec.kernel_width;
    const size_t operands = spec.epilogue.channel_operands.size();
    const uint32_t in_bytes = P * elementBytes(spec.input_dtype);
    const uint32_t out_bytes = P * elementBytes(spec.output_dtype);
    const std::string in_type = storageType(spec.input_dtype);
    const std::string out_type = storageType(spec.output_dtype);
    const std::string in_packet = packetType(in_bytes, spec.input_dtype);

    // Output j of a packet reads tap k at input position (packet's first position) * stride + rel, with
    // rel = j * stride + k * dilation - pre_padding: element `lane` of the input packet `packet` packets after the
    // one at (packet's first position) * stride. Rows start on packet boundaries, so both are known here.
    struct Element {
        long long packet;
        uint32_t lane;
        bool operator<(const Element& other) const { return packet != other.packet ? packet < other.packet : lane < other.lane; }
        bool operator==(const Element& other) const { return packet == other.packet && lane == other.lane; }
    };
    const auto elementOf = [&](uint32_t k, uint32_t j) {
        const long long rel = static_cast<long long>(j) * spec.stride + static_cast<long long>(k) * spec.dilation - spec.pre_padding;
        const long long packet = rel >= 0 ? rel / P : -((-rel + P - 1) / P);
        return Element{packet, static_cast<uint32_t>(rel - packet * P)};
    };
    std::vector<Element> elements;
    for (uint32_t k = 0; k < R; ++k) {
        for (uint32_t j = 0; j < P; ++j) elements.push_back(elementOf(k, j));
    }
    std::sort(elements.begin(), elements.end());
    elements.erase(std::unique(elements.begin(), elements.end()), elements.end());
    std::vector<long long> packets;
    for (const Element& element : elements) {
        if (packets.empty() || packets.back() != element.packet) packets.push_back(element.packet);
    }
    const auto packetIndex = [&](long long packet) {
        return static_cast<size_t>(std::lower_bound(packets.begin(), packets.end(), packet) - packets.begin());
    };

    DenseForwardSource out;
    out.kernel_name = "thor_direct_conv1d_dense_forward";
    out.packet_elements = P;
    const uint64_t cg = spec.channels_per_group;
    out.lane_slots = spec.channels * (spec.output_width / P);
    out.input_channels = spec.channels / spec.outputs_per_group * cg;
    out.input_packets = static_cast<uint32_t>(packets.size());
    out.input_packet_bytes = in_bytes;
    out.output_packet_bytes = out_bytes;

    std::vector<DataType> dtypes = {spec.input_dtype, spec.filter_dtype, spec.output_dtype};
    dtypes.insert(dtypes.end(), spec.epilogue.channel_operands.begin(), spec.epilogue.channel_operands.end());

    std::ostringstream ss;
    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << in_type << "* x, const " << storageType(spec.filter_dtype) << "* filter";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(spec.epilogue.channel_operands[i]) << "* e" << i;
    ss << ", " << out_type << "* y, unsigned int active_rows, unsigned int rows_per_lane) {\n";
    ss << "  constexpr long long CHANNELS_OUT = " << spec.channels << "LL;\n";
    ss << "  constexpr long long CHANNELS_IN = " << out.input_channels << "LL;\n";
    ss << "  constexpr long long GROUP_IN = " << cg << "LL;\n";
    ss << "  constexpr long long GROUP_OUT = " << spec.outputs_per_group << "LL;\n";
    ss << "  constexpr long long W_IN = " << spec.input_width << "LL;\n";
    ss << "  constexpr long long W_OUT = " << spec.output_width << "LL;\n";
    ss << "  constexpr long long PACKET = " << P << "LL;\n";
    ss << "  constexpr long long STRIDE = " << spec.stride << "LL;\n";
    ss << "  constexpr long long TAPS = " << R << "LL;\n";
    ss << "  constexpr unsigned long long PACKETS_OUT = " << spec.output_width / P << "ULL;\n";
    ss << "  constexpr long long PACKETS_IN = " << spec.input_width / P << "LL;\n";
    ss << "  constexpr unsigned long long LANE_SLOTS = " << out.lane_slots << "ULL;\n\n";

    // The strand's lane (batch items), output channel and packet.
    ss << "  const unsigned long long strand = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    ss << "  const unsigned long long lane = strand / LANE_SLOTS;\n";
    ss << "  const unsigned long long slot = strand % LANE_SLOTS;\n";
    ss << "  const long long co = static_cast<long long>(slot / PACKETS_OUT);\n";
    ss << "  const long long group = co / GROUP_OUT;\n";
    ss << "  const long long q = static_cast<long long>(slot % PACKETS_OUT);\n";
    ss << "  const long long n_begin = static_cast<long long>(lane * rows_per_lane);\n";
    ss << "  if (n_begin >= static_cast<long long>(active_rows)) return;\n";
    ss << "  const long long n_end = (n_begin + rows_per_lane < static_cast<long long>(active_rows)) ? (n_begin + rows_per_lane) : "
          "static_cast<long long>(active_rows);\n\n";

    // The output channel's cg * R filter taps and its operands, read once. Every packet element shares them.
    for (uint64_t ci = 0; ci < cg; ++ci) {
        for (uint32_t k = 0; k < R; ++k) {
            ss << "  const float w" << ci << "_" << k << " = "
               << decode("filter[(co * GROUP_IN + " + std::to_string(ci) + "LL) * TAPS + " + std::to_string(k) + "LL]", spec.filter_dtype)
               << ";\n";
        }
    }
    for (size_t i = 0; i < operands; ++i) {
        ss << "  const float e" << i << "_0 = " << decode("e" + std::to_string(i) + "[co]", spec.epilogue.channel_operands[i]) << ";\n";
        for (uint32_t j = 1; j < P; ++j) ss << "  const float e" << i << "_" << j << " = e" << i << "_0;\n";
    }
    ss << "\n";

    // Which input packets are inside the row: the same for every batch item.
    ss << "  const long long q_in = q * STRIDE;\n";
    ss << "  const bool interior = q_in + (" << packets.front() << "LL) >= 0 && q_in + (" << packets.back() << "LL) < PACKETS_IN;\n";
    for (size_t i = 0; i < packets.size(); ++i) {
        ss << "  const bool ok" << i << " = q_in + (" << packets[i] << "LL) >= 0 && q_in + (" << packets[i] << "LL) < PACKETS_IN;\n";
    }
    // Element offsets of the strand's packets in the first batch item (the group's first input row, and the output
    // row); they step by one batch item.
    ss << "  long long in_at = (n_begin * CHANNELS_IN + group * GROUP_IN) * W_IN + q_in * PACKET;\n";
    ss << "  long long out_at = (n_begin * CHANNELS_OUT + co) * W_OUT + q * PACKET;\n";
    ss << "  constexpr long long IN_STEP = CHANNELS_IN * W_IN;\n";
    ss << "  constexpr long long OUT_STEP = CHANNELS_OUT * W_OUT;\n";

    // Packet `packet` of the group's input row ci.
    const auto load = [&](uint64_t ci, long long packet) {
        const long long offset = static_cast<long long>(ci * spec.input_width) + packet * static_cast<long long>(P);
        const std::string address = "x + (in_at + (" + std::to_string(offset) + "LL))";
        if (in_bytes == elementBytes(spec.input_dtype)) return "*(" + address + ")";
        return "*reinterpret_cast<const " + in_packet + "*>(" + address + ")";
    };
    const auto elementName = [&](const Element& element) {
        return "x" + std::to_string(packetIndex(element.packet)) + "_" + std::to_string(element.lane);
    };
    ss << "  for (long long n = n_begin; n < n_end; ++n, in_at += IN_STEP, out_at += OUT_STEP) {\n";
    for (uint32_t j = 0; j < P; ++j) ss << "    float acc_" << j << ";\n";
    // One input row at a time: its packets, each needed element in FP32 once, then its taps of every output.
    for (uint64_t ci = 0; ci < cg; ++ci) {
        ss << "    {\n";
        for (size_t i = 0; i < packets.size(); ++i) ss << "      " << in_packet << " v" << i << "{};\n";
        ss << "      if (interior) {\n";
        for (size_t i = 0; i < packets.size(); ++i) ss << "        v" << i << " = " << load(ci, packets[i]) << ";\n";
        ss << "      } else {\n";
        for (size_t i = 0; i < packets.size(); ++i) ss << "        if (ok" << i << ") v" << i << " = " << load(ci, packets[i]) << ";\n";
        ss << "      }\n";
        for (const Element& element : elements) {
            ss << "      const float " << elementName(element) << " = "
               << decode(packetLane("v" + std::to_string(packetIndex(element.packet)), in_bytes, spec.input_dtype, element.lane,
                                    /*for_write=*/false),
                         spec.input_dtype)
               << ";\n";
        }
        for (uint32_t j = 0; j < P; ++j) {
            for (uint32_t k = 0; k < R; ++k) {
                const std::string weight = "w" + std::to_string(ci) + "_" + std::to_string(k);
                if (ci == 0 && k == 0) {
                    ss << "      acc_" << j << " = " << weight << " * " << elementName(elementOf(k, j)) << ";\n";
                } else {
                    ss << "      acc_" << j << " = fmaf(" << weight << ", " << elementName(elementOf(k, j)) << ", acc_" << j << ");\n";
                }
            }
        }
        ss << "    }\n";
    }
    epilogueAndStore(ss, "    ", P, spec.epilogue, spec.output_dtype, "y + out_at");
    ss << "  }\n";
    ss << "}\n";

    out.source = ss.str();
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Dense [N, W, C] (channels last), forward.

static bool isSumsTogether(uint32_t sums) { return sums == 1 || sums == 2 || sums == 4 || sums == 8 || sums == 16; }

void validate(const ChannelsLastForwardSpec& spec) {
    if (!isValueDType(spec.input_dtype) || !isValueDType(spec.filter_dtype) || !isValueDType(spec.output_dtype))
        throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 values, filter and output.");
    for (DataType dtype : spec.epilogue.channel_operands) {
        if (!isValueDType(dtype)) throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 channel operands.");
    }
    if (spec.epilogue.value_operands.size() > kMaxValueOperands) throw std::invalid_argument("Direct conv1d: too many value operands.");
    for (DataType dtype : spec.epilogue.value_operands) {
        if (!isValueDType(dtype)) throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 value operands.");
    }
    if (spec.channels == 0 || spec.channels > (1ULL << 31)) throw std::invalid_argument("Direct conv1d channels must be 1 ... 2^31.");
    if (spec.input_width == 0 || spec.input_width > (1ULL << 31) || spec.output_width == 0 || spec.output_width > (1ULL << 31))
        throw std::invalid_argument("Direct conv1d widths must be 1 ... 2^31.");
    if (spec.kernel_width == 0 || spec.kernel_width > kMaxChannelsLastKernelWidth)
        throw std::invalid_argument("Direct conv1d kernel width must be 1 ... " + std::to_string(kMaxChannelsLastKernelWidth) + ".");
    if (spec.stride == 0 || spec.stride > (1U << 16)) throw std::invalid_argument("Direct conv1d stride must be 1 ... 2^16.");
    if (spec.dilation == 0 || spec.dilation > (1U << 20)) throw std::invalid_argument("Direct conv1d dilation must be 1 ... 2^20.");
    if (spec.pre_padding > static_cast<uint64_t>(spec.dilation) * (spec.kernel_width - 1))
        throw std::invalid_argument("Direct conv1d pre_padding must be at most dilation * (kernel_width - 1).");
    if (spec.epilogue.result.empty()) throw std::invalid_argument("Direct conv1d epilogue result must not be empty.");
    if (spec.max_packet_elements != 1 && spec.max_packet_elements != 2 && spec.max_packet_elements != 4 && spec.max_packet_elements != 8)
        throw std::invalid_argument("Direct conv1d max_packet_elements must be 1, 2, 4 or 8.");
    if (spec.values_per_step != 0 && spec.values_per_step != 1 && spec.values_per_step != 2 && spec.values_per_step != 4 &&
        spec.values_per_step != 8 && spec.values_per_step != 16)
        throw std::invalid_argument("Direct conv1d values_per_step must be 0 (the rule), 1, 2, 4, 8 or 16.");
    if (spec.sums_together != 0 && !isSumsTogether(spec.sums_together))
        throw std::invalid_argument("Direct conv1d sums_together must be 0 (the rule), 1, 2, 4, 8 or 16.");
}

ChannelsLastWalk channelsLastWalk(const ChannelsLastForwardSpec& spec) {
    validate(spec);
    const uint32_t g = std::gcd(spec.stride, spec.dilation);
    ChannelsLastWalk walk;
    walk.phase_step = spec.dilation / g;
    walk.slot_shift = spec.stride / g;
    walk.phases = std::min<uint64_t>(walk.phase_step, spec.output_width);
    walk.phase_steps = (spec.output_width + walk.phase_step - 1) / walk.phase_step;
    return walk;
}

uint32_t channelsLastBackwardBlocksPerSm(uint32_t input_packet_bytes) {
    if (input_packet_bytes == 0) throw std::invalid_argument("Direct conv1d: a packet has bytes.");
    return input_packet_bytes <= 2 ? 2 : 1;
}

uint64_t channelsLastPreferredLane(uint64_t run_steps, uint64_t runs, uint64_t meant_lanes) {
    if (run_steps == 0 || runs == 0 || meant_lanes == 0) throw std::invalid_argument("Direct conv1d: a launch has steps, runs and lanes.");
    // A run's whole lanes: down from the meant lanes' share, so no more blocks than meant; up where down fills under
    // three quarters of them. One lane a run where the runs alone are more than the meant lanes.
    uint64_t lanes = std::max<uint64_t>(1, meant_lanes / runs);
    if (lanes <= meant_lanes / runs && meant_lanes - lanes * runs > meant_lanes / 4) ++lanes;
    lanes = std::min(lanes, run_steps);
    return run_steps / lanes + (run_steps % lanes != 0);
}

uint64_t channelsLastLaneSteps(uint64_t run_steps, uint64_t shortest_lane, uint64_t preferred_lane, uint32_t pass_steps, uint32_t warm_up_steps) {
    if (run_steps == 0 || pass_steps == 0) throw std::invalid_argument("Direct conv1d: a run and a pass have steps.");
    const uint64_t shortest = std::max<uint64_t>(1, std::min(shortest_lane, run_steps));
    const uint64_t preferred = std::max(shortest, std::min(preferred_lane, run_steps));
    const uint64_t most = run_steps / shortest;  // at least 1: every lane at least the shortest
    const uint64_t wanted = run_steps / preferred + (run_steps % preferred != 0);  // no lane longer than the preferred
    const uint64_t lanes = std::min(most, wanted);
    const uint64_t even = run_steps / lanes + (run_steps % lanes != 0);
    // One pass where that takes the lane and its early steps; else whole passes, begun whole passes early.
    if (even + warm_up_steps <= pass_steps) return std::min<uint64_t>(run_steps, pass_steps - warm_up_steps);
    const uint64_t lead = (warm_up_steps + pass_steps - 1) / pass_steps * pass_steps;
    const uint64_t passes = (even + lead) / pass_steps + ((even + lead) % pass_steps != 0);
    return std::min(run_steps, passes * pass_steps - lead);
}

uint32_t packetElements(const ChannelsLastForwardSpec& spec) {
    validate(spec);
    uint32_t widest = std::max(elementBytes(spec.input_dtype), elementBytes(spec.output_dtype));
    for (DataType dtype : spec.epilogue.value_operands) widest = std::max(widest, elementBytes(dtype));
    uint32_t packet = 1;
    while (packet * 2 <= spec.max_packet_elements && spec.channels % (packet * 2) == 0 && packet * 2 * widest <= 16 &&
           packet * 2 * spec.kernel_width <= kPacketTapBudget) {
        packet *= 2;
    }
    return packet;
}

uint32_t preferredValuesPerStep(const ChannelsLastForwardSpec& spec) {
    const ChannelsLastWalk walk = channelsLastWalk(spec);
    const uint32_t R = spec.kernel_width;
    if (walk.slot_shift >= R) return 1;
    const uint64_t P = packetElements(spec);
    const bool wide = R > kMaxKernelWidth;
    uint32_t values = R <= 8 ? 4 : wide ? 16 : 8;
    const auto window = [&]() { return (static_cast<uint64_t>(values - 1) * walk.slot_shift + R) * P; };
    while (values > 1 && (wide ? window() + R * P > kChannelsLastWideHeldBudget : window() > kChannelsLastWindowBudget)) values /= 2;
    return values;
}

uint32_t preferredSumsTogether(const ChannelsLastForwardSpec& spec, uint32_t values_per_step) {
    return spec.kernel_width <= 8 ? 1 : std::min(4U, values_per_step);
}

namespace {

// The text a strand of the channels-last forward walks its row by: what it holds, the passes of a run of outputs, and what
// a pass does with each output. The kernel around it names the row and the run (emitPasses). The dense forward, and on
// ragged values the forward and the filter gradient (Taps::WALK).
class ChannelsLastPasses {
   public:
    ChannelsLastPasses(std::ostringstream& ss, const ChannelsLastForwardSpec& spec, uint32_t values_per_step)
        : ss_(ss), spec_(spec), P_(packetElements(spec)), R_(spec.kernel_width), V_(values_per_step), walk_(channelsLastWalk(spec)), shift_(walk_.slot_shift) {
        // Tap slot `slot` of a pass is `slot * dilation` positions after the pass's first tap; output v of the pass reads
        // slots v * shift ... v * shift + R - 1. The first `kept` slots are the pass before's last.
        kept_ = R_ > shift_ ? R_ - shift_ : 0;
        slots_ = (V_ - 1) * shift_ + R_;
        // The slots a pass reads, ascending.
        for (uint64_t v = 0; v < V_; ++v) {
            for (uint64_t k = 0; k < R_; ++k) {
                const uint64_t slot = v * shift_ + k;
                if (read_.empty() || read_.back() < slot) read_.push_back(slot);
            }
        }
    }

    [[nodiscard]] uint64_t slots() const { return slots_; }
    [[nodiscard]] uint64_t kept() const { return kept_; }
    [[nodiscard]] static std::string slotName(uint64_t slot, uint32_t j) { return "s" + std::to_string(slot) + "_" + std::to_string(j); }
    // Output v's tap k is in this slot.
    [[nodiscard]] uint64_t slotOf(uint64_t v, uint64_t k) const { return v * shift_ + k; }

    // The strand's P * R filter taps, read once (`filter`, tap k of channel c at c * TAPS + k).
    void emitFilter() const {
        for (uint32_t k = 0; k < R_; ++k) {
            for (uint32_t j = 0; j < P_; ++j) {
                ss_ << "  const float w" << k << "_" << j << " = "
                    << decode("filter[(c0 + " + std::to_string(j) + "LL) * TAPS + " + std::to_string(spec_.reversed_filter ? R_ - 1 - k : k) + "LL]",
                              spec_.filter_dtype)
                    << ";\n";
            }
        }
    }
    // Its channel operands.
    void emitOperands() const {
        for (size_t i = 0; i < spec_.epilogue.channel_operands.size(); ++i) {
            for (uint32_t j = 0; j < P_; ++j) {
                ss_ << "  const float e" << i << "_" << j << " = "
                    << decode("e" + std::to_string(i) + "[c0 + " + std::to_string(j) + "LL]", spec_.epilogue.channel_operands[i]) << ";\n";
            }
        }
    }
    // Its window.
    void emitSlots() const {
        for (uint64_t slot : read_) {
            for (uint32_t j = 0; j < P_; ++j) ss_ << "  float " << slotName(slot, j) << ";\n";
        }
    }

    // The passes over a run of outputs a walk step apart: steps `step` ... step_end - 1, the first of them output `output` of
    // the row, whose tap 0 is position `position` of it. x_row and v<i>_row are the strand's channels at the row's position
    // 0; W_IN is the row's length: a tap outside it reads zero. The run's first pass has no pass before it, so the slots it
    // would have kept are loaded. body is a pass's: what it does once its loads are made.
    void emitPasses(const std::string& in, const std::function<void(const std::string&)>& body) const {
        for (uint64_t slot = 0; slot < kept_; ++slot) emitLoad(in, slot);
        ss_ << in << "for (; step < step_end; step += VALUES, position += VALUES * SLOT_SHIFT * DILATION, output += VALUES * PHASE_STEP) {\n";
        for (uint64_t slot : read_) {
            if (slot >= kept_) emitLoad(in + "  ", slot);
        }
        emitValueLoads(in + "  ");
        body(in + "  ");
        // The next pass's first slots.
        for (uint64_t slot = 0; slot < kept_; ++slot) {
            for (uint32_t j = 0; j < P_; ++j) ss_ << in << "  " << slotName(slot, j) << " = " << slotName(slot + V_ * shift_, j) << ";\n";
        }
        ss_ << in << "}\n";
    }

    // Value operand i at output v of the pass, element j, in FP32: 0 where the output is past the run.
    [[nodiscard]] std::string valueAt(size_t i, uint64_t v, uint32_t j) const {
        const DataType dtype = spec_.epilogue.value_operands[i];
        return decode(packetLane(valueName(i, v), P_ * elementBytes(dtype), dtype, j, /*for_write=*/false), dtype);
    }

    // A pass of the forward: every output's sum, the epilogue, and the store at y_row where the output is the run's.
    void emitOutputs(const std::string& in) const {
        // The sums of `together` outputs side by side, a tap of each in turn, whether or not the outputs are the run's:
        // nothing is asked between them. One at a time, a sum is in its output's block below.
        const uint32_t together = std::min(V_, spec_.sums_together != 0 ? spec_.sums_together : preferredSumsTogether(spec_, V_));
        const auto sumName = [](uint64_t v, uint32_t j) { return "sum" + std::to_string(v) + "_" + std::to_string(j); };
        for (uint64_t v = 0; v < V_; ++v) {
            if (together > 1 && v % together == 0) {
                const uint64_t end = std::min<uint64_t>(v + together, V_);
                for (uint32_t k = 0; k < R_; ++k) {
                    for (uint64_t o = v; o < end; ++o) {
                        for (uint32_t j = 0; j < P_; ++j) {
                            const std::string name = sumName(o, j), weight = "w" + std::to_string(k) + "_" + std::to_string(j);
                            const std::string value = slotName(slotOf(o, k), j);
                            if (k == 0) ss_ << in << "float " << name << " = " << weight << " * " << value << ";\n";
                            else ss_ << in << name << " = fmaf(" << weight << ", " << value << ", " << name << ");\n";
                        }
                    }
                }
            }
            // The pass's outputs past the run's end are not stored.
            if (v == 0) {
                ss_ << in << "{\n";
            } else {
                ss_ << in << "if (step + " << v << "LL < step_end) {\n";
            }
            for (uint32_t j = 0; j < P_; ++j) {
                if (together > 1) {
                    ss_ << in << "  float acc_" << j << " = " << sumName(v, j) << ";\n";
                    continue;
                }
                ss_ << in << "  float acc_" << j << " = w0_" << j << " * " << slotName(slotOf(v, 0), j) << ";\n";
                for (uint32_t k = 1; k < R_; ++k) {
                    ss_ << in << "  acc_" << j << " = fmaf(w" << k << "_" << j << ", " << slotName(slotOf(v, k), j) << ", acc_" << j << ");\n";
                }
            }
            for (size_t i = 0; i < spec_.epilogue.value_operands.size(); ++i) {
                for (uint32_t j = 0; j < P_; ++j) ss_ << in << "  const float v" << i << "_" << j << " = " << valueAt(i, v, j) << ";\n";
            }
            epilogueAndStore(ss_, in + "  ", P_, spec_.epilogue, spec_.output_dtype,
                             "y_row + (output + " + std::to_string(v * walk_.phase_step) + "LL) * CHANNELS");
            ss_ << in << "}\n";
        }
    }

   private:
    [[nodiscard]] static std::string valueName(size_t i, uint64_t v) { return "v" + std::to_string(i) + "_at" + std::to_string(v); }

    // One tap slot: its packet if the position is in the row, else zeros, decoded.
    void emitLoad(const std::string& in, uint64_t slot) const {
        const uint32_t bytes = P_ * elementBytes(spec_.input_dtype);
        const std::string packet = packetType(bytes, spec_.input_dtype);
        ss_ << in << "{\n";
        ss_ << in << "  const long long at = position + " << slot << "LL * DILATION;\n";
        ss_ << in << "  " << packet << " packet{};\n";
        ss_ << in << "  if (at >= 0 && at < W_IN) packet = ";
        if (bytes == elementBytes(spec_.input_dtype)) {
            ss_ << "*(x_row + at * CHANNELS);\n";
        } else {
            ss_ << "*reinterpret_cast<const " << packet << "*>(x_row + at * CHANNELS);\n";
        }
        for (uint32_t j = 0; j < P_; ++j) {
            ss_ << in << "  " << slotName(slot, j) << " = " << decode(packetLane("packet", bytes, spec_.input_dtype, j, /*for_write=*/false), spec_.input_dtype)
                << ";\n";
        }
        ss_ << in << "}\n";
    }

    // The value operands at each output of the pass that is the run's, before any sum.
    void emitValueLoads(const std::string& in) const {
        for (uint64_t v = 0; v < V_; ++v) {
            for (size_t i = 0; i < spec_.epilogue.value_operands.size(); ++i) {
                const DataType dtype = spec_.epilogue.value_operands[i];
                const std::string type = packetType(P_ * elementBytes(dtype), dtype);
                const std::string address = "v" + std::to_string(i) + "_row + (output + " + std::to_string(v * walk_.phase_step) + "LL) * CHANNELS";
                ss_ << in << type << " " << valueName(i, v) << "{};\n";
                ss_ << in << "if (step + " << v << "LL < step_end) " << valueName(i, v) << " = "
                    << (P_ == 1 ? "*(" + address + ")" : "*reinterpret_cast<const " + type + "*>(" + address + ")") << ";\n";
            }
        }
    }

    std::ostringstream& ss_;
    const ChannelsLastForwardSpec& spec_;
    uint32_t P_, R_, V_;
    ChannelsLastWalk walk_;
    uint64_t shift_, kept_ = 0, slots_ = 0;
    std::vector<uint64_t> read_;
};

// The dtypes a channels-last kernel's text names.
std::vector<DataType> dtypesOf(const ChannelsLastForwardSpec& spec) {
    std::vector<DataType> dtypes = {spec.input_dtype, spec.filter_dtype, spec.output_dtype};
    dtypes.insert(dtypes.end(), spec.epilogue.channel_operands.begin(), spec.epilogue.channel_operands.end());
    dtypes.insert(dtypes.end(), spec.epilogue.value_operands.begin(), spec.epilogue.value_operands.end());
    return dtypes;
}

}  // namespace

ChannelsLastForwardSource emitChannelsLastForward(const ChannelsLastForwardSpec& spec) {
    validate(spec);
    const uint32_t P = packetElements(spec);
    const uint32_t V = spec.values_per_step != 0 ? spec.values_per_step : preferredValuesPerStep(spec);
    const ChannelsLastWalk walk = channelsLastWalk(spec);
    const size_t operands = spec.epilogue.channel_operands.size();
    const size_t value_operands = spec.epilogue.value_operands.size();
    const std::string in_type = storageType(spec.input_dtype);
    const std::string out_type = storageType(spec.output_dtype);
    std::ostringstream ss;
    const ChannelsLastPasses passes(ss, spec, V);

    ChannelsLastForwardSource out;
    out.kernel_name = "thor_direct_conv1d_channels_last_forward";
    out.packet_elements = P;
    out.lane_slots = spec.channels / P;
    out.walk = walk;
    out.values_per_step = V;
    out.window_slots = static_cast<uint32_t>(passes.slots());
    out.kept_slots = static_cast<uint32_t>(passes.kept());
    out.input_packet_bytes = P * elementBytes(spec.input_dtype);
    out.output_packet_bytes = P * elementBytes(spec.output_dtype);

    ss << formatIncludes(dtypesOf(spec)) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << in_type << "* x, const " << storageType(spec.filter_dtype) << "* filter";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(spec.epilogue.channel_operands[i]) << "* e" << i;
    for (size_t i = 0; i < value_operands; ++i) ss << ", const " << storageType(spec.epilogue.value_operands[i]) << "* v" << i;
    ss << ", " << out_type << "* y, unsigned int active_rows, unsigned int steps_per_lane) {\n";
    ss << "  constexpr long long CHANNELS = " << spec.channels << "LL;\n";
    ss << "  constexpr long long W_IN = " << spec.input_width << "LL;\n";
    ss << "  constexpr long long W_OUT = " << spec.output_width << "LL;\n";
    ss << "  constexpr long long PACKET = " << P << "LL;\n";
    ss << "  constexpr long long TAPS = " << spec.kernel_width << "LL;\n";
    ss << "  constexpr long long STRIDE = " << spec.stride << "LL;\n";
    ss << "  constexpr long long DILATION = " << spec.dilation << "LL;\n";
    ss << "  constexpr long long PRE_PADDING = " << spec.pre_padding << "LL;\n";
    ss << "  constexpr long long PHASE_STEP = " << walk.phase_step << "LL;\n";
    ss << "  constexpr long long SLOT_SHIFT = " << walk.slot_shift << "LL;\n";
    ss << "  constexpr long long PHASES = " << walk.phases << "LL;\n";
    ss << "  constexpr long long PHASE_STEPS = " << walk.phase_steps << "LL;\n";
    ss << "  constexpr long long VALUES = " << V << "LL;\n";
    ss << "  constexpr unsigned long long LANE_SLOTS = " << out.lane_slots << "ULL;\n\n";

    // The strand's channels, and its lane: a row, a phase of it, and a run of that phase's steps.
    ss << "  const unsigned long long strand = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    ss << "  const long long lane = static_cast<long long>(strand / LANE_SLOTS);\n";
    ss << "  const long long c0 = static_cast<long long>(strand % LANE_SLOTS) * PACKET;\n";
    ss << "  const long long lane_steps = static_cast<long long>(steps_per_lane);\n";
    ss << "  const long long segments = (PHASE_STEPS + lane_steps - 1) / lane_steps;\n";
    ss << "  const long long lanes_per_row = PHASES * segments;\n";
    ss << "  const long long row = lane / lanes_per_row;\n";
    ss << "  if (row >= static_cast<long long>(active_rows)) return;\n";
    ss << "  const long long lane_in_row = lane % lanes_per_row;\n";
    ss << "  const long long phase = lane_in_row / segments;\n";
    ss << "  const long long phase_steps = (W_OUT - phase + PHASE_STEP - 1) / PHASE_STEP;\n";
    ss << "  long long step = (lane_in_row % segments) * lane_steps;\n";
    ss << "  if (step >= phase_steps) return;\n";
    ss << "  const long long step_end = (step + lane_steps < phase_steps) ? (step + lane_steps) : phase_steps;\n\n";

    passes.emitFilter();
    passes.emitOperands();
    ss << "\n";

    // The strand's channels at position 0 of its row, in and out; position p is p * CHANNELS elements on.
    ss << "  const " << in_type << "* const x_row = x + (row * W_IN * CHANNELS + c0);\n";
    ss << "  " << out_type << "* const y_row = y + (row * W_OUT * CHANNELS + c0);\n";
    for (size_t i = 0; i < value_operands; ++i) {
        ss << "  const " << storageType(spec.epilogue.value_operands[i]) << "* const v" << i << "_row = v" << i << " + (row * W_OUT * CHANNELS + c0);\n";
    }
    // The position of the pass's tap slot 0, and its first output.
    ss << "  long long position = phase * STRIDE - PRE_PADDING + step * (SLOT_SHIFT * DILATION);\n";
    ss << "  long long output = phase + step * PHASE_STEP;\n";
    passes.emitSlots();
    passes.emitPasses("  ", [&](const std::string& in) { passes.emitOutputs(in); });
    ss << "}\n";

    out.source = ss.str();
    return out;
}

namespace {

// A kernel that walks packed ragged values by ChannelsLastPasses, from its name on: `arguments` is its argument list up to
// the active values'. A strand takes a packet of one lane, a run of values_per_lane consecutive values, and walks the part of
// each row that the lane holds, in `dilation` runs. before is written once the strand's channels are known, body is a
// pass's, and after follows the last row's part.
void emitRaggedWalkKernel(std::ostringstream& ss,
                          const std::string& name,
                          const std::string& arguments,
                          const ChannelsLastForwardSpec& shape,
                          const ChannelsLastPasses& passes,
                          uint32_t values_per_step,
                          uint64_t lane_slots,
                          const std::vector<std::string>& rows,
                          const std::function<void()>& before,
                          const std::function<void(const std::string&)>& body,
                          const std::function<void()>& after) {
    const uint32_t P = packetElements(shape);
    ss << "extern \"C\" __global__\n";
    ss << "void " << name << "(" << arguments << ", unsigned long long active_values, unsigned int num_rows, unsigned int values_per_lane) {\n";
    ss << "  constexpr long long CHANNELS = " << shape.channels << "LL;\n";
    ss << "  constexpr long long PACKET = " << P << "LL;\n";
    ss << "  constexpr long long TAPS = " << shape.kernel_width << "LL;\n";
    ss << "  constexpr long long DILATION = " << shape.dilation << "LL;\n";
    ss << "  constexpr long long PRE_PADDING = " << shape.pre_padding << "LL;\n";
    ss << "  constexpr long long PHASE_STEP = DILATION;  // outputs a walk step apart, and the runs of a row's part\n";
    ss << "  constexpr long long SLOT_SHIFT = 1LL;\n";
    ss << "  constexpr long long VALUES = " << values_per_step << "LL;\n";
    ss << "  constexpr unsigned long long STRANDS = " << shape.channels / P << "ULL;    // of a lane's slots, those with channels\n";
    ss << "  constexpr unsigned long long LANE_SLOTS = " << lane_slots << "ULL;  // whole warps\n\n";
    ss << "  const unsigned long long strand = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    ss << "  const unsigned long long lane = strand / LANE_SLOTS;\n";
    ss << "  const unsigned long long slot = strand % LANE_SLOTS;\n";
    ss << "  if (slot >= STRANDS) return;\n";
    ss << "  const long long c0 = static_cast<long long>(slot) * PACKET;\n";
    ss << "  const long long active = static_cast<long long>(active_values);\n";
    ss << "  const long long t_begin = static_cast<long long>(lane * values_per_lane);\n";
    ss << "  if (t_begin >= active) return;\n";
    ss << "  const long long t_end = (t_begin + values_per_lane < active) ? (t_begin + values_per_lane) : active;\n\n";
    before();
    // The row holding t_begin: offsets[row] <= t_begin < offsets[row + 1]; empty rows are never selected.
    ss << "  unsigned int row = 0U;\n";
    ss << "  unsigned int row_above = num_rows;\n";
    ss << "  while (row_above - row > 1U) {\n";
    ss << "    const unsigned int middle = row + ((row_above - row) >> 1);\n";
    ss << "    if (static_cast<long long>(offsets[middle]) <= t_begin) row = middle; else row_above = middle;\n";
    ss << "  }\n";
    ss << "  long long row_begin = static_cast<long long>(offsets[row]);\n";
    ss << "  long long row_end = static_cast<long long>(offsets[row + 1U]);\n";
    passes.emitSlots();
    ss << "  for (long long t = t_begin; t < t_end;) {\n";
    ss << "    while (t >= row_end && row + 1U < num_rows) {\n";
    ss << "      ++row;\n";
    ss << "      row_begin = row_end;\n";
    ss << "      row_end = static_cast<long long>(offsets[row + 1U]);\n";
    ss << "    }\n";
    ss << "    if (t >= row_end) break;\n";
    // The row's part in the lane: outputs first ... last - 1 of the row. The row's own names are the dense kernel's.
    ss << "    const long long part_end = t_end < row_end ? t_end : row_end;\n";
    ss << "    const long long first = t - row_begin;\n";
    ss << "    const long long last = part_end - row_begin;\n";
    ss << "    const long long W_IN = row_end - row_begin;\n";
    for (const std::string& row_pointer : rows) ss << "    " << row_pointer << ";\n";
    ss << "    for (long long phase = 0; phase < PHASE_STEP && first + phase < last; ++phase) {\n";
    ss << "      long long step = 0;\n";
    ss << "      const long long step_end = (last - first - phase + PHASE_STEP - 1) / PHASE_STEP;\n";
    ss << "      long long output = first + phase;\n";
    ss << "      long long position = output - PRE_PADDING;\n";
    passes.emitPasses("      ", body);
    ss << "    }\n";
    ss << "    t = part_end;\n";
    ss << "  }\n";
    after();
    ss << "}\n";
}

// A strand's channels at a ragged row's position 0, of a tensor of packed values.
std::string raggedRowPointer(const std::string& type, const std::string& tensor, bool constant) {
    return std::string(constant ? "const " : "") + type + "* const " + tensor + "_row = " + tensor + " + (row_begin * CHANNELS + c0)";
}

RaggedForwardSource emitRaggedWalk(const RaggedForwardSpec& spec) {
    const ChannelsLastForwardSpec shape = walkShape(spec);
    const uint32_t P = packetElements(shape), V = spec.values_per_step;
    RaggedForwardSource out;
    out.kernel_name = "thor_direct_conv1d_ragged_walk_forward";
    out.packet_elements = P;
    out.packets_per_row = spec.channels / P;
    out.lane_slots = laneSlots(spec);
    out.input_packet_bytes = P * elementBytes(spec.input_dtype);
    out.output_packet_bytes = P * elementBytes(spec.output_dtype);
    out.values_per_step = V;

    std::ostringstream ss;
    const ChannelsLastPasses passes(ss, shape, V);
    out.window_slots = static_cast<uint32_t>(passes.slots());
    const std::string in_type = storageType(spec.input_dtype), out_type = storageType(spec.output_dtype);
    std::string arguments =
        "const " + in_type + "* x, const " + storageType(spec.offsets_dtype) + "* offsets, const " + storageType(spec.filter_dtype) + "* filter";
    std::vector<std::string> rows = {raggedRowPointer(in_type, "x", true), raggedRowPointer(out_type, "y", false)};
    for (size_t i = 0; i < spec.epilogue.channel_operands.size(); ++i)
        arguments += ", const " + storageType(spec.epilogue.channel_operands[i]) + "* e" + std::to_string(i);
    for (size_t i = 0; i < spec.epilogue.value_operands.size(); ++i) {
        const std::string type = storageType(spec.epilogue.value_operands[i]), name = "v" + std::to_string(i);
        arguments += ", const " + type + "* " + name;
        rows.push_back(raggedRowPointer(type, name, true));
    }
    arguments += ", " + out_type + "* y";
    ss << formatIncludes(dtypesOf(shape)) << "\n";
    emitRaggedWalkKernel(
        ss, out.kernel_name, arguments, shape, passes, V, out.lane_slots, rows,
        [&]() {
            passes.emitFilter();
            passes.emitOperands();
        },
        [&](const std::string& in) { passes.emitOutputs(in); }, []() {});
    out.source = ss.str();
    return out;
}

bool isGrouped(const DenseForwardSpec& f) { return f.channels_per_group != 1 || f.outputs_per_group != 1; }

// Everything of validate(DenseBackwardSpec) but the form of the neighbours.
void validateBackwardBase(const DenseBackwardSpec& spec) {
    validate(spec.forward);
    if (spec.max_block_threads < 256) throw std::invalid_argument("Direct conv1d backward: max_block_threads must be at least 256.");
    if (!spec.input_gradient && !spec.filter_gradient)
        throw std::invalid_argument("Direct conv1d backward needs the input gradient or the filter gradient.");
    if (!isValueDType(spec.filter_gradient_dtype) || !isValueDType(spec.bias_gradient_dtype))
        throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 gradients.");
    const int bias = spec.forward.epilogue.bias_operand;
    if (bias < -1 || bias >= static_cast<int>(spec.forward.epilogue.channel_operands.size()))
        throw std::invalid_argument("Direct conv1d epilogue bias_operand must name a channel operand or be -1.");
}

}  // namespace

void validate(const DenseBackwardSpec& spec) {
    validateBackwardBase(spec);
    if (spec.neighbors == Neighbors::SHARED && !sharedNeighborsApply(spec))
        throw std::invalid_argument("Direct conv1d backward: shared neighbours need the input gradient, rows short enough or a halo "
                                    "that fits a block, and, for a depthwise convolution, an output outside the strand's own.");
    if (spec.neighbors != Neighbors::SHARED && spec.input_gradient && isGrouped(spec.forward))
        throw std::invalid_argument("Direct conv1d backward: the input gradient of a grouped convolution takes dZ of the group's "
                                    "output channels from shared memory (Neighbors::SHARED).");
}

namespace {

long long floorDivide(long long a, long long b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

// dX of a strand's inputs b = 0 ... P * stride - 1 (input position q * P * stride + b): each one's terms as
// (tap, output), taps ascending, the outputs relative to output position q * P.
std::vector<std::vector<std::pair<long long, long long>>> inputGradientTerms(const DenseForwardSpec& f, long long P) {
    std::vector<std::vector<std::pair<long long, long long>>> terms(static_cast<size_t>(P * f.stride));
    for (long long b = 0; b < static_cast<long long>(terms.size()); ++b) {
        for (long long k = 0; k < static_cast<long long>(f.kernel_width); ++k) {
            const long long numerator = b + static_cast<long long>(f.pre_padding) - k * static_cast<long long>(f.dilation);
            const long long a = floorDivide(numerator, f.stride);
            if (a * static_cast<long long>(f.stride) == numerator) terms[b].emplace_back(k, a);
        }
    }
    return terms;
}

uint64_t backwardPacketsPerRow(const DenseBackwardSpec& spec, long long P) {
    const uint64_t packets_out = spec.forward.output_width / P;
    const uint64_t packets_in = spec.forward.input_width / P;
    // One strand per output packet, and enough strands to own every input packet (stride of them each).
    return spec.input_gradient ? std::max<uint64_t>(packets_out, (packets_in + spec.forward.stride - 1) / spec.forward.stride) : packets_out;
}

// The finish kernel of a backward: adds, per channel and tap (the bias last), the sums the main kernel's launch left in
// scratch, `segments` values a lane, and stores dW and dBias. Arguments: const float* scratch, dw, dbias (null without a
// bias gradient), unsigned int lanes. Blocks of 256 threads, one warp per channel tap.
// The largest packet limit (a power of two, at most `most`) for a backward that sums dW: one whose kernel hands over at
// most 12 floats of sums per thread of a set's lanes where it also writes dX, and 6 where it does not (see
// preferredMaxPacketElements(const RaggedBackwardSpec&)); `most` for a kernel without sums. layout(limit) gives the
// packet that limit makes and the lanes a set of sums holds.
template <typename Layout>
uint32_t largestPacketForSums(uint32_t most, uint32_t kernel_width, bool input_gradient, bool sums, Layout layout) {
    if (!sums) return most;
    const uint32_t floats_per_thread = input_gradient ? 12U : 6U;
    for (uint32_t limit = most; limit > 1; limit /= 2) {
        const std::pair<uint32_t, uint32_t> made = layout(limit);
        if (made.first < limit) continue;  // the same kernel as a smaller limit gives
        if (made.first * (kernel_width + 1) <= floats_per_thread * made.second) return limit;
    }
    return 1;
}

std::string gradientFinishSource(const std::string& kernel_name,
                                 uint64_t channels,
                                 long long R,
                                 long long segments,
                                 bool bias_gradient,
                                 DataType filter_gradient_dtype,
                                 DataType bias_gradient_dtype) {
    // Rows of whole 16-byte groups are read four values a load.
    const bool groups = segments % 4 == 0;
    std::ostringstream fs;
    // dbias is in the signature whether or not it is written.
    fs << formatIncludes({filter_gradient_dtype, bias_gradient_dtype}) << "\n";
    fs << "extern \"C\" __global__\n";
    fs << "void " << kernel_name << "(const float* scratch, " << storageType(filter_gradient_dtype) << "* dw, "
       << storageType(bias_gradient_dtype) << "* dbias, unsigned int lanes) {\n";
    fs << "  constexpr unsigned long long CHANNELS = " << channels << "ULL;\n";
    fs << "  constexpr unsigned long long SEGMENTS = " << segments << "ULL;  // sums a lane has of a channel's tap\n";
    fs << "  constexpr unsigned long long TAPS = " << R << "ULL;\n";
    fs << "  constexpr unsigned long long UNIT = " << (groups ? 4 : 1) << "ULL;  // values a load\n";
    fs << "  constexpr unsigned long long ROW_UNITS = SEGMENTS / UNIT;\n";
    fs << "  constexpr unsigned int RUNS = 32;  // one warp per channel tap\n";
    fs << "  __shared__ float run_sums[256];\n";
    fs << "  const unsigned long long row = static_cast<unsigned long long>(blockIdx.x) * (blockDim.x / RUNS) + threadIdx.x / RUNS;\n";
    fs << "  if (row >= CHANNELS * (TAPS + 1)) return;\n";
    fs << "  const unsigned long long c = row / (TAPS + 1);\n";
    fs << "  const unsigned long long k = row % (TAPS + 1);\n";
    if (!bias_gradient) fs << "  if (k == TAPS) return;\n";
    // One channel's sums of one tap (or of the bias), lanes then segments ascending, cut into 32 runs: a thread
    // adds its run, then the warp's first thread adds the 32 run sums in order.
    fs << "  const unsigned long long units = lanes * ROW_UNITS;\n";
    fs << "  const unsigned long long run = (units + RUNS - 1) / RUNS;\n";
    fs << "  unsigned long long at = (threadIdx.x % RUNS) * run;\n";
    fs << "  const unsigned long long end = at + run < units ? at + run : units;\n";
    fs << "  float sum = 0.0f;\n";
    if (segments == 1) {
        // One sum a lane, a lane's sums apart: eight lanes a pass, every load before the adds, which keep lane order
        // (a load at a time left a warp waiting on each: the time of a launch of many lanes).
        fs << "  constexpr unsigned long long STRIDE = CHANNELS * (TAPS + 1);  // from a lane's sum to the next lane's\n";
        fs << "  const float* partial = scratch + (at * CHANNELS + c) * (TAPS + 1) + k;\n";
        fs << "  for (; at + 8 <= end; at += 8, partial += 8 * STRIDE) {\n";
        for (int i = 0; i < 8; ++i) fs << "    const float v" << i << " = partial[" << i << "ULL * STRIDE];\n";
        for (int i = 0; i < 8; ++i) fs << "    sum += v" << i << ";\n";
        fs << "  }\n";
        fs << "  for (; at < end; ++at, partial += STRIDE) sum += *partial;\n";
    } else {
        fs << "  while (at < end) {\n";
        fs << "    const unsigned long long lane = at / ROW_UNITS;\n";
        fs << "    const unsigned long long stop = (lane + 1) * ROW_UNITS < end ? (lane + 1) * ROW_UNITS : end;\n";
        fs << "    const float* partial = scratch + ((lane * CHANNELS + c) * (TAPS + 1) + k) * SEGMENTS + (at - lane * ROW_UNITS) * UNIT;\n";
        if (groups) {
            fs << "    for (; at < stop; ++at, partial += 4) {\n";
            fs << "      const float4 v = *reinterpret_cast<const float4*>(partial);\n";
            fs << "      sum += v.x;\n      sum += v.y;\n      sum += v.z;\n      sum += v.w;\n";
            fs << "    }\n";
        } else {
            fs << "    for (; at < stop; ++at, ++partial) sum += *partial;\n";
        }
        fs << "  }\n";
    }
    fs << "  run_sums[threadIdx.x] = sum;\n";
    fs << "  __syncthreads();\n";
    fs << "  if (threadIdx.x % RUNS != 0) return;\n";
    fs << "  float total = 0.0f;\n";
    fs << "  for (unsigned int i = 0; i < RUNS; ++i) total += run_sums[threadIdx.x + i];\n";
    fs << "  if (k < TAPS) {\n";
    fs << "    dw[c * TAPS + k] = " << encode("total", filter_gradient_dtype) << ";\n";
    fs << "  }";
    if (bias_gradient) fs << " else {\n    dbias[c] = " << encode("total", bias_gradient_dtype) << ";\n  }";
    fs << "\n}\n";
    return fs.str();
}

// The channels-last backward's finish: its sets of sums in scratch are by sum then channel (see
// ChannelsLastBackwardSpec). A block of 256 threads is 32 neighbouring channels of one sum, each channel's sets cut
// into 8 runs, a warp a run: a warp's load of a set is 32 neighbouring floats, and a thread loads its run's sets (up
// to 64 a pass) before it adds any, in order (a load at a time leaves a warp waiting on each). Then the first warp
// adds each channel's 8 run sums in order through shared memory. Without a bias gradient the bias sums have no blocks.
// Measured on an RTX 5090 (zip 2079): with a thread a channel sum adding all its sets, a finish was a block for every
// 256 channel sums and took 2.5 to 3.4 us from 1 to 63 taps at C 512, more than the 1.6 to 2.4 us of the warp per
// channel sum it replaced at 1 and 3 taps, and all of a C 64 or C 3 launch's sets fell to one block; a second launch
// that does nearly nothing takes 1.3 us.
constexpr uint64_t kChannelsLastFinishRuns = 8;

uint64_t channelsLastFinishThreads(uint64_t channels, uint32_t R, bool bias_gradient) {
    return (R + (bias_gradient ? 1ULL : 0ULL)) * ((channels + 31ULL) / 32ULL) * 32ULL * kChannelsLastFinishRuns;
}

// With `of` (its filter_taps not 0), the sums are of R of a filter's taps: dw is the whole filter's gradient, and this
// finish writes those taps of it (the N-d gradient's parts, DirectConvNd::gradientParts; DirectConvText::TapsOfFilter
// has which taps, and the first of them at the launch).
std::string channelsLastFinishSource(const std::string& kernel_name,
                                     uint64_t channels,
                                     uint32_t R,
                                     bool bias_gradient,
                                     DataType filter_gradient_dtype,
                                     DataType bias_gradient_dtype,
                                     const DirectConvText::TapsOfFilter& of = {}) {
    constexpr int kSetsPerPass = 64;
    const uint32_t filter_taps = of.filter_taps;
    const uint32_t first_tap = of.first_tap;
    const bool first_tap_at_launch = of.first_tap_at_launch;
    const bool some_taps = filter_taps != 0;
    const bool in_runs = of.run != 0;
    // The last of its taps' places is within the filter.
    const uint64_t last_place = R == 0 ? 0 : in_runs ? static_cast<uint64_t>((R - 1) / of.run) * of.period + (R - 1) % of.run : R - 1;
    if (some_taps && static_cast<uint64_t>(first_tap) + last_place >= filter_taps)
        throw std::invalid_argument("Direct conv: a finish's taps are within its filter's.");
    if ((first_tap_at_launch || in_runs) && !some_taps)
        throw std::invalid_argument("Direct conv: a finish's first tap is a launch's, and its taps in runs, for some of a filter's taps.");
    if (in_runs && of.period < of.run) throw std::invalid_argument("Direct conv: a finish's runs of taps do not overlap.");
    // A filter laid by input channel: its taps a channel are whole taps of group_inputs elements.
    const bool by_input = of.group_inputs != 0;
    if (by_input && (of.group_outputs == 0 || channels % of.group_outputs != 0 || (some_taps ? filter_taps : R) % of.group_inputs != 0))
        throw std::invalid_argument("Direct conv: a finish of a filter laid by input channel has whole groups and whole taps.");
    std::ostringstream fs;
    // dbias is in the signature whether or not it is written.
    fs << formatIncludes({filter_gradient_dtype, bias_gradient_dtype}) << "\n";
    fs << "extern \"C\" __global__\n";
    fs << "void " << kernel_name << "(const float* scratch, " << storageType(filter_gradient_dtype) << "* dw, "
       << storageType(bias_gradient_dtype) << "* dbias, unsigned int sets" << (first_tap_at_launch ? ", unsigned int first_tap" : "") << ") {\n";
    fs << "  constexpr unsigned long long CHANNELS = " << channels << "ULL;\n";
    fs << "  constexpr unsigned long long TAPS = " << R << "ULL;\n";
    if (first_tap_at_launch) {
        fs << "  constexpr unsigned long long FILTER_TAPS = " << filter_taps << "ULL;  // the filter's taps: TAPS of them from first_tap are this launch's\n";
    } else if (some_taps) {
        fs << "  constexpr unsigned long long FILTER_TAPS = " << filter_taps << "ULL, FIRST_TAP = " << first_tap
           << "ULL;  // the filter's taps, and the first of this kernel's\n";
    }
    if (in_runs) {
        fs << "  constexpr unsigned long long RUN = " << of.run << "ULL, PERIOD = " << of.period
           << "ULL;  // its taps: runs of RUN, PERIOD of the filter's from one's first to the next's\n";
    }
    if (by_input) {
        fs << "  constexpr unsigned long long GROUP_INPUTS = " << of.group_inputs << "ULL, GROUP_OUTPUTS = " << of.group_outputs
           << "ULL;  // dw is laid by input channel: [C_in, the filter's taps * GROUP_OUTPUTS]\n";
    }
    fs << "  constexpr unsigned long long SUMS = " << (R + (bias_gradient ? 1U : 0U)) << "ULL;  // of a set, those with blocks\n";
    fs << "  constexpr unsigned long long GROUPS = " << ((channels + 31ULL) / 32ULL) << "ULL;  // blocks a sum: 32 channels each\n";
    fs << "  constexpr unsigned int RUNS = " << kChannelsLastFinishRuns << "U;  // a block's warps: a channel's sets in as many runs\n";
    fs << "  constexpr unsigned long long STRIDE = CHANNELS * (TAPS + 1);  // from a set's sum to the next set's\n";
    fs << "  __shared__ float run_sums[32U * RUNS];\n";
    fs << "  const unsigned long long k = static_cast<unsigned long long>(blockIdx.x) / GROUPS;\n";
    fs << "  const unsigned long long c = (static_cast<unsigned long long>(blockIdx.x) % GROUPS) * 32ULL + threadIdx.x % 32U;\n";
    fs << "  const bool live = k < SUMS && c < CHANNELS;\n";
    fs << "  const unsigned long long per = (static_cast<unsigned long long>(sets) + RUNS - 1) / RUNS;  // sets a run\n";
    fs << "  unsigned long long at = (threadIdx.x / 32U) * per;\n";
    fs << "  const unsigned long long end = at + per < sets ? at + per : sets;\n";
    fs << "  float sum = 0.0f;\n";
    fs << "  if (live && at < end) {\n";
    fs << "    const float* partial = scratch + at * STRIDE + k * CHANNELS + c;\n";
    fs << "    for (; at < end; at += " << kSetsPerPass << ", partial += " << kSetsPerPass << " * STRIDE) {\n";
    fs << "      const unsigned long long left = end - at;\n";
    for (int i = 0; i < kSetsPerPass; ++i) fs << "      float v" << i << " = 0.0f;\n";
    for (int i = 0; i < kSetsPerPass; ++i) fs << "      if (" << i << "ULL < left) v" << i << " = partial[" << i << "ULL * STRIDE];\n";
    for (int i = 0; i < kSetsPerPass; ++i) fs << "      if (" << i << "ULL < left) sum += v" << i << ";\n";
    fs << "    }\n";
    fs << "  }\n";
    fs << "  run_sums[threadIdx.x] = sum;\n";
    fs << "  __syncthreads();\n";
    fs << "  if (!live || threadIdx.x >= 32U) return;\n";
    fs << "  float total = run_sums[threadIdx.x];\n";
    fs << "  for (unsigned int run = 1; run < RUNS; ++run) total += run_sums[threadIdx.x + 32U * run];\n";
    fs << "  if (k < TAPS) {\n";
    const char* const place = in_runs ? "(k / RUN) * PERIOD + k % RUN" : "k";
    const std::string dw_index = first_tap_at_launch ? std::string("c * FILTER_TAPS + first_tap + ") + place
                                 : some_taps         ? std::string("c * FILTER_TAPS + FIRST_TAP + ") + place
                                                     : std::string("c * TAPS + k");
    if (by_input) {
        // The tap's place among the channel's of the whole filter, then the element of the filter that is.
        fs << "    const unsigned long long place = "
           << (first_tap_at_launch ? std::string("first_tap + ") + place : some_taps ? std::string("FIRST_TAP + ") + place : std::string("k")) << ";\n";
        fs << "    dw[((c / GROUP_OUTPUTS) * GROUP_INPUTS + place % GROUP_INPUTS) * (" << (some_taps ? "FILTER_TAPS" : "TAPS")
           << " / GROUP_INPUTS * GROUP_OUTPUTS) + (place / GROUP_INPUTS) * GROUP_OUTPUTS + c % GROUP_OUTPUTS] = " << encode("total", filter_gradient_dtype)
           << ";\n";
    } else {
        fs << "    dw[" << dw_index << "] = " << encode("total", filter_gradient_dtype) << ";\n";
    }
    fs << "  }";
    if (bias_gradient) fs << " else {\n    dbias[c] = " << encode("total", bias_gradient_dtype) << ";\n  }";
    fs << "\n}\n";
    return fs.str();
}

// The blocks of the backward's main kernel. A block holds rows_per_block spans of `span` threads. A span is a whole
// row (segments == 1) or one of a row's segments; where neighbours are exchanged through shared memory a segment has
// halo threads at its ends: halo_left, then `own` owners, then the right halo.
struct BackwardBlocks {
    bool shared_exists = false;  // the SHARED form exists for the spec
    long long threads = 0;
    long long span = 0;
    long long own = 0;
    long long halo_left = 0;
    long long segments = 1;
    long long rows_per_block = 1;
    // Spans a unit has side by side in its block. 1: a unit is a channel's row or segment. More, for a grouped
    // convolution whose dZ is exchanged: a unit is a group's row or segment, and part p of it computes dZ of the group's
    // output channel p and writes dX of its input channel p.
    long long parts = 1;
    uint64_t lane_blocks = 0;
};

BackwardBlocks backwardBlocks(const DenseBackwardSpec& spec, bool exchange) {
    constexpr long long kBlockThreads = 256;
    constexpr long long kWholeRowThreads = 512;
    constexpr long long kMaxHalo = 128;
    BackwardBlocks blocks;
    const DenseForwardSpec& f = spec.forward;
    const long long P = packetElements(f);
    const long long packets = static_cast<long long>(backwardPacketsPerRow(spec, P));
    const long long whole_row_threads = std::min<long long>(kWholeRowThreads, spec.max_block_threads);
    // The packets around a strand's own that its dX reads dZ from.
    long long left = 0, right = 0;
    bool outside = false;
    if (spec.input_gradient) {
        for (const auto& terms : inputGradientTerms(f, P)) {
            for (const auto& [k, a] : terms) {
                if (a >= 0 && a < P) continue;
                outside = true;
                const long long packet = floorDivide(a, P);
                left = std::max(left, -packet);
                right = std::max(right, packet);
            }
        }
    }
    if (isGrouped(f)) {
        // A grouped block is at most 256 threads (its threads hold more in registers than a depthwise one's). With dZ
        // exchanged, a group's parts sit side by side, so a span is at most 256 / parts strands, and a halo at most half
        // of that.
        const long long parts = static_cast<long long>(std::max(f.channels_per_group, f.outputs_per_group));
        const long long max_span = kBlockThreads / parts;
        blocks.shared_exists = spec.input_gradient && max_span >= 1 && (packets <= max_span || 2 * (left + right) <= max_span);
        if (exchange && !blocks.shared_exists) throw std::invalid_argument("Direct conv1d backward: no shared form for this spec.");
        const long long units = static_cast<long long>(exchange ? f.channels / f.outputs_per_group : f.channels);  // groups, or rows
        const long long limit = exchange ? max_span : kBlockThreads;
        if (exchange) blocks.parts = parts;
        if (packets <= limit) {
            blocks.span = blocks.own = packets;
            blocks.rows_per_block = std::min<long long>(std::max(1LL, limit / packets), units);
            blocks.lane_blocks = static_cast<uint64_t>((units + blocks.rows_per_block - 1) / blocks.rows_per_block);
        } else {
            const long long halo = exchange ? left + right : 0;
            blocks.segments = (packets + (limit - halo) - 1) / (limit - halo);
            blocks.own = (packets + blocks.segments - 1) / blocks.segments;
            blocks.halo_left = exchange ? left : 0;
            blocks.span = blocks.own + halo;
            blocks.lane_blocks = static_cast<uint64_t>(units * blocks.segments);
        }
        blocks.threads = blocks.rows_per_block * blocks.parts * blocks.span;
        return blocks;
    }
    blocks.shared_exists = outside && (packets <= whole_row_threads || left + right <= kMaxHalo);
    if (exchange && !blocks.shared_exists) throw std::invalid_argument("Direct conv1d backward: no shared form for this spec.");
    if (packets <= whole_row_threads) {
        // Whole rows: the row's edges are the padding, so nothing is needed from another block.
        blocks.span = blocks.own = packets;
        blocks.rows_per_block = std::min<long long>(std::max(1LL, kBlockThreads / packets), static_cast<long long>(f.channels));
        blocks.lane_blocks = (f.channels + blocks.rows_per_block - 1) / blocks.rows_per_block;
    } else {
        const long long halo = exchange ? left + right : 0;
        blocks.segments = (packets + (kBlockThreads - halo) - 1) / (kBlockThreads - halo);
        blocks.own = (packets + blocks.segments - 1) / blocks.segments;
        blocks.halo_left = exchange ? left : 0;
        blocks.span = blocks.own + halo;
        blocks.lane_blocks = f.channels * static_cast<uint64_t>(blocks.segments);
    }
    blocks.threads = blocks.rows_per_block * blocks.span;
    return blocks;
}

}  // namespace

}  // namespace ThorImplementation::DirectConv1d

namespace ThorImplementation::DirectConvText {

std::string gradientSumsFinishSource(const std::string& kernel_name,
                                     uint64_t channels,
                                     uint32_t taps,
                                     bool bias_gradient,
                                     DataType filter_gradient_dtype,
                                     DataType bias_gradient_dtype,
                                     const TapsOfFilter& of) {
    return DirectConv1d::channelsLastFinishSource(kernel_name, channels, taps, bias_gradient, filter_gradient_dtype, bias_gradient_dtype, of);
}

uint64_t gradientSumsFinishThreads(uint64_t channels, uint32_t taps, bool bias_gradient) {
    return DirectConv1d::channelsLastFinishThreads(channels, taps, bias_gradient);
}

}  // namespace ThorImplementation::DirectConvText

namespace ThorImplementation::DirectConv1d {

// The channels-last backward is here, after the finish kernel it shares with the other backwards.
void validate(const ChannelsLastBackwardSpec& spec) {
    validate(spec.forward);
    if (!channelsLastBackwardCovers(spec.forward))
        throw std::invalid_argument("Direct conv1d: the channels-last backward needs a stride and a dilation with no common factor.");
    if (!spec.input_gradient && !spec.filter_gradient)
        throw std::invalid_argument("Direct conv1d: a backward needs a gradient to compute.");
    if (!isValueDType(spec.filter_gradient_dtype) || !isValueDType(spec.bias_gradient_dtype))
        throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 filter and bias gradients.");
    if (spec.values_per_pass != 0 && spec.values_per_pass != 1 && spec.values_per_pass != 2 && spec.values_per_pass != 4 &&
        spec.values_per_pass != 8 && spec.values_per_pass != 16)
        throw std::invalid_argument("Direct conv1d values_per_pass must be 0 (the rule), 1, 2, 4, 8 or 16.");
    const uint32_t group = spec.sum_taps_per_group.value_or(0);
    if (group != 0 && group != 1 && group != 2 && group != 4 && group != 8 && group != 16)
        throw std::invalid_argument("Direct conv1d sum_taps_per_group must be unset (the rule), 0 (the sums in registers), 1, 2, 4, 8 or 16.");
}

bool channelsLastBackwardCovers(const ChannelsLastForwardSpec& forward) {
    validate(forward);
    return std::gcd(forward.stride, forward.dilation) == 1;
}

bool denseDepthwiseCovers(uint64_t kernel_width, uint64_t stride, uint64_t dilation, bool width_kept) {
    if (kernel_width == 0 || stride == 0 || dilation == 0) return false;
    if (stride == 1 && width_kept) return kernel_width <= kMaxWideKernelWidth;
    return kernel_width <= kChannelsLastUnkeptMaxTaps && std::gcd(stride, dilation) == 1;
}

ChannelsLastBackwardSteps channelsLastBackwardSteps(const ChannelsLastForwardSpec& forward) {
    if (!channelsLastBackwardCovers(forward))
        throw std::invalid_argument("Direct conv1d: the channels-last backward needs a stride and a dilation with no common factor.");
    const long long s = forward.stride;
    const long long d = forward.dilation;
    const long long W = static_cast<long long>(forward.input_width);
    const long long W_out = static_cast<long long>(forward.output_width);
    const long long pre = static_cast<long long>(forward.pre_padding);
    const auto floorDiv = [](long long a, long long b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); };
    long long first = 0;
    long long end = 1;
    for (long long phase = 0; phase < d; ++phase) {
        // The phase's tap slot `slot` is position phase * s - pre + slot * d: its slots that are positions of the row,
        // and its outputs.
        const long long q0 = phase * s - pre;
        const long long slot_min = -floorDiv(q0, d);
        const long long slot_max = floorDiv(W - 1 - q0, d);
        if (slot_min <= slot_max) {
            first = std::min(first, floorDiv(slot_min, s));
            end = std::max(end, floorDiv(slot_max, s) + 1);
        }
        if (phase < W_out) end = std::max(end, (W_out - phase + d - 1) / d);
    }
    ChannelsLastBackwardSteps steps;
    steps.first_step = first;
    steps.steps = static_cast<uint64_t>(end - first);
    return steps;
}

ChannelsLastBackwardLanes channelsLastBackwardLanes(const ChannelsLastBackwardSpec& spec) {
    validate(spec);
    ChannelsLastBackwardLanes lanes;
    lanes.strands = spec.forward.channels / packetElements(spec.forward);
    lanes.lane_slots = lanes.strands;
    lanes.lanes_per_sum = 1;
    if (!spec.filter_gradient || lanes.strands > 128) return lanes;
    // Lanes are whole in a block of 256 where their slots divide it: the next power of two, where few of them idle
    // or the lanes are short of a warp (many a block, so many sets of sums otherwise).
    uint64_t slots = 1;
    while (slots < lanes.strands) slots *= 2;
    if (slots <= kWarpSize || (slots - lanes.strands) * 4 <= slots) {
        lanes.lane_slots = slots;
        lanes.lanes_per_sum = static_cast<uint32_t>(256 / slots);
    }
    return lanes;
}

uint32_t preferredMaxPacketElements(const ChannelsLastBackwardSpec& spec) {
    validate(spec);
    return largestPacketForSums(spec.forward.max_packet_elements, spec.forward.kernel_width, spec.input_gradient, spec.filter_gradient,
                                [&](uint32_t most) {
                                    ChannelsLastBackwardSpec candidate = spec;
                                    candidate.forward.max_packet_elements = most;
                                    return std::pair<uint32_t, uint32_t>(packetElements(candidate.forward),
                                                                         channelsLastBackwardLanes(candidate).lanes_per_sum);
                                });
}

namespace {

// The tap slots of x a pass of V steps reads: step v's are v * shift ... v * shift + R - 1.
std::vector<uint64_t> passSlots(uint32_t R, uint64_t shift, uint32_t V) {
    std::vector<uint64_t> slots;
    for (uint32_t v = 0; v < V; ++v) {
        for (uint32_t k = 0; k < R; ++k) {
            const uint64_t slot = v * shift + k;
            if (slots.empty() || slot > slots.back()) slots.push_back(slot);
        }
    }
    return slots;
}

}  // namespace

namespace {

// The floats a strand of the backward holds at V steps a pass: its filter, its windows of x and of dZ, and its sums,
// each where its kernel reads them.
uint64_t channelsLastBackwardHeld(const ChannelsLastBackwardSpec& spec, uint32_t V) {
    const uint32_t R = spec.forward.kernel_width;
    const uint64_t shift = spec.forward.stride;
    const bool sums_z = !spec.forward.epilogue.derivative.empty();
    const uint64_t x = sums_z || spec.filter_gradient ? passSlots(R, shift, V).size() : 0;
    const uint64_t filter = sums_z || spec.input_gradient ? R : 0;
    const uint64_t dz = (spec.input_gradient ? (R + shift - 1) / shift - 1 : 0) + V;
    return (x + dz + filter + (spec.filter_gradient ? R + 1 : 0)) * packetElements(spec.forward);
}

}  // namespace

namespace {

// Whether a strand at V steps a pass keeps its sums of dW in its own memory (preferredSumTapsPerGroup).
bool sumsGoToMemory(const ChannelsLastBackwardSpec& spec, uint32_t V) {
    if (!spec.filter_gradient) return false;
    const uint64_t held = channelsLastBackwardHeld(spec, V);
    const uint64_t sums = static_cast<uint64_t>(spec.forward.kernel_width + 1) * packetElements(spec.forward);
    const uint64_t limit = V < 16                 ? kChannelsLastBackwardSumsHeldLimit
                           : spec.input_gradient ? kChannelsLastBackwardSumsHeldLimitAt16
                                                 : kChannelsLastBackwardSumsHeldLimitAt16WithoutDx;
    return held > limit && kChannelsLastBackwardSumsShare * sums >= held;
}

}  // namespace

uint32_t preferredSumTapsPerGroup(const ChannelsLastBackwardSpec& spec) {
    validate(spec);
    const uint32_t V = spec.values_per_pass != 0 ? spec.values_per_pass : preferredValuesPerPass(spec);
    return sumsGoToMemory(spec, V) ? kChannelsLastBackwardSumTapsPerGroup : 0;
}

uint32_t preferredValuesPerPass(const ChannelsLastBackwardSpec& spec) {
    validate(spec);
    const uint32_t R = spec.forward.kernel_width;
    // The measured passes (see the header), within what a strand holds: its filter, its windows of x and of dZ, and
    // its sums.
    uint32_t values = R > 16 ? 16 : (R > 4 || !spec.input_gradient) ? 8 : 4;
    while (values > 1 && channelsLastBackwardHeld(spec, values) > kChannelsLastBackwardHeldBudget) values /= 2;
    // Where 16 steps would put the sums of dW in the strand's memory and 8 leave them in its registers: 8. (A spec
    // that says where the sums are held has said so for every pass.)
    if (values == 16 && !spec.sum_taps_per_group.has_value() && sumsGoToMemory(spec, 16) && !sumsGoToMemory(spec, 8)) values = 8;
    return values;
}

bool channelsLastBackwardSplits(const ChannelsLastBackwardSpec& spec) {
    validate(spec);
    if (spec.forward.kernel_width > kMaxKernelWidth) return true;
    if (!spec.input_gradient || !spec.filter_gradient || !spec.forward.epilogue.derivative.empty() || elementBytes(spec.forward.output_dtype) != 2) return false;
    return spec.forward.stride == 1 ? spec.forward.kernel_width > kOneBackwardKernelMaxTaps : preferredSumTapsPerGroup(spec) != 0;
}

ChannelsLastBackwardPlan planChannelsLastBackward(const ChannelsLastBackwardSpec& spec, std::optional<bool> split) {
    validate(spec);
    ChannelsLastBackwardPlan plan;
    if (!split.value_or(channelsLastBackwardSplits(spec))) {
        plan.gradients.push_back(spec);
        return plan;
    }
    ChannelsLastBackwardSpec gradient = spec;
    Epilogue& epilogue = gradient.forward.epilogue;
    if (!epilogue.derivative.empty()) {
        // The forward, with dY * derivative(Z) in place of the epilogue's result.
        ChannelsLastForwardSpec dz = spec.forward;
        dz.output_dtype = DataType::FP32;
        dz.values_per_step = 0;
        dz.epilogue = Epilogue{};
        dz.epilogue.channel_operands = epilogue.channel_operands;
        dz.epilogue.statements = epilogue.derivative_statements;
        dz.epilogue.result = "({v0} * " + epilogue.derivative + ")";
        dz.epilogue.value_operands = {spec.forward.output_dtype};
        plan.preactivation_gradient = dz;
        // What is left of the epilogue is its bias, for dBias.
        gradient.forward.output_dtype = DataType::FP32;
        epilogue.derivative.clear();
        epilogue.derivative_statements.clear();
    }
    for (const bool input : {true, false}) {
        if (input ? !spec.input_gradient : !spec.filter_gradient) continue;
        if (input && spec.forward.stride == 1) {
            // dX[p] = sum over k of filter[k] * dZ[p + pre - k * dilation]: the forward on dZ with the filter reversed.
            ChannelsLastForwardSpec& dx = plan.input_gradient.emplace(gradient.forward);
            dx.input_dtype = gradient.forward.output_dtype;
            dx.output_dtype = gradient.forward.input_dtype;
            dx.input_width = spec.forward.output_width;
            dx.output_width = spec.forward.input_width;
            dx.pre_padding = spec.forward.dilation * (spec.forward.kernel_width - 1) - spec.forward.pre_padding;
            dx.epilogue = Epilogue::none();
            dx.values_per_step = 0;
            dx.reversed_filter = true;
            continue;
        }
        gradient.input_gradient = input;
        gradient.filter_gradient = !input;
        plan.gradients.push_back(gradient);
    }
    return plan;
}

ChannelsLastBackwardSource emitChannelsLastBackward(const ChannelsLastBackwardSpec& spec) {
    validate(spec);
    const ChannelsLastForwardSpec& f = spec.forward;
    const uint32_t P = packetElements(f);
    const uint32_t R = f.kernel_width;
    const uint64_t shift = f.stride;  // tap slots a step moves: stride / gcd(stride, dilation), and the gcd is 1
    const uint32_t V = spec.values_per_pass != 0 ? spec.values_per_pass : preferredValuesPerPass(spec);
    const ChannelsLastBackwardSteps steps = channelsLastBackwardSteps(f);
    const ChannelsLastBackwardLanes lanes = channelsLastBackwardLanes(spec);
    const bool reduce = lanes.lanes_per_sum > 1;
    const bool activation = !f.epilogue.derivative.empty();
    const bool bias_gradient = spec.filter_gradient && f.epilogue.bias_operand >= 0;
    // x is read for Z (where the epilogue has a derivative) and for dW.
    const bool reads_x = activation || spec.filter_gradient;
    // dX of a step's slots has dZ of the step and of the H steps before it.
    const uint32_t H = spec.input_gradient ? static_cast<uint32_t>((R + shift - 1) / shift - 1) : 0;
    // A lane of whole passes starts whole passes before its own steps, so that the early passes hold early steps only
    // and its own passes its own.
    const uint32_t lead = ((H + V - 1) / V) * V;
    // The slots a pass reads; the first `kept` of them are the pass before's last.
    const std::vector<uint64_t> slots = passSlots(R, shift, V);
    const uint64_t kept = R > shift ? R - shift : 0;
    // The slots of a step whose dX has a term: the others (a stride past the filter) are zeros.
    const uint32_t summed = static_cast<uint32_t>(std::min<uint64_t>(shift, R));

    const size_t operands = f.epilogue.channel_operands.size();
    const uint32_t in_bytes = P * elementBytes(f.input_dtype);
    const uint32_t out_bytes = P * elementBytes(f.output_dtype);
    const std::string in_type = storageType(f.input_dtype);
    const std::string out_type = storageType(f.output_dtype);
    const std::string in_packet = packetType(in_bytes, f.input_dtype);
    const std::string out_packet = packetType(out_bytes, f.output_dtype);

    ChannelsLastBackwardSource out;
    out.kernel_name = "thor_direct_conv1d_channels_last_backward";
    out.packet_elements = P;
    out.strands = lanes.strands;
    out.lane_slots = lanes.lane_slots;
    out.lanes_per_sum = lanes.lanes_per_sum;
    out.phases = f.dilation;
    out.steps = steps;
    out.values_per_pass = V;
    out.warm_up_steps = H;
    out.lead_steps = lead;
    out.scratch_values_per_sum = spec.filter_gradient ? f.channels * (R + 1ULL) : 0;
    out.bias_gradient = bias_gradient;
    out.input_packet_bytes = in_bytes;
    out.output_packet_bytes = out_bytes;
    out.launch_blocks_per_sm = channelsLastBackwardBlocksPerSm(in_bytes);

    std::vector<DataType> dtypes = {f.input_dtype, f.filter_dtype, f.output_dtype};
    dtypes.insert(dtypes.end(), f.epilogue.channel_operands.begin(), f.epilogue.channel_operands.end());
    // dw and dbias are in the signature whether or not they are written.
    dtypes.push_back(spec.filter_gradient_dtype);
    dtypes.push_back(spec.bias_gradient_dtype);

    const auto slotName = [](uint64_t slot, uint32_t j) { return "s" + std::to_string(slot) + "_" + std::to_string(j); };
    // dZ of step `step - H + q`: the H steps before the pass, then the pass's V.
    const auto dzName = [](uint32_t q, uint32_t j) { return "z" + std::to_string(q) + "_" + std::to_string(j); };
    // A strand's sums, in scratch order: per channel the R taps and the bias.
    struct Sum {
        std::string name;
        uint32_t channel;
        uint32_t tap;  // R: the bias
    };
    std::vector<Sum> sums;
    for (uint32_t j = 0; spec.filter_gradient && j < P; ++j) {
        for (uint32_t k = 0; k < R; ++k) sums.push_back({"dw" + std::to_string(k) + "_" + std::to_string(j), j, k});
        if (bias_gradient) sums.push_back({"db_" + std::to_string(j), j, R});
    }

    std::ostringstream ss;
    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << in_type << "* x, const " << out_type << "* dy, const " << storageType(f.filter_dtype)
       << "* filter";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(f.epilogue.channel_operands[i]) << "* e" << i;
    ss << ", " << in_type << "* dx, float* scratch, " << storageType(spec.filter_gradient_dtype) << "* dw, "
       << storageType(spec.bias_gradient_dtype) << "* dbias, unsigned int active_rows, unsigned int steps_per_lane) {\n";
    ss << "  constexpr long long CHANNELS = " << f.channels << "LL;\n";
    ss << "  constexpr long long W_IN = " << f.input_width << "LL;\n";
    ss << "  constexpr long long W_OUT = " << f.output_width << "LL;\n";
    ss << "  constexpr long long PACKET = " << P << "LL;\n";
    ss << "  constexpr long long TAPS = " << R << "LL;\n";
    ss << "  constexpr long long STRIDE = " << f.stride << "LL;      // tap slots a step moves\n";
    ss << "  constexpr long long DILATION = " << f.dilation << "LL;    // positions a slot, outputs a step, and the phases\n";
    ss << "  constexpr long long PRE_PADDING = " << f.pre_padding << "LL;\n";
    ss << "  constexpr long long FIRST_STEP = " << steps.first_step << "LL;  // of a phase's steps: before 0 where slots precede its outputs'\n";
    ss << "  constexpr long long STEPS = " << steps.steps << "LL;\n";
    ss << "  constexpr long long PASS = " << V << "LL;        // steps a pass\n";
    ss << "  constexpr long long WARM_UP = " << H << "LL;     // steps before a lane's own whose dZ its dX reads\n";
    ss << "  constexpr long long LEAD = " << lead << "LL;        // WARM_UP in whole passes: where a lane of whole passes starts\n";
    ss << "  constexpr long long STRANDS = " << lanes.strands << "LL;    // of a lane's slots, those with channels\n";
    ss << "  constexpr unsigned long long LANE_SLOTS = " << lanes.lane_slots << "ULL;\n";
    ss << "  constexpr long long LANES_PER_SUM = " << lanes.lanes_per_sum << "LL;  // lanes whose sums are stored as one set: a block's, or 1\n";
    if (reduce) {
        ss << "  constexpr unsigned int THREADS = 256U;  // a block\n";
        ss << "  __shared__ float block_sums[" << std::min<size_t>(sums.size(), kChannelsLastBlockSumChunk)
           << "U * THREADS];  // sum i of thread t at i * THREADS + t\n";
    }
    ss << "\n";

    // The strand's channels, and its lane: a row, a phase of it, and a run of that phase's steps.
    ss << "  const unsigned long long strand = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    ss << "  const long long lane = static_cast<long long>(strand / LANE_SLOTS);\n";
    ss << "  const long long slot = static_cast<long long>(strand % LANE_SLOTS);\n";
    ss << "  const long long c0 = slot * PACKET;\n";
    ss << "  const long long lane_steps = static_cast<long long>(steps_per_lane);\n";
    ss << "  const long long segments = (STEPS + lane_steps - 1) / lane_steps;\n";
    ss << "  const long long lanes_per_row = DILATION * segments;\n";
    ss << "  const long long row = lane / lanes_per_row;\n";
    ss << "  const bool live = slot < STRANDS && row < static_cast<long long>(active_rows);\n";
    if (!reduce) ss << "  if (!live) return;\n";
    // The sums of dW: the strand's registers, or its own memory (channel j's tap k at j * R + k) where the spec or the
    // rule says so. The array is volatile so that a pass's loads and stores of it are the ones written.
    const uint32_t G = !spec.filter_gradient               ? 0
                       : spec.sum_taps_per_group.has_value() ? spec.sum_taps_per_group.value()
                                                             : preferredSumTapsPerGroup(spec);
    const auto sumAt = [&](uint32_t j, uint32_t k) { return "sum_memory[" + std::to_string(j * R + k) + "]"; };
    if (G != 0) {
        ss << "  volatile float sum_memory[" << P * R << "];  // the strand's sums of dW, a channel's taps together\n";
        ss << "  for (unsigned int i = 0U; i < " << P * R << "U; ++i) sum_memory[i] = 0.0f;\n";
        for (uint32_t j = 0; bias_gradient && j < P; ++j) ss << "  float db_" << j << " = 0.0f;\n";
    } else {
        for (const Sum& sum : sums) ss << "  float " << sum.name << " = 0.0f;\n";
    }
    ss << "  if (live) {\n";
    ss << "    const long long lane_in_row = lane % lanes_per_row;\n";
    ss << "    const long long phase = lane_in_row / segments;\n";
    ss << "    const long long phase_steps = phase < W_OUT ? (W_OUT - phase + DILATION - 1) / DILATION : 0;  // the phase's outputs\n";
    ss << "    const long long own_begin = FIRST_STEP + (lane_in_row % segments) * lane_steps;\n";
    ss << "    const long long own_end = (own_begin + lane_steps < FIRST_STEP + STEPS) ? (own_begin + lane_steps) : (FIRST_STEP + STEPS);\n\n";

    // The strand's P * R filter taps, and its operands where the derivative reads them.
    for (uint32_t k = 0; k < R; ++k) {
        for (uint32_t j = 0; j < P; ++j) {
            ss << "    const float w" << k << "_" << j << " = "
               << decode("filter[(c0 + " + std::to_string(j) + "LL) * TAPS + " + std::to_string(k) + "LL]", f.filter_dtype) << ";\n";
        }
    }
    for (size_t i = 0; activation && i < operands; ++i) {
        for (uint32_t j = 0; j < P; ++j) {
            ss << "    const float e" << i << "_" << j << " = "
               << decode("e" + std::to_string(i) + "[c0 + " + std::to_string(j) + "LL]", f.epilogue.channel_operands[i]) << ";\n";
        }
    }
    ss << "\n";

    // The strand's channels at position 0 of its row.
    if (reads_x) ss << "    const " << in_type << "* const x_row = x + (row * W_IN * CHANNELS + c0);\n";
    ss << "    const " << out_type << "* const dy_row = dy + (row * W_OUT * CHANNELS + c0);\n";
    if (spec.input_gradient) ss << "    " << in_type << "* const dx_row = dx + (row * W_IN * CHANNELS + c0);\n";
    // The pass's first step, and the position of its tap slot 0.
    // A lane of whole passes starts whole passes early; any other starts with the steps it needs, so that its launch
    // can make those and the lane whole passes together: one pass, for a short lane. No step before the row's first
    // has an output or a slot in the row: a lane does not start before it.
    ss << "    const long long lead = lane_steps % PASS != 0 ? WARM_UP : LEAD;\n";
    ss << "    long long step = own_begin - lead > FIRST_STEP ? own_begin - lead : FIRST_STEP;\n";
    ss << "    long long position = phase * STRIDE - PRE_PADDING + step * (STRIDE * DILATION);\n";
    for (size_t i = 0; reads_x && i < slots.size(); ++i) {
        for (uint32_t j = 0; j < P; ++j) ss << "    float " << slotName(slots[i], j) << ";\n";
    }
    for (uint32_t q = 0; q < H + V; ++q) {
        for (uint32_t j = 0; j < P; ++j) ss << "    float " << dzName(q, j) << " = 0.0f;\n";
    }

    // One tap slot of x, decoded: its packet if the position is in the row, else zeros. Unchecked, the position is known
    // to be in the row.
    const auto emitLoad = [&](const std::string& indent, uint64_t slot, bool checked) {
        const std::string address = in_bytes == elementBytes(f.input_dtype)
                                        ? std::string("*(x_row + at * CHANNELS)")
                                        : "*reinterpret_cast<const " + in_packet + "*>(x_row + at * CHANNELS)";
        ss << indent << "{\n";
        ss << indent << "  const long long at = position + " << slot << "LL * DILATION;\n";
        if (checked) {
            ss << indent << "  " << in_packet << " packet{};\n";
            ss << indent << "  if (at >= 0 && at < W_IN) packet = " << address << ";\n";
        } else {
            ss << indent << "  const " << in_packet << " packet = " << address << ";\n";
        }
        for (uint32_t j = 0; j < P; ++j) {
            ss << indent << "  " << slotName(slot, j) << " = "
               << decode(packetLane("packet", in_bytes, f.input_dtype, j, /*for_write=*/false), f.input_dtype) << ";\n";
        }
        ss << indent << "}\n";
    };

    // A pass: every load before any is used (the tap slots not kept, and dY of the steps that have an output), then dZ,
    // the sums, and dX. Unchecked, every step has an output and is the lane's, and every slot is a position of the
    // row. Checked, each step is asked whether it has an output (real) and is the lane's (own), and each slot whether
    // it is a position of the row; the answers choose what is loaded, kept and stored, not what is computed. A slot
    // outside the row is zeros and dY of a step without an output is zeros; Z and dX are summed for every step by the
    // unchecked pass's statements in its order; dZ of a step without an output is 0; every step's terms are added to
    // the sums of dW, with 0 for dZ of a step that is not the lane's; and a slot's dX is stored, after every slot's is
    // summed, where the step is the lane's and the slot in the row. So every multiply-add of the pass is in one run of
    // statements with nothing to ask between them. (With a step's sums inside its questions a checked pass took 1.3
    // to 1.8 times a whole one from 7 taps: zip 2086, see the header.) The values are the ones the questions would
    // give; a sum of dW that is -0, which takes a product under the smallest float, comes out +0.
    // warm: a pass of steps before the lane's own, all with outputs and slots in the row. It takes their dZ and nothing
    // else: the loads and the dZ statements of the whole pass, in its order.
    const auto emitPass = [&](const std::string& pass_in, bool checked, bool warm) {
        for (size_t i = 0; reads_x && i < slots.size(); ++i) {
            if (slots[i] >= kept) emitLoad(pass_in, slots[i], checked);
        }
        for (uint32_t v = 0; v < V; ++v) {
            const std::string address =
                out_bytes == elementBytes(f.output_dtype)
                    ? "*(dy_row + (phase + (step + " + std::to_string(v) + "LL) * DILATION) * CHANNELS)"
                    : "*reinterpret_cast<const " + out_packet + "*>(dy_row + (phase + (step + " + std::to_string(v) +
                          "LL) * DILATION) * CHANNELS)";
            if (checked) {
                ss << pass_in << "const bool real" << v << " = step + " << v << "LL >= 0 && step + " << v << "LL < phase_steps;\n";
                ss << pass_in << "const bool own" << v << " = step + " << v << "LL >= own_begin && step + " << v << "LL < own_end;\n";
                ss << pass_in << out_packet << " gradient" << v << "{};\n";
                ss << pass_in << "if (real" << v << ") gradient" << v << " = " << address << ";\n";
            } else {
                ss << pass_in << "const " << out_packet << " gradient" << v << " = " << address << ";\n";
            }
        }
        // dZ of each step's output: dY, times the derivative at Z where the epilogue has one; 0 where the step has none
        // (its dY is zeros; with a derivative, whatever Z of its slots gives is not taken).
        for (uint32_t v = 0; v < V; ++v) {
            if (activation) ss << pass_in << "{\n";
            const std::string inner = activation ? pass_in + "  " : pass_in;
            for (uint32_t j = 0; j < P; ++j) {
                const std::string dy_value =
                    decode(packetLane("gradient" + std::to_string(v), out_bytes, f.output_dtype, j, /*for_write=*/false), f.output_dtype);
                if (activation) {
                    const std::string z = "acc_" + std::to_string(j);
                    ss << inner << "float " << z << " = w0_" << j << " * " << slotName(v * shift, j) << ";\n";
                    for (uint32_t k = 1; k < R; ++k) {
                        ss << inner << z << " = fmaf(w" << k << "_" << j << ", " << slotName(v * shift + k, j) << ", " << z << ");\n";
                    }
                    const std::string derivative = derivativeAt(
                        ss, inner, f.epilogue, z, [&](size_t i) { return "e" + std::to_string(i) + "_" + std::to_string(j); },
                        std::to_string(j));
                    if (checked) {
                        ss << inner << dzName(H + v, j) << " = real" << v << " ? " << dy_value << " * " << derivative << " : 0.0f;\n";
                    } else {
                        ss << inner << dzName(H + v, j) << " = " << dy_value << " * " << derivative << ";\n";
                    }
                } else {
                    ss << inner << dzName(H + v, j) << " = " << dy_value << ";\n";
                }
            }
            if (activation) ss << pass_in << "}\n";
        }
        if (warm) return;
        // A checked pass of steps before the lane's own has taken their dZ and has no sums and no dX.
        if (checked) ss << pass_in << "if (step + PASS > own_begin) {\n";
        const std::string in = checked ? pass_in + "  " : pass_in;
        // A step's factor of its terms of the sums: dZ, and checked, dZ where the step is the lane's and 0 where it is
        // not (dZ of a step without an output is 0 already).
        const auto term = [&](uint32_t v, uint32_t j) { return checked ? "o_" + std::to_string(j) : dzName(H + v, j); };
        const auto emitFactors = [&](const std::string& indent, uint32_t v, uint32_t j) {
            ss << indent << "const float o_" << j << " = own" << v << " ? " << dzName(H + v, j) << " : 0.0f;\n";
        };
        // dW and dBias: the outputs that are the lane's, in ascending order. With the sums in memory a pass takes them
        // G taps at a time: it loads the G sums, adds their terms of all its steps, and stores them. A sum's terms are
        // the same and in the same order as in registers, a step at a time: the same bits.
        if (G != 0) {
            for (uint32_t j = 0; j < P; ++j) {
                for (uint32_t first = 0; first < R; first += G) {
                    const uint32_t end = std::min(first + G, R);
                    ss << in << "{\n";
                    for (uint32_t k = first; k < end; ++k) ss << in << "  float t" << k << " = " << sumAt(j, k) << ";\n";
                    for (uint32_t v = 0; v < V; ++v) {
                        const std::string body = checked ? in + "    " : in + "  ";
                        if (checked) {
                            ss << in << "  {\n";
                            emitFactors(body, v, j);
                        }
                        for (uint32_t k = first; k < end; ++k) {
                            ss << body << "t" << k << " = fmaf(" << term(v, j) << ", " << slotName(v * shift + k, j) << ", t" << k << ");\n";
                        }
                        if (checked) ss << in << "  }\n";
                    }
                    for (uint32_t k = first; k < end; ++k) ss << in << "  " << sumAt(j, k) << " = t" << k << ";\n";
                    ss << in << "}\n";
                }
            }
            for (uint32_t v = 0; bias_gradient && v < V; ++v) {
                for (uint32_t j = 0; j < P; ++j) {
                    if (checked) {
                        ss << in << "db_" << j << " += own" << v << " ? " << dzName(H + v, j) << " : 0.0f;\n";
                    } else {
                        ss << in << "db_" << j << " += " << dzName(H + v, j) << ";\n";
                    }
                }
            }
        }
        for (uint32_t v = 0; spec.filter_gradient && G == 0 && v < V; ++v) {
            const std::string body = checked ? in + "  " : in;
            if (checked) {
                ss << in << "{\n";
                for (uint32_t j = 0; j < P; ++j) emitFactors(body, v, j);
            }
            for (uint32_t j = 0; j < P; ++j) {
                for (uint32_t k = 0; k < R; ++k) {
                    ss << body << "dw" << k << "_" << j << " = fmaf(" << term(v, j) << ", " << slotName(v * shift + k, j) << ", dw" << k << "_" << j
                       << ");\n";
                }
                if (bias_gradient) ss << body << "db_" << j << " += " << term(v, j) << ";\n";
            }
            if (checked) ss << in << "}\n";
        }
        // dX of each step's slots. Slot step * STRIDE + r is read by the step's output at tap r, by the output a step
        // before at tap r + STRIDE, and so on while the tap is the filter's. Unchecked, a slot's sum is stored as it is
        // made. Checked, the sums of every slot of the pass are made first, in that order, and then the ones of the
        // lane's steps' slots that are positions of the row are stored: no sum waits behind a store's question. They
        // wait as the floats they are; a slot's packet is made at its store.
        const auto emitSlotSum = [&](const std::string& indent, uint32_t v, uint32_t r, const std::string& g) {
            for (uint32_t j = 0; j < P; ++j) {
                ss << indent << "float " << g << j << " = w" << r << "_" << j << " * " << dzName(H + v, j) << ";\n";
                for (uint64_t back = 1; r + back * shift < R; ++back) {
                    ss << indent << g << j << " = fmaf(w" << (r + back * shift) << "_" << j << ", "
                       << dzName(static_cast<uint32_t>(H + v - back), j) << ", " << g << j << ");\n";
                }
            }
        };
        const auto waiting = [](uint32_t v, uint32_t r) { return "g" + std::to_string(v) + "_" + std::to_string(r) + "_"; };
        for (uint32_t v = 0; checked && spec.input_gradient && v < V; ++v) {
            for (uint32_t r = 0; r < summed; ++r) emitSlotSum(in, v, r, waiting(v, r));
        }
        for (uint32_t v = 0; spec.input_gradient && v < V; ++v) {
            for (uint32_t r = 0; r < summed; ++r) {
                const std::string g = checked ? waiting(v, r) : std::string("g_");
                ss << in << "{\n";
                ss << in << "  const long long at = position + " << (v * shift + r) << "LL * DILATION;\n";
                if (!checked) emitSlotSum(in + "  ", v, r, g);
                encodePacket(ss, in + "  ", P, f.input_dtype, "q", [&](uint32_t j) { return g + std::to_string(j); });
                ss << in << "  " << (checked ? "if (own" + std::to_string(v) + " && at >= 0 && at < W_IN) " : std::string())
                   << storeAt("dx_row + at * CHANNELS", in_bytes, f.input_dtype) << "q;\n";
                ss << in << "}\n";
            }
            if (shift > R) {
                // A stride past the filter: no output reads these.
                ss << in << (checked ? "if (own" + std::to_string(v) + ") " : std::string()) << "for (long long r = TAPS; r < STRIDE; ++r) {\n";
                ss << in << "  const long long at = position + (" << v << "LL * STRIDE + r) * DILATION;\n";
                ss << in << "  const " << in_packet << " zero{};\n";
                ss << in << "  " << (checked ? "if (at >= 0 && at < W_IN) " : std::string()) << storeAt("dx_row + at * CHANNELS", in_bytes, f.input_dtype)
                   << "zero;\n";
                ss << in << "}\n";
            }
        }
        if (checked) ss << pass_in << "}\n";
    };

    // A lane's first pass has no pass before it: the slots it would have kept are loaded.
    for (uint64_t slot = 0; reads_x && slot < kept; ++slot) emitLoad("    ", slot, /*checked=*/true);
    // The last tap slot a pass loads, and the last whose dX it writes.
    const uint64_t last_slot = std::max<uint64_t>(slots.empty() ? 0 : slots.back(), static_cast<uint64_t>(V) * shift - 1);
    ss << "    for (; step < own_end; step += PASS, position += PASS * STRIDE * DILATION) {\n";
    // Inside a lane and a row nearly every pass is whole: its steps all have outputs and are the lane's, and its slots
    // are all positions of the row. Those passes run without the questions; a lane's first and last passes, and the
    // ones at a row's ends, with them.
    // (For tests, every pass with the questions: ChannelsLastBackwardSpec::every_pass_checked.)
    const char* whole = spec.every_pass_checked ? "false && " : "";
    ss << "      if (" << whole << "step >= own_begin && step >= 0 && step + PASS <= own_end && step + PASS <= phase_steps && position >= 0 && position + "
       << last_slot << "LL * DILATION < W_IN) {\n";
    emitPass("        ", /*checked=*/false, /*warm=*/false);
    if (H != 0 && !spec.every_pass_checked) {
        // The passes before the lane's own steps take dZ only, without the questions either. (Through the checked
        // pass each took longer than a whole pass of the lane's own: see ChannelsLastBackwardSpec.)
        ss << "      } else if (step + PASS <= own_begin && step >= 0 && step + PASS <= phase_steps && position >= 0 && position + " << last_slot
           << "LL * DILATION < W_IN) {\n";
        emitPass("        ", /*checked=*/false, /*warm=*/true);
    }
    ss << "      } else {\n";
    emitPass("        ", /*checked=*/true, /*warm=*/false);
    ss << "      }\n";
    // The next pass's first slots, and the dZ it reads of this one.
    for (uint64_t slot = 0; reads_x && slot < kept; ++slot) {
        for (uint32_t j = 0; j < P; ++j) ss << "      " << slotName(slot, j) << " = " << slotName(slot + V * shift, j) << ";\n";
    }
    for (uint32_t q = 0; q < H; ++q) {
        for (uint32_t j = 0; j < P; ++j) ss << "      " << dzName(q, j) << " = " << dzName(q + V, j) << ";\n";
    }
    ss << "    }\n";
    ss << "  }\n";
    for (const Sum& sum : sums) {
        if (G != 0 && sum.tap < R) ss << "  const float " << sum.name << " = " << sumAt(sum.channel, sum.tap) << ";\n";
    }

    if (spec.filter_gradient) {
        // A strand's channels are its own, so a set of sums is complete for its lanes: a launch of one set stores dW
        // and dBias itself. Otherwise the sets go to scratch for the finish to add: per set the R taps and the bias,
        // each the channels.
        ss << "  const bool one_set = static_cast<long long>(active_rows) * lanes_per_row <= LANES_PER_SUM;\n";
        const auto emitStore = [&](const std::string& indent, const Sum& sum, const std::string& value, const std::string& set) {
            const std::string channel = "(c0 + " + std::to_string(sum.channel) + "LL)";
            ss << indent << "if (one_set) {\n";
            if (sum.tap < R) {
                ss << indent << "  dw[" << channel << " * TAPS + " << sum.tap << "LL] = " << encode(value, spec.filter_gradient_dtype) << ";\n";
            } else {
                ss << indent << "  dbias[" << channel << "] = " << encode(value, spec.bias_gradient_dtype) << ";\n";
            }
            ss << indent << "} else {\n";
            ss << indent << "  scratch[(" << set << " * (TAPS + 1) + " << sum.tap << "LL) * CHANNELS + " << channel << "] = " << value << ";\n";
            ss << indent << "}\n";
        };
        if (!reduce) {
            for (const Sum& sum : sums) emitStore("  ", sum, sum.name, "lane");
        } else {
            // A block's lanes are whole: the strands of its first lane add the block's sums of their channels, a chunk
            // of them at a time through shared memory, lanes ascending.
            for (size_t first = 0; first < sums.size(); first += kChannelsLastBlockSumChunk) {
                const size_t count = std::min<size_t>(kChannelsLastBlockSumChunk, sums.size() - first);
                if (first != 0) ss << "  __syncthreads();\n";
                for (size_t i = 0; i < count; ++i) ss << "  block_sums[" << i << "U * THREADS + threadIdx.x] = " << sums[first + i].name << ";\n";
                ss << "  __syncthreads();\n";
                ss << "  if (live && threadIdx.x < LANE_SLOTS) {\n";
                for (size_t i = 0; i < count; ++i) {
                    ss << "    {\n";
                    ss << "      float sum = block_sums[" << i << "U * THREADS + threadIdx.x];\n";
                    ss << "      for (unsigned int other = 1U; other < static_cast<unsigned int>(LANES_PER_SUM); ++other)\n";
                    ss << "        sum += block_sums[" << i << "U * THREADS + threadIdx.x + other * static_cast<unsigned int>(LANE_SLOTS)];\n";
                    emitStore("      ", sums[first + i], "sum", "static_cast<long long>(blockIdx.x)");
                    ss << "    }\n";
                }
                ss << "  }\n";
            }
        }
    }
    ss << "}\n";
    out.source = ss.str();

    if (spec.filter_gradient) {
        out.finish_kernel_name = "thor_direct_conv1d_channels_last_backward_finish";
        out.finish_source = channelsLastFinishSource(out.finish_kernel_name, f.channels, R, bias_gradient, spec.filter_gradient_dtype,
                                                     spec.bias_gradient_dtype);
        out.finish_threads = channelsLastFinishThreads(f.channels, R, bias_gradient);
    }
    return out;
}

bool sharedNeighborsApply(const DenseBackwardSpec& spec) {
    validateBackwardBase(spec);
    return backwardBlocks(spec, /*exchange=*/false).shared_exists;
}

Neighbors preferredNeighbors(const DenseBackwardSpec& spec) {
    // Measured on an RTX 5090: SHARED is as fast or faster wherever it exists, from 4% at 4 taps to twice
    // as fast at 31. RECOMPUTE is for specs without the form. (The input gradient of a grouped convolution has the
    // SHARED form only.)
    return sharedNeighborsApply(spec) ? Neighbors::SHARED : Neighbors::RECOMPUTE;
}

bool denseBackwardExists(const DenseBackwardSpec& spec) {
    validateBackwardBase(spec);
    return !(spec.input_gradient && isGrouped(spec.forward)) || backwardBlocks(spec, /*exchange=*/false).shared_exists;
}

bool directKernelsPreferred(const DenseForwardSpec& forward) {
    DenseBackwardSpec backward;  // dX, dW and dBias
    backward.forward = forward;
    backward.forward.epilogue = Epilogue::none();
    validateBackwardBase(backward);
    if (!isGrouped(forward)) return true;
    if (forward.channels_per_group > kPreferredGroupChannels || forward.outputs_per_group > kPreferredGroupChannels ||
        std::max(forward.channels_per_group, forward.outputs_per_group) * forward.kernel_width > kPreferredGroupFilterTaps) {
        return false;
    }
    // The backward's halo is in packets, and the packet follows the widths and the dtypes.
    return denseBackwardExists(backward);
}

DenseBackwardSource emitDenseBackward(const DenseBackwardSpec& spec) {
    validate(spec);
    const DenseForwardSpec& f = spec.forward;
    const long long P = packetElements(f);
    const long long R = f.kernel_width;
    const long long S = f.stride;
    const long long D = f.dilation;
    const long long PRE = f.pre_padding;
    const size_t operands = f.epilogue.channel_operands.size();
    const uint32_t in_bytes = static_cast<uint32_t>(P) * elementBytes(f.input_dtype);
    const uint32_t out_bytes = static_cast<uint32_t>(P) * elementBytes(f.output_dtype);
    const std::string in_packet = packetType(in_bytes, f.input_dtype);
    const std::string out_packet = packetType(out_bytes, f.output_dtype);
    const bool activation = !f.epilogue.derivative.empty();
    const bool bias_gradient = spec.filter_gradient && f.epilogue.bias_operand >= 0;
    const bool shared = spec.neighbors == Neighbors::SHARED;
    const BackwardBlocks blocks = backwardBlocks(spec, shared);
    // A grouped convolution: CG input and M output channels a group, T filter taps an output channel. With dZ exchanged
    // (`parted`), a block's unit is a group and its parts are the group's channels (see BackwardBlocks::parts).
    const long long CG = static_cast<long long>(f.channels_per_group);
    const long long M = static_cast<long long>(f.outputs_per_group);
    const long long T = CG * R;
    const bool grouped = isGrouped(f);
    const bool parted = blocks.parts > 1;
    const uint64_t input_channels = f.channels / f.outputs_per_group * f.channels_per_group;
    // Partial sums a round of the block's reduction carries, and the shared words a thread has: one per dZ it shares
    // and one per partial sum of a round.
    const long long sums = spec.filter_gradient ? T + (bias_gradient ? 1 : 0) : 0;  // a strand's partial sums: dW, then dBias
    const long long reduce_width = std::min<long long>(sums, 8);
    const long long shared_width = std::max<long long>(shared ? P : 0, reduce_width);
    const auto isOwn = [&](long long a) { return a >= 0 && a < P; };

    // Everything is relative to the strand's packet q: outputs a (output position q * P + a) and inputs b (input
    // position q * P * stride + b). Output a reads input a * stride - pre_padding + k * dilation at tap k.
    const auto inputOf = [&](long long a, long long k) { return a * S - PRE + k * D; };
    // The outputs whose dZ the strand uses: its own (for dW and dBias, and to share) and every output that reads one of
    // its inputs (for dX).
    std::vector<long long> outputs;
    if (spec.filter_gradient || shared) {
        for (long long a = 0; a < P; ++a) outputs.push_back(a);
    }
    // dX[b]: its terms as (tap, output), in ascending tap order.
    const std::vector<std::vector<std::pair<long long, long long>>> dx_terms =
        spec.input_gradient ? inputGradientTerms(f, P) : std::vector<std::vector<std::pair<long long, long long>>>{};
    for (const auto& terms : dx_terms) {
        for (const auto& [k, a] : terms) outputs.push_back(a);
    }
    std::sort(outputs.begin(), outputs.end());
    outputs.erase(std::unique(outputs.begin(), outputs.end()), outputs.end());
    // The outputs whose dZ comes from global memory (the rest come from shared memory), and the x elements that takes:
    // the taps of every output whose Z is recomputed, and of the strand's own outputs for dW.
    std::vector<long long> loaded_outputs, shared_outputs, inputs;
    if (parted) {
        // A parted strand reads every dZ of its dX from shared memory, its own output channel's included: the terms are
        // the group's M output channels at these outputs.
        for (const auto& terms : dx_terms) {
            for (const auto& [k, a] : terms) shared_outputs.push_back(a);
        }
        std::sort(shared_outputs.begin(), shared_outputs.end());
        shared_outputs.erase(std::unique(shared_outputs.begin(), shared_outputs.end()), shared_outputs.end());
    }
    for (long long a : outputs) {
        if (parted && !isOwn(a)) continue;
        if (!parted && shared && !isOwn(a)) {
            shared_outputs.push_back(a);
            continue;
        }
        loaded_outputs.push_back(a);
        if (!activation && !(spec.filter_gradient && isOwn(a))) continue;
        for (long long k = 0; k < R; ++k) inputs.push_back(inputOf(a, k));
    }
    std::sort(inputs.begin(), inputs.end());
    inputs.erase(std::unique(inputs.begin(), inputs.end()), inputs.end());
    const auto packetsOf = [&](const std::vector<long long>& positions) {
        std::vector<long long> packets;
        for (long long position : positions) {
            const long long packet = floorDivide(position, P);
            if (packets.empty() || packets.back() != packet) packets.push_back(packet);
        }
        return packets;
    };
    const std::vector<long long> x_packets = packetsOf(inputs);
    const std::vector<long long> g_packets = packetsOf(loaded_outputs);
    const std::vector<long long> s_packets = packetsOf(shared_outputs);
    const auto indexIn = [](const std::vector<long long>& packets, long long packet) {
        return static_cast<size_t>(std::lower_bound(packets.begin(), packets.end(), packet) - packets.begin());
    };
    const auto name = [&](const char* prefix, const std::vector<long long>& packets, long long position) {
        const long long packet = floorDivide(position, P);
        return std::string(prefix) + std::to_string(indexIn(packets, packet)) + "_" + std::to_string(position - packet * P);
    };
    const auto dzName = [&](long long a) {
        return "dz" + std::to_string(static_cast<size_t>(std::lower_bound(outputs.begin(), outputs.end(), a) - outputs.begin()));
    };

    DenseBackwardSource out;
    out.kernel_name = shared ? "thor_direct_conv1d_dense_backward_shared" : "thor_direct_conv1d_dense_backward";
    out.packet_elements = static_cast<uint32_t>(P);
    const uint64_t packets_out = f.output_width / P;
    const uint64_t packets_in = f.input_width / P;
    out.packets_per_row = backwardPacketsPerRow(spec, P);
    out.threads_per_block = static_cast<uint32_t>(blocks.threads);
    out.lane_slots = blocks.lane_blocks * static_cast<uint64_t>(blocks.threads);
    out.segments_per_row = static_cast<uint32_t>(blocks.segments);
    out.input_channels = input_channels;
    out.filter_taps = static_cast<uint32_t>(T);
    out.scratch_values_per_lane = spec.filter_gradient ? f.channels * static_cast<uint64_t>(T + 1) * blocks.segments : 0;
    out.one_lane_finishes = spec.filter_gradient && blocks.segments == 1;
    out.input_packets = static_cast<uint32_t>(x_packets.size());
    out.gradient_packets = static_cast<uint32_t>(g_packets.size());
    out.input_packet_bytes = in_bytes;
    out.output_packet_bytes = out_bytes;
    out.bias_gradient = bias_gradient;

    std::vector<DataType> dtypes = {f.input_dtype, f.filter_dtype, f.output_dtype};
    dtypes.insert(dtypes.end(), f.epilogue.channel_operands.begin(), f.epilogue.channel_operands.end());
    if (out.one_lane_finishes) {
        dtypes.push_back(spec.filter_gradient_dtype);
        if (bias_gradient) dtypes.push_back(spec.bias_gradient_dtype);
    }

    std::ostringstream ss;
    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << storageType(f.input_dtype) << "* x, const " << storageType(f.output_dtype)
       << "* dy, const " << storageType(f.filter_dtype) << "* filter";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(f.epilogue.channel_operands[i]) << "* e" << i;
    ss << ", " << storageType(f.input_dtype) << "* dx, float* scratch, " << storageType(spec.filter_gradient_dtype) << "* dw, "
       << storageType(spec.bias_gradient_dtype) << "* dbias, unsigned int active_rows, unsigned int rows_per_lane) {\n";
    ss << "  constexpr long long CHANNELS = " << f.channels << "LL;\n";
    if (grouped) {
        ss << "  constexpr long long CHANNELS_IN = " << input_channels << "LL;\n";
        ss << "  constexpr long long GROUP_IN = " << CG << "LL;\n";
        ss << "  constexpr long long GROUP_OUT = " << M << "LL;\n";
        ss << "  constexpr long long KERNEL = " << R << "LL;\n";
    }
    ss << "  constexpr long long W_IN = " << f.input_width << "LL;\n";
    ss << "  constexpr long long W_OUT = " << f.output_width << "LL;\n";
    ss << "  constexpr long long PACKET = " << P << "LL;\n";
    ss << "  constexpr long long STRIDE = " << S << "LL;\n";
    ss << "  constexpr long long TAPS = " << T << "LL;" << (grouped ? "  // of one output channel: GROUP_IN * KERNEL" : "") << "\n";
    ss << "  constexpr long long PACKETS_OUT = " << packets_out << "LL;\n";
    ss << "  constexpr long long PACKETS_IN = " << packets_in << "LL;\n";
    ss << "  constexpr unsigned long long PACKETS = " << out.packets_per_row << "ULL;\n";
    ss << "  constexpr long long THREADS = " << blocks.threads << "LL;  // the block size\n";
    ss << "  constexpr long long SPAN = " << blocks.span << "LL;\n";
    ss << "  constexpr long long OWN = " << blocks.own << "LL;\n";
    ss << "  constexpr long long HALO_LEFT = " << blocks.halo_left << "LL;\n";
    ss << "  constexpr long long SEGMENTS = " << blocks.segments << "LL;\n";
    ss << "  constexpr long long ROWS_PER_BLOCK = " << blocks.rows_per_block << "LL;\n";
    if (parted) {
        ss << "  constexpr long long PARTS = " << blocks.parts << "LL;  // of a group, side by side in its block\n";
        ss << "  constexpr long long GROUPS = " << f.channels / f.outputs_per_group << "LL;\n";
    }
    ss << "  constexpr unsigned long long LANE_BLOCKS = " << blocks.lane_blocks << "ULL;\n";
    if (shared_width > 0) {
        // Word j of thread t at j * THREADS + t: a warp's threads touch 32 adjacent words, one per bank.
        ss << "  __shared__ float values[THREADS * " << shared_width << "LL];\n";
    }
    ss << "\n";
    ss << "  const long long t = threadIdx.x;\n";
    ss << "  const unsigned long long lane = blockIdx.x / LANE_BLOCKS;\n";
    if (parted) {
        // Part p of a group computes dZ of the group's output channel p (p < GROUP_OUT) and writes dX of its input
        // channel p (p < GROUP_IN). c and ci stay inside the group where the part has no such channel; they are not used.
        ss << "  const long long part = (t / SPAN) % PARTS;\n";
        ss << "  const long long unit = static_cast<long long>(blockIdx.x % LANE_BLOCKS) * ROWS_PER_BLOCK + t / (SPAN * PARTS);\n";
        ss << "  const long long group_index = unit / SEGMENTS;\n";
        ss << "  const long long segment = unit % SEGMENTS;\n";
        ss << "  const long long q = segment * OWN + t % SPAN - HALO_LEFT;\n";
        ss << "  if (group_index >= GROUPS) return;\n";
        ss << "  const long long c = group_index * GROUP_OUT + (part < GROUP_OUT ? part : 0LL);\n";
        ss << "  const long long ci = part < GROUP_IN ? part : 0LL;\n";
    } else {
        ss << "  const long long unit = static_cast<long long>(blockIdx.x % LANE_BLOCKS) * ROWS_PER_BLOCK + t / SPAN;\n";
        ss << "  const long long c = unit / SEGMENTS;\n";
        ss << "  const long long segment = unit % SEGMENTS;\n";
        ss << "  const long long q = segment * OWN + t % SPAN - HALO_LEFT;\n";
        ss << "  if (c >= CHANNELS) return;\n";
        if (grouped) ss << "  const long long group_index = c / GROUP_OUT;\n";
    }
    ss << "  const long long n_begin = static_cast<long long>(lane * rows_per_lane);\n";
    ss << "  if (n_begin >= static_cast<long long>(active_rows)) return;\n";
    ss << "  const long long n_end = (n_begin + rows_per_lane < static_cast<long long>(active_rows)) ? (n_begin + rows_per_lane) : "
          "static_cast<long long>(active_rows);\n";
    // A thread owns its packet when it is not a halo thread. With exchanged neighbours it computes dZ of its output
    // packet where that exists, owned or not.
    ss << "  const bool owner = t % SPAN >= HALO_LEFT && t % SPAN < HALO_LEFT + OWN && q < static_cast<long long>(PACKETS);\n";
    if (parted) {
        ss << "  const bool computes = part < GROUP_OUT && q >= 0 && q < PACKETS_OUT;\n";
        ss << "  const bool writes = owner && part < GROUP_IN;\n";
        ss << "  if (!computes && !owner) return;\n";
    } else if (shared) {
        ss << "  const bool computes = q >= 0 && q < PACKETS_OUT;\n";
        ss << "  if (!computes && !owner) return;\n";
    } else {
        ss << "  if (!owner) return;\n";
    }
    ss << "\n";

    // The filter taps: w<k> of a depthwise channel; of a grouped one, w<ci>_<k> of the strand's output channel (for Z and
    // dW) and u<o>_<k> of the group's output channel o at the strand's input channel (for dX).
    const auto weight = [&](long long input, long long k) {
        return grouped ? "w" + std::to_string(input) + "_" + std::to_string(k) : "w" + std::to_string(k);
    };
    for (long long input = 0; input < CG; ++input) {
        for (long long k = 0; k < R; ++k) {
            ss << "  const float " << weight(input, k) << " = "
               << decode("filter[c * TAPS + " + std::to_string(input * R + k) + "LL]", f.filter_dtype) << ";\n";
        }
    }
    if (parted) {
        for (long long o = 0; o < M; ++o) {
            for (long long k = 0; k < R; ++k) {
                ss << "  const float u" << o << "_" << k << " = "
                   << decode("filter[((group_index * GROUP_OUT + " + std::to_string(o) + "LL) * GROUP_IN + ci) * KERNEL + " + std::to_string(k) + "LL]",
                             f.filter_dtype)
                   << ";\n";
            }
        }
    }
    if (activation) {
        for (size_t i = 0; i < operands; ++i) {
            ss << "  const float operand" << i << " = " << decode("e" + std::to_string(i) + "[c]", f.epilogue.channel_operands[i]) << ";\n";
        }
    }
    ss << "\n";

    // Which packets are inside their rows: the same for every batch item. A packet outside reads as zeros: zero
    // padding for x, and no gradient for an output that does not exist.
    ss << "  const long long q_in = q * STRIDE;\n";
    const auto validity = [&](const char* prefix, const std::vector<long long>& packets, const char* base, const char* count,
                              bool with_inside) {
        if (packets.empty()) return;
        if (with_inside) {
            ss << "  const bool " << prefix << "_inside = " << base << " + (" << packets.front() << "LL) >= 0 && " << base << " + ("
               << packets.back() << "LL) < " << count << ";\n";
        }
        for (size_t i = 0; i < packets.size(); ++i) {
            ss << "  const bool " << prefix << "_ok" << i << " = " << base << " + (" << packets[i] << "LL) >= 0 && " << base << " + ("
               << packets[i] << "LL) < " << count << ";\n";
        }
    };
    validity("x", x_packets, "q_in", "PACKETS_IN", true);
    validity("g", g_packets, "q", "PACKETS_OUT", true);
    validity("s", s_packets, "q", "PACKETS_OUT", false);
    for (long long i = 0; spec.input_gradient && i < S; ++i) {
        ss << "  const bool dx_ok" << i << " = q_in + " << i << "LL < PACKETS_IN;\n";
    }
    if (grouped) {
        // in_at: the group's first input row. A part's dX row is its input channel's.
        ss << "  long long in_at = (n_begin * CHANNELS_IN + group_index * GROUP_IN) * W_IN + q_in * PACKET;\n";
        ss << "  long long out_at = (n_begin * CHANNELS + c) * W_OUT + q * PACKET;\n";
        ss << "  constexpr long long IN_STEP = CHANNELS_IN * W_IN;\n";
        ss << "  constexpr long long OUT_STEP = CHANNELS * W_OUT;\n";
        if (parted) ss << "  const long long dx_row = ci * W_IN;\n";
    } else {
        ss << "  long long in_at = (n_begin * CHANNELS + c) * W_IN + q_in * PACKET;\n";
        ss << "  long long out_at = (n_begin * CHANNELS + c) * W_OUT + q * PACKET;\n";
        ss << "  constexpr long long IN_STEP = CHANNELS * W_IN;\n";
        ss << "  constexpr long long OUT_STEP = CHANNELS * W_OUT;\n";
    }
    if (spec.filter_gradient) {
        for (long long k = 0; k < T; ++k) ss << "  float dw" << k << " = 0.0f;\n";
        ss << "  float db = 0.0f;\n";
    }

    const auto loads = [&](const std::string& indent, const char* prefix, const char* variable, const std::vector<long long>& packets,
                           const std::string& base, const std::string& packet_type, uint32_t packet_bytes, DataType dtype) {
        if (packets.empty()) return;
        const auto load = [&](long long packet) {
            const std::string address = base + " + (" + std::to_string(packet * P) + "LL))";
            if (packet_bytes == elementBytes(dtype)) return "*(" + address;
            return "*reinterpret_cast<const " + packet_type + "*>(" + address;
        };
        for (size_t i = 0; i < packets.size(); ++i) ss << indent << packet_type << " " << variable << i << "{};\n";
        ss << indent << "if (" << prefix << "_inside) {\n";
        for (size_t i = 0; i < packets.size(); ++i) ss << indent << "  " << variable << i << " = " << load(packets[i]) << ");\n";
        ss << indent << "} else {\n";
        for (size_t i = 0; i < packets.size(); ++i) {
            ss << indent << "  if (" << prefix << "_ok" << i << ") " << variable << i << " = " << load(packets[i]) << ");\n";
        }
        ss << indent << "}\n";
    };
    // The x and dY packets from global memory, and dZ of the outputs they give: dY, times the epilogue's derivative at
    // the recomputed Z where there is one. `declare`: dz as new constants, else assigned to variables that exist.
    // x element b of the group's input row `input` (the channel's own row for a depthwise convolution).
    const auto xName = [&](long long input, long long b) {
        return name(grouped ? ("x" + std::to_string(input) + "_").c_str() : "x", x_packets, b);
    };
    const auto loadedGradients = [&](const std::string& indent, bool declare) {
        const auto packetVariable = [&](long long input) { return grouped ? "vx" + std::to_string(input) + "_" : std::string("vx"); };
        for (long long input = 0; input < CG; ++input) {
            const std::string base = grouped ? "x + (in_at + (" + std::to_string(input * static_cast<long long>(f.input_width)) + "LL)" : "x + (in_at";
            loads(indent, "x", packetVariable(input).c_str(), x_packets, base, in_packet, in_bytes, f.input_dtype);
        }
        loads(indent, "g", "vg", g_packets, "dy + (out_at", out_packet, out_bytes, f.output_dtype);
        for (long long input = 0; input < CG; ++input) {
            for (long long b : inputs) {
                const long long packet = floorDivide(b, P);
                ss << indent << "const float " << xName(input, b) << " = "
                   << decode(packetLane(packetVariable(input) + std::to_string(indexIn(x_packets, packet)), in_bytes, f.input_dtype,
                                        static_cast<uint32_t>(b - packet * P), /*for_write=*/false),
                             f.input_dtype)
                   << ";\n";
            }
        }
        for (long long a : loaded_outputs) {
            const long long packet = floorDivide(a, P);
            const std::string dy_value = decode(packetLane("vg" + std::to_string(indexIn(g_packets, packet)), out_bytes, f.output_dtype,
                                                           static_cast<uint32_t>(a - packet * P), /*for_write=*/false),
                                                f.output_dtype);
            const std::string dz = dzName(a);
            const std::string target = declare ? "const float " + dz : dz;
            if (!activation) {
                ss << indent << target << " = " << dy_value << ";\n";
                continue;
            }
            const std::string z = "z" + dz.substr(2);
            // The forward's order: input rows ascending, each one's taps ascending.
            ss << indent << "float " << z << " = " << weight(0, 0) << " * " << xName(0, inputOf(a, 0)) << ";\n";
            for (long long input = 0; input < CG; ++input) {
                for (long long k = input == 0 ? 1 : 0; k < R; ++k) {
                    ss << indent << z << " = fmaf(" << weight(input, k) << ", " << xName(input, inputOf(a, k)) << ", " << z << ");\n";
                }
            }
            const std::string derivative =
                derivativeAt(ss, indent, f.epilogue, z, [](size_t i) { return "operand" + std::to_string(i); }, z);
            ss << indent << target << " = " << dy_value << " * " << derivative << ";\n";
        }
    };
    // dZ of the group's output channel o at output a, as a parted strand read it from shared memory.
    const auto sharedName = [&](long long o, long long a) {
        return "s" + std::to_string(o) + "_" +
               std::to_string(static_cast<size_t>(std::lower_bound(shared_outputs.begin(), shared_outputs.end(), a) - shared_outputs.begin()));
    };
    // dX: one packet at a time, each element its taps in ascending order.
    const auto inputGradient = [&](const std::string& indent) {
        for (long long i = 0; spec.input_gradient && i < S; ++i) {
            ss << indent << "if (dx_ok" << i << ") {\n";
            for (long long j = 0; j < P; ++j) {
                const auto& terms = dx_terms[i * P + j];
                if (terms.empty()) {
                    ss << indent << "  const float acc_" << j << " = 0.0f;\n";
                    continue;
                }
                if (parted) {
                    // The group's output channels ascending, each one's taps ascending.
                    for (long long o = 0; o < M; ++o) {
                        for (size_t term = 0; term < terms.size(); ++term) {
                            const std::string tap = "u" + std::to_string(o) + "_" + std::to_string(terms[term].first);
                            const std::string dz = sharedName(o, terms[term].second);
                            if (o == 0 && term == 0) {
                                ss << indent << "  float acc_" << j << " = " << tap << " * " << dz << ";\n";
                            } else {
                                ss << indent << "  acc_" << j << " = fmaf(" << tap << ", " << dz << ", acc_" << j << ");\n";
                            }
                        }
                    }
                    continue;
                }
                ss << indent << "  float acc_" << j << " = w" << terms[0].first << " * " << dzName(terms[0].second) << ";\n";
                for (size_t term = 1; term < terms.size(); ++term) {
                    ss << indent << "  acc_" << j << " = fmaf(w" << terms[term].first << ", " << dzName(terms[term].second) << ", acc_" << j
                       << ");\n";
                }
            }
            epilogueAndStore(ss, indent + "  ", static_cast<uint32_t>(P), Epilogue::none(), f.input_dtype,
                             std::string("dx + (in_at + ") + (parted ? "dx_row + " : "") + "(" + std::to_string(i * P) + "LL))");
            ss << indent << "}\n";
        }
    };
    // The strand's own outputs' terms of dW and dBias, outputs in ascending order.
    const auto filterGradient = [&](const std::string& indent) {
        if (!spec.filter_gradient) return;
        for (long long a = 0; a < P; ++a) {
            for (long long input = 0; input < CG; ++input) {
                for (long long k = 0; k < R; ++k) {
                    ss << indent << "dw" << input * R + k << " = fmaf(" << dzName(a) << ", " << xName(input, inputOf(a, k)) << ", dw"
                       << input * R + k << ");\n";
                }
            }
            ss << indent << "db += " << dzName(a) << ";\n";
        }
    };

    ss << "  for (long long n = n_begin; n < n_end; ++n, in_at += IN_STEP, out_at += OUT_STEP) {\n";
    if (shared) {
        for (long long a = 0; a < P; ++a) ss << "    float " << dzName(a) << " = 0.0f;\n";
        ss << "    if (computes) {\n";
        loadedGradients("      ", /*declare=*/false);
        for (long long a = 0; a < P; ++a) ss << "      values[" << a << "LL * THREADS + t] = " << dzName(a) << ";\n";
        filterGradient("      ");
        ss << "    }\n";
        ss << "    __syncthreads();\n";
        ss << "    if (" << (parted ? "writes" : "owner") << ") {\n";
        for (long long o = 0; parted && o < M; ++o) {
            // Part o's thread of the strand's own unit, `packet` strands along.
            for (long long a : shared_outputs) {
                const long long packet = floorDivide(a, P);
                ss << "      const float " << sharedName(o, a) << " = s_ok" << indexIn(s_packets, packet) << " ? values[" << (a - packet * P)
                   << "LL * THREADS + (t + (" << o << "LL - part) * SPAN + (" << packet << "LL))] : 0.0f;\n";
            }
        }
        for (long long a : shared_outputs) {
            if (parted) break;
            const long long packet = floorDivide(a, P);
            ss << "      const float " << dzName(a) << " = s_ok" << indexIn(s_packets, packet) << " ? values[" << (a - packet * P)
               << "LL * THREADS + (t + (" << packet << "LL))] : 0.0f;\n";
        }
        inputGradient("      ");
        ss << "    }\n";
        // The next batch item's dZ may be stored only once every thread has read this one's.
        ss << "    __syncthreads();\n";
    } else {
        loadedGradients("    ", /*declare=*/true);
        inputGradient("    ");
        filterGradient("    ");
    }
    ss << "  }\n";
    if (spec.filter_gradient) {
        // The block adds its owners' partial sums, a span at a time and reduce_width sums a round. Every owner stores
        // its sums to shared memory. Then each group of 16 owners adds its own: the group's member i adds the group's
        // values of sum i (a different thread for every sum, so the chains run side by side) and leaves the result in
        // the group's first word. Then the span's owner i adds the groups' results of sum i and stores it. Always in
        // that order: bitwise the same for the same launch layout.
        if (parted) {
            ss << "  if (!owner || part >= GROUP_OUT) return;  // the output channels' rows have the sums\n";
        } else if (shared) {
            ss << "  if (!owner) return;\n";
        }
        ss << "  constexpr int GROUP = 16;\n";
        ss << "  const int j = static_cast<int>(t % SPAN - HALO_LEFT);  // which owner of its span\n";
        ss << "  const int owned = static_cast<int>(static_cast<long long>(PACKETS) - segment * OWN < OWN ? static_cast<long long>(PACKETS) - segment * OWN : OWN);\n";
        ss << "  const int in_group = j % GROUP;\n";
        ss << "  const int members = owned - (j - in_group) < GROUP ? owned - (j - in_group) : GROUP;  // of its group\n";
        ss << "  const int leaders = owned < GROUP ? owned : GROUP;  // owners of the span's first group\n";
        if (out.one_lane_finishes) {
            // A launch of one lane has every term of dW and dBias in one block per channel.
            ss << "  const bool finishes = active_rows <= rows_per_lane;\n";
        }
        ss << "  const unsigned long long sums_at = ((lane * CHANNELS + c) * (TAPS + 1)) * SEGMENTS + segment;  // in scratch\n";
        const auto store = [&](const std::string& indent, const std::string& direct) {
            if (out.one_lane_finishes) {
                ss << indent << "if (finishes) {\n" << indent << "  " << direct << ";\n" << indent << "} else {\n" << indent
                   << "  scratch[sums_at + k * SEGMENTS] = sum;\n" << indent << "}\n";
            } else {
                ss << indent << "scratch[sums_at + k * SEGMENTS] = sum;\n";
            }
        };
        for (long long first = 0; first < sums; first += reduce_width) {
            const long long count = std::min<long long>(reduce_width, sums - first);
            const auto partial = [&](long long slot) { return first + slot < T ? "dw" + std::to_string(first + slot) : std::string("db"); };
            for (long long slot = 0; slot < count; ++slot) ss << "  values[" << slot << "LL * THREADS + t] = " << partial(slot) << ";\n";
            ss << "  __syncthreads();\n";
            ss << "  for (int slot = in_group; slot < " << count << "; slot += members) {\n";
            ss << "    float* const group = values + slot * THREADS + (t - in_group);\n";
            ss << "    float sum = 0.0f;\n";
            ss << "    for (int member = 0; member < members; ++member) sum += group[member];\n";
            ss << "    group[0] = sum;\n";
            ss << "  }\n";
            ss << "  __syncthreads();\n";
            // Owners past the first group have j >= 16, more than any sum of a round: the loop is theirs to skip.
            ss << "  for (int slot = j; slot < " << count << "; slot += leaders) {\n";
            ss << "    const float* const span = values + slot * THREADS + (t - j);\n";
            ss << "    float sum = 0.0f;\n";
            ss << "    for (int first_of_group = 0; first_of_group < owned; first_of_group += GROUP) sum += span[first_of_group];\n";
            ss << "    const int k = " << first << " + slot;  // the tap; TAPS is the bias\n";
            const std::string tap = "dw[c * TAPS + k] = " + encode("sum", spec.filter_gradient_dtype);
            if (bias_gradient && first + count == sums) {
                ss << "    if (k < TAPS) {\n";
                store("      ", tap);
                ss << "    } else {\n";
                store("      ", "dbias[c] = " + encode("sum", spec.bias_gradient_dtype));
                ss << "    }\n";
            } else {
                store("    ", tap);
            }
            ss << "  }\n";
            if (first + reduce_width < sums) ss << "  __syncthreads();\n";
        }
    }
    ss << "}\n";
    out.source = ss.str();

    if (spec.filter_gradient) {
        out.finish_kernel_name = "thor_direct_conv1d_dense_backward_finish";
        out.finish_source = gradientFinishSource(out.finish_kernel_name, f.channels, T, blocks.segments, bias_gradient,
                                                 spec.filter_gradient_dtype, spec.bias_gradient_dtype);
    }
    return out;
}

void validate(const RaggedBackwardSpec& spec) {
    validate(spec.forward);
    if (spec.forward.fold) throw std::invalid_argument("Direct conv1d: the backward kernel is not a fold's.");
    if (!spec.input_gradient && !spec.filter_gradient)
        throw std::invalid_argument("Direct conv1d backward needs the input gradient or the filter gradient.");
    if (!isValueDType(spec.filter_gradient_dtype) || !isValueDType(spec.bias_gradient_dtype))
        throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 gradients.");
    const int bias = spec.forward.epilogue.bias_operand;
    if (bias < -1 || bias >= static_cast<int>(spec.forward.epilogue.channel_operands.size()))
        throw std::invalid_argument("Direct conv1d epilogue bias_operand must name a channel operand or be -1.");
}

uint32_t raggedLanesPerSum(const RaggedBackwardSpec& spec) {
    validate(spec);
    // A wide backward's filter gradient adds every lane in its blocks (RaggedWideFilterGradientSpec).
    if (!spec.filter_gradient || isWide(spec.forward) || spec.forward.taps == Taps::WALK) return 1;
    // Lanes are whole in a block of 256 where their slots divide it.
    const uint64_t slots = laneSlots(spec.forward);
    if (slots > 128 || 256 % slots != 0) return 1;
    return static_cast<uint32_t>(256 / slots);
}

Taps preferredTaps(const RaggedBackwardSpec& spec) {
    const bool fp32 = spec.forward.output_dtype == DataType::FP32, derivative = !spec.forward.epilogue.derivative.empty();
    const uint32_t min_taps = fp32 && derivative ? kWalkBackwardMinTapsFp32 : fp32 || derivative ? kWalkBackwardMinTaps : kWalkBackwardMinTapsNoDerivative;
    if (walkTapsPreferred(spec.forward, min_taps)) return Taps::WALK;
    // Measured (RTX 5090, zip 1827): one x and one dY packet per output beat the gathers wherever both forms exist.
    return windowTapsApply(spec.forward) ? Taps::WINDOW : Taps::GATHER;
}

uint32_t preferredMaxPacketElements(const RaggedBackwardSpec& spec) {
    validate(spec);
    // A wide backward's forward-shaped kernels hand over no sums.
    return largestPacketForSums(spec.forward.max_packet_elements, spec.forward.kernel_width, spec.input_gradient,
                                spec.filter_gradient && !isWide(spec.forward) && spec.forward.taps != Taps::WALK, [&](uint32_t most) {
                                    RaggedBackwardSpec candidate = spec;
                                    candidate.forward.max_packet_elements = most;
                                    return std::pair<uint32_t, uint32_t>(packetElements(candidate.forward), raggedLanesPerSum(candidate));
                                });
}

uint32_t preferredValuesPerStep(const RaggedBackwardSpec& spec) {
    if (spec.forward.taps != Taps::WINDOW) return 1;
    const uint32_t R = spec.forward.kernel_width;
    if (R > 16) return 16;
    if (R > 8) return 8;
    if (spec.input_gradient) return 4;
    return R <= 4 ? 2 : 8;
}

RaggedBackwardSource emitRaggedBackward(const RaggedBackwardSpec& spec) {
    validate(spec);
    if (isWide(spec.forward) || spec.forward.taps == Taps::WALK)
        throw std::invalid_argument("Direct conv1d: past " + std::to_string(kMaxKernelWidth) +
                                    " taps, with the filter by tap, or with walk taps, the backward is planRaggedWideBackward's kernels.");
    const RaggedForwardSpec& f = spec.forward;
    const uint32_t P = packetElements(f);
    const uint32_t R = f.kernel_width;
    const long long D = f.dilation;
    const long long PRE = f.pre_padding;
    const long long AHEAD = D * (R - 1) - PRE;  // values the newest tap of an output is past the output
    const long long channels = static_cast<long long>(f.channels);
    const size_t operands = f.epilogue.channel_operands.size();
    const uint32_t in_bytes = P * elementBytes(f.input_dtype);
    const uint32_t out_bytes = P * elementBytes(f.output_dtype);
    const std::string in_type = storageType(f.input_dtype);
    const std::string out_type = storageType(f.output_dtype);
    const std::string in_packet = packetType(in_bytes, f.input_dtype);
    const std::string out_packet = packetType(out_bytes, f.output_dtype);
    const bool activation = !f.epilogue.derivative.empty();
    const bool bias_gradient = spec.filter_gradient && f.epilogue.bias_operand >= 0;
    const bool x_needed = activation || spec.filter_gradient;  // x gives Z and the dW terms

    RaggedBackwardSource out;
    out.kernel_name = "thor_direct_conv1d_ragged_backward";
    out.packet_elements = P;
    out.packets_per_row = f.channels / P;
    out.lane_slots = laneSlots(f);
    out.lanes_per_sum = raggedLanesPerSum(spec);
    out.scratch_values_per_sum = spec.filter_gradient ? f.channels * static_cast<uint64_t>(R + 1) : 0;
    // Where a block holds several whole lanes, their strands of the same channels add their sums in the block.
    const bool reduce = out.lanes_per_sum > 1;
    const uint32_t sums_per_strand = P * (R + 1);
    out.input_packet_bytes = in_bytes;
    out.output_packet_bytes = out_bytes;
    out.bias_gradient = bias_gradient;
    const uint32_t V = f.values_per_step;
    const uint32_t W = windowSlots(R, V);  // R for V = 1
    out.values_per_step = V;
    out.window_slots = f.taps == Taps::WINDOW ? W : 0;

    std::vector<DataType> dtypes = {f.input_dtype, f.filter_dtype, f.output_dtype};
    dtypes.insert(dtypes.end(), f.epilogue.channel_operands.begin(), f.epilogue.channel_operands.end());
    if (spec.filter_gradient) {
        dtypes.push_back(spec.filter_gradient_dtype);
        if (bias_gradient) dtypes.push_back(spec.bias_gradient_dtype);
    }

    std::ostringstream ss;
    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << in_type << "* x, const " << out_type << "* dy, const " << storageType(f.offsets_dtype)
       << "* offsets, const " << storageType(f.filter_dtype) << "* filter";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(f.epilogue.channel_operands[i]) << "* e" << i;
    ss << ", " << in_type << "* dx, float* scratch, " << storageType(spec.filter_gradient_dtype) << "* dw, "
       << storageType(spec.bias_gradient_dtype)
       << "* dbias, unsigned long long active_values, unsigned int num_rows, unsigned int values_per_lane) {\n";
    ss << "  constexpr long long CHANNELS = " << f.channels << "LL;\n";
    ss << "  constexpr unsigned long long PACKETS_PER_ROW = " << out.packets_per_row << "ULL;\n";
    ss << "  constexpr unsigned long long LANE_SLOTS = " << out.lane_slots << "ULL;\n";
    ss << "  constexpr unsigned int PACKET = " << P << "U;\n";
    ss << "  constexpr unsigned long long TAPS = " << R << "ULL;\n";
    ss << "  constexpr long long PRE = " << PRE << "LL;\n";
    ss << "  constexpr long long AHEAD = " << AHEAD << "LL;\n";
    if (reduce) {
        ss << "  constexpr unsigned int THREADS = 256U;  // a block\n";
        ss << "  constexpr unsigned int LANES_PER_BLOCK = " << out.lanes_per_sum << "U;\n";
        ss << "  constexpr unsigned int SUM_TAPS = " << (R + 1) << "U;  // a channel's sums: its taps and its bias\n";
        ss << "  __shared__ float sums[" << sums_per_strand << "U * THREADS];  // sum i of thread t at i * THREADS + t\n";
    }
    ss << "\n";

    // The strand's lane and channel packet, as in the forward.
    ss << "  const unsigned long long strand = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    ss << "  const unsigned long long lane = strand / LANE_SLOTS;\n";
    ss << "  const unsigned long long slot = strand % LANE_SLOTS;\n";
    if (!reduce && out.lane_slots != out.packets_per_row) ss << "  if (slot >= PACKETS_PER_ROW) return;\n";
    ss << "  const unsigned int c0 = static_cast<unsigned int>(slot) * PACKET;\n";
    ss << "  const long long active = static_cast<long long>(active_values);\n";
    ss << "  const long long t_begin = static_cast<long long>(lane * values_per_lane);\n";
    if (!reduce) ss << "  if (t_begin >= active) return;\n";
    ss << "  const long long t_end = (t_begin + values_per_lane < active) ? (t_begin + values_per_lane) : active;\n\n";
    if (spec.filter_gradient) {
        // The strand's partial sums: its channels' terms over its lane's outputs, in ascending order.
        for (uint32_t j = 0; j < P; ++j) {
            ss << " ";
            for (uint32_t k = 0; k < R; ++k) ss << " float dw" << k << "_" << j << " = 0.0f;";
            ss << " float db_" << j << " = 0.0f;\n";
        }
    }
    if (reduce) {
        // Every thread reaches the barrier at the end: a strand with nothing to do skips the work, with sums of zero.
        ss << "  const bool live = slot < PACKETS_PER_ROW && t_begin < active;\n";
        ss << "  if (live) {\n";
    }

    for (uint32_t j = 0; j < P; ++j) {
        for (uint32_t k = 0; k < R; ++k) {
            ss << "  const float w" << k << "_" << j << " = "
               << decode("filter[static_cast<unsigned long long>(c0 + " + std::to_string(j) + "U) * TAPS + " + std::to_string(k) + "ULL]",
                         f.filter_dtype)
               << ";\n";
        }
    }
    if (activation) {
        for (size_t i = 0; i < operands; ++i) {
            for (uint32_t j = 0; j < P; ++j) {
                ss << "  const float e" << i << "_" << j << " = "
                   << decode("e" + std::to_string(i) + "[c0 + " + std::to_string(j) + "U]", f.epilogue.channel_operands[i]) << ";\n";
            }
        }
    }
    ss << "\n";

    // The row holding t_begin, as in the forward.
    ss << "  unsigned int row = 0U;\n";
    ss << "  unsigned int row_above = num_rows;\n";
    ss << "  while (row_above - row > 1U) {\n";
    ss << "    const unsigned int middle = row + ((row_above - row) >> 1);\n";
    ss << "    if (static_cast<long long>(offsets[middle]) <= t_begin) row = middle; else row_above = middle;\n";
    ss << "  }\n";
    ss << "  long long row_begin = static_cast<long long>(offsets[row]);\n";
    ss << "  long long row_end = static_cast<long long>(offsets[row + 1U]);\n\n";

    ss << "  const " << in_type << "* const x_packet = x + c0;\n";
    ss << "  const " << out_type << "* const dy_packet = dy + c0;\n";
    if (spec.input_gradient) ss << "  " << in_type << "* const dx_packet = dx + c0;\n";

    // Packets `values` values after the value `at` addresses (negative: before). Read only where the row was checked.
    const auto loadPacket = [&](const char* base, const std::string& packet_type, uint32_t packet_bytes, DataType dtype, long long values) {
        const std::string address = std::string(base) + " + (at + (" + std::to_string(values * channels) + "LL))";
        if (packet_bytes == elementBytes(dtype)) return "*(" + address + ")";
        return "*reinterpret_cast<const " + packet_type + "*>(" + address + ")";
    };
    const auto loadX = [&](long long values) { return loadPacket("x_packet", in_packet, in_bytes, f.input_dtype, values); };
    const auto loadDy = [&](long long values) { return loadPacket("dy_packet", out_packet, out_bytes, f.output_dtype, values); };
    const auto decodedX = [&](const std::string& packet, uint32_t j) {
        return decode(packetLane(packet, in_bytes, f.input_dtype, j, /*for_write=*/false), f.input_dtype);
    };
    const auto decodedDy = [&](const std::string& packet, uint32_t j) {
        return decode(packetLane(packet, out_bytes, f.output_dtype, j, /*for_write=*/false), f.output_dtype);
    };
    const auto advanceRow = [&](const std::string& indent, const char* value) {
        ss << indent << "while (" << value << " >= row_end && row + 1U < num_rows) {\n";
        ss << indent << "  ++row;\n";
        ss << indent << "  row_begin = row_end;\n";
        ss << indent << "  row_end = static_cast<long long>(offsets[row + 1U]);\n";
        ss << indent << "}\n";
    };
    // dZ of one output: dY, times the epilogue's derivative at Z where there is one. Z is summed as the forward sums it;
    // tap(k, j) is tap k of packet element j.
    const auto gradientOf = [&](const std::string& indent, const std::string& name, const std::string& dy_packet_name, const auto& tap) {
        for (uint32_t j = 0; j < P; ++j) {
            const std::string suffix = "_" + std::to_string(j);
            if (!activation) {
                ss << indent << name << suffix << " = " << decodedDy(dy_packet_name, j) << ";\n";
                continue;
            }
            const std::string z = "z_" + name + suffix;
            ss << indent << "float " << z << " = w0" << suffix << " * " << tap(0U, j) << ";\n";
            for (uint32_t k = 1; k < R; ++k) ss << indent << z << " = fmaf(w" << k << suffix << ", " << tap(k, j) << ", " << z << ");\n";
            const std::string derivative = derivativeAt(
                ss, indent, f.epilogue, z, [&](size_t i) { return "e" + std::to_string(i) + suffix; }, z);
            ss << indent << name << suffix << " = " << decodedDy(dy_packet_name, j) << " * " << derivative << ";\n";
        }
    };
    // One output's terms of dW and dBias.
    const auto accumulate = [&](const std::string& indent, const std::string& name, const auto& tap) {
        for (uint32_t j = 0; j < P; ++j) {
            const std::string suffix = "_" + std::to_string(j);
            for (uint32_t k = 0; k < R; ++k) {
                ss << indent << "dw" << k << suffix << " = fmaf(" << name << suffix << ", " << tap(k, j) << ", dw" << k << suffix << ");\n";
            }
            ss << indent << "db" << suffix << " += " << name << suffix << ";\n";
        }
    };
    // dX of one value: its taps in ascending order (gradient(k, j) is dZ of the output that read it at tap k), then one
    // packet store at `address`.
    const auto inputGradient = [&](const std::string& indent, const std::string& address, const auto& gradient) {
        for (uint32_t j = 0; j < P; ++j) {
            const std::string suffix = "_" + std::to_string(j);
            ss << indent << "float acc" << suffix << " = w0" << suffix << " * " << gradient(0U, j) << ";\n";
            for (uint32_t k = 1; k < R; ++k) {
                ss << indent << "acc" << suffix << " = fmaf(w" << k << suffix << ", " << gradient(k, j) << ", acc" << suffix << ");\n";
            }
        }
        epilogueAndStore(ss, indent, P, Epilogue::none(), f.input_dtype, address);
    };

    if (f.taps == Taps::GATHER) {
        // Per value t of the lane (an input and an output): the outputs whose dZ it needs are its own (dW, dBias) and
        // those that read input t (dX), output t + PRE - k * dilation at tap k. Each one's Z takes its R taps of x.
        std::vector<long long> outputs, inputs;
        if (spec.filter_gradient) outputs.push_back(0);
        for (uint32_t k = 0; spec.input_gradient && k < R; ++k) outputs.push_back(PRE - static_cast<long long>(k) * D);
        std::sort(outputs.begin(), outputs.end());
        outputs.erase(std::unique(outputs.begin(), outputs.end()), outputs.end());
        for (long long o : outputs) {
            if (!activation && !(spec.filter_gradient && o == 0)) continue;
            for (uint32_t k = 0; k < R; ++k) inputs.push_back(o - PRE + static_cast<long long>(k) * D);
        }
        std::sort(inputs.begin(), inputs.end());
        inputs.erase(std::unique(inputs.begin(), inputs.end()), inputs.end());
        const auto indexOf = [](const std::vector<long long>& values, long long value) {
            return static_cast<size_t>(std::lower_bound(values.begin(), values.end(), value) - values.begin());
        };
        const auto xName = [&](long long relative) { return "x" + std::to_string(indexOf(inputs, relative)); };
        const auto gName = [&](long long relative) { return "g" + std::to_string(indexOf(outputs, relative)); };
        out.input_loads = static_cast<uint32_t>(inputs.size());
        out.gradient_loads = static_cast<uint32_t>(outputs.size());
        const long long first = std::min(inputs.empty() ? outputs.front() : inputs.front(), outputs.front());
        const long long last = std::max(inputs.empty() ? outputs.back() : inputs.back(), outputs.back());

        ss << "  long long at = t_begin * CHANNELS;\n";
        ss << "  for (long long t = t_begin; t < t_end; ++t, at += CHANNELS) {\n";
        advanceRow("    ", "t");
        for (long long relative : inputs) ss << "    " << in_packet << " " << xName(relative) << "{};\n";
        for (long long relative : outputs) ss << "    " << out_packet << " v" << gName(relative) << "{};\n";
        // Values outside the row read as zeros: zero padding for x, and no gradient from an output that does not exist.
        ss << "    if (t + (" << first << "LL) >= row_begin && t + (" << last << "LL) < row_end) {\n";
        for (long long relative : inputs) ss << "      " << xName(relative) << " = " << loadX(relative) << ";\n";
        for (long long relative : outputs) ss << "      v" << gName(relative) << " = " << loadDy(relative) << ";\n";
        ss << "    } else {\n";
        const auto checked = [&](long long relative) {
            return "t + (" + std::to_string(relative) + "LL) >= row_begin && t + (" + std::to_string(relative) + "LL) < row_end";
        };
        for (long long relative : inputs) {
            ss << "      if (" << checked(relative) << ") " << xName(relative) << " = " << loadX(relative) << ";\n";
        }
        for (long long relative : outputs) {
            ss << "      if (" << checked(relative) << ") v" << gName(relative) << " = " << loadDy(relative) << ";\n";
        }
        ss << "    }\n";
        for (long long o : outputs) {
            ss << "   ";
            for (uint32_t j = 0; j < P; ++j) ss << " float " << gName(o) << "_" << j << ";";
            ss << "\n";
            gradientOf("    ", gName(o), "v" + gName(o),
                       [&](uint32_t k, uint32_t j) { return decodedX(xName(o - PRE + static_cast<long long>(k) * D), j); });
        }
        if (spec.input_gradient) {
            ss << "    {\n";
            inputGradient("      ", "dx_packet + at",
                          [&](uint32_t k, uint32_t j) { return gName(PRE - static_cast<long long>(k) * D) + "_" + std::to_string(j); });
            ss << "    }\n";
        }
        if (spec.filter_gradient) {
            accumulate("    ", gName(0), [&](uint32_t k, uint32_t j) { return decodedX(xName(static_cast<long long>(k) * D - PRE), j); });
        }
        ss << "  }\n";
    } else {
        // Two windows of R slots of P values, rotated by unrolling R phases as in the forward: x (in phase f, tap k of
        // output t is slot (f + k) % R) and dZ (dZ of output t - k is slot (f + R - 1 - k) % R). Per output t: one x
        // packet and one dY packet are loaded, Z is computed once, dX of value t - PRE is stored, and the terms of dW
        // and dBias are added if the output is the lane's.
        //
        // The lane owns the values [t_begin, t_end), as inputs (dX) and as outputs (dW, dBias), and takes them a row
        // at a time. dX of a row's values [u, u_end) needs dZ of outputs u - AHEAD ... u_end + PRE - 1 where the row
        // has them: the strand starts up to AHEAD outputs early and runs PRE outputs on, past the lane's end if the
        // row goes on, with zeros past the row's end.
        out.input_loads = x_needed ? 1 : 0;
        out.gradient_loads = 1;
        // With V values per pass both windows have W slots and a pass's base slot moves on by V.
        const auto xSlot = [&](uint32_t index, uint32_t j) { return "s" + std::to_string(index % W) + "_" + std::to_string(j); };
        const auto gSlot = [&](uint32_t index, uint32_t j) { return "g" + std::to_string(index % W) + "_" + std::to_string(j); };
        const auto fillSlot = [&](const std::string& indent, uint32_t index, long long values, const std::string& in_row) {
            ss << indent << "if (" << in_row << ") {\n";
            ss << indent << "  const " << in_packet << " v = " << loadX(values) << ";\n";
            for (uint32_t j = 0; j < P; ++j) ss << indent << "  " << xSlot(index, j) << " = " << decodedX("v", j) << ";\n";
            ss << indent << "} else {\n";
            for (uint32_t j = 0; j < P; ++j) ss << indent << "  " << xSlot(index, j) << " = 0.0f;\n";
            ss << indent << "}\n";
        };
        for (uint32_t index = 0; index < W; ++index) {
            ss << " ";
            for (uint32_t j = 0; x_needed && j < P; ++j) ss << " float " << xSlot(index, j) << " = 0.0f;";
            for (uint32_t j = 0; spec.input_gradient && j < P; ++j) ss << " float " << gSlot(index, j) << " = 0.0f;";
            ss << "\n";
        }
        ss << "  long long u = t_begin;\n";
        ss << "  while (u < t_end) {\n";
        advanceRow("    ", "u");
        ss << "    const long long u_end = row_end < t_end ? row_end : t_end;\n";
        if (spec.input_gradient) {
            ss << "    long long t = u - AHEAD < row_begin ? row_begin : u - AHEAD;\n";
            ss << "    const long long t_last = u_end + PRE;\n";
        } else {
            ss << "    long long t = u;\n";
            ss << "    const long long t_last = u_end;\n";
        }
        ss << "    long long at = t * CHANNELS;\n";
        if (x_needed) {
            // Taps 0 ... R-2 of output t, each checked against the row unless all are inside.
            ss << "    {\n";
            ss << "      const long long p0 = t - PRE;\n";
            ss << "      if (p0 >= row_begin && p0 + " << (R - 2) << "LL < row_end) {\n";
            for (uint32_t k = 0; k + 1 < R; ++k) {
                ss << "        const " << in_packet << " v" << k << " = " << loadX(static_cast<long long>(k) - PRE) << ";\n";
            }
            for (uint32_t k = 0; k + 1 < R; ++k) {
                for (uint32_t j = 0; j < P; ++j) ss << "        " << xSlot(k, j) << " = " << decodedX("v" + std::to_string(k), j) << ";\n";
            }
            ss << "      } else {\n";
            for (uint32_t k = 0; k + 1 < R; ++k) {
                const std::string position = "p0 + " + std::to_string(k) + "LL";
                fillSlot("        ", k, static_cast<long long>(k) - PRE, position + " >= row_begin && " + position + " < row_end");
            }
            ss << "      }\n";
            ss << "    }\n";
        }
        if (spec.input_gradient) {
            // No output before t gives this row's values a gradient the strand has not computed.
            for (uint32_t index = 0; index < W; ++index) {
                ss << "   ";
                for (uint32_t j = 0; j < P; ++j) ss << " " << gSlot(index, j) << " = 0.0f;";
                ss << "\n";
            }
        }
        ss << "    for (;;) {\n";
        for (uint32_t phase = 0; V == 1 && phase < R; ++phase) {
            ss << "      {\n";
            ss << "       ";
            for (uint32_t j = 0; j < P; ++j) ss << " float dz_" << j << " = 0.0f;";
            ss << "\n";
            // Outputs past the row's end do not exist: their dZ stays zero, and the run only finishes the row's dX.
            const std::string indent = spec.input_gradient ? "          " : "        ";
            if (spec.input_gradient) ss << "        if (t < row_end) {\n";
            if (x_needed) fillSlot(indent, phase + R - 1, AHEAD, "t + AHEAD < row_end");
            ss << indent << "const " << out_packet << " vg = " << loadDy(0) << ";\n";
            gradientOf(indent, "dz", "vg", [&](uint32_t k, uint32_t j) { return xSlot(phase + k, j); });
            if (spec.filter_gradient) {
                if (spec.input_gradient) {
                    ss << indent << "if (t >= t_begin && t < t_end) {\n";
                    accumulate(indent + "  ", "dz", [&](uint32_t k, uint32_t j) { return xSlot(phase + k, j); });
                    ss << indent << "}\n";
                } else {
                    accumulate(indent, "dz", [&](uint32_t k, uint32_t j) { return xSlot(phase + k, j); });
                }
            }
            if (spec.input_gradient) {
                ss << "        }\n";
                for (uint32_t j = 0; j < P; ++j) ss << "        " << gSlot(phase + R - 1, j) << " = dz_" << j << ";\n";
                ss << "        if (t - PRE >= u) {\n";
                inputGradient("          ", "dx_packet + (at - PRE * CHANNELS)",
                              [&](uint32_t k, uint32_t j) { return gSlot(phase + 2 * R - 1 - k, j); });
                ss << "        }\n";
            }
            ss << "      }\n";
            ss << "      ++t;\n";
            ss << "      at += CHANNELS;\n";
            ss << "      if (t >= t_last) break;\n";
        }
        // V outputs per pass, t ... t + V - 1. In the pass with base slot b: tap k of output t + v is x slot b + v + k,
        // its newest tap goes to x slot b + R - 1 + v, and its dZ to dZ slot b + R - 1 + v, so dZ of output t + v - k is
        // dZ slot b + R - 1 + v - k.
        for (uint32_t base = 0; V > 1 && base < W; base += V) {
            const auto v_j = [](uint32_t v, uint32_t j) { return std::to_string(v) + "_" + std::to_string(j); };
            const auto output = [](uint32_t v) { return v == 0 ? std::string("t") : "t + " + std::to_string(v) + "LL"; };
            ss << "      {\n";
            // The V newest x packets and the V dY packets, loaded before anything waits for one of them. Past the
            // row's end they stay zero.
            for (uint32_t v = 0; x_needed && v < V; ++v) ss << "        " << in_packet << " n" << v << "{};\n";
            for (uint32_t v = 0; v < V; ++v) ss << "        " << out_packet << " vg" << v << "{};\n";
            ss << "        if (t + " << ((x_needed ? AHEAD : 0) + V - 1) << "LL < row_end) {\n";
            for (uint32_t v = 0; x_needed && v < V; ++v) ss << "          n" << v << " = " << loadX(AHEAD + v) << ";\n";
            for (uint32_t v = 0; v < V; ++v) ss << "          vg" << v << " = " << loadDy(v) << ";\n";
            ss << "        } else {\n";
            for (uint32_t v = 0; x_needed && v < V; ++v) {
                ss << "          if (t + " << (AHEAD + v) << "LL < row_end) n" << v << " = " << loadX(AHEAD + v) << ";\n";
            }
            for (uint32_t v = 0; v < V; ++v) ss << "          if (" << output(v) << " < row_end) vg" << v << " = " << loadDy(v) << ";\n";
            ss << "        }\n";
            const auto decodeNewest = [&] {
                for (uint32_t v = 0; v < V; ++v) {
                    for (uint32_t j = 0; j < P; ++j) {
                        ss << "        " << xSlot(base + R - 1 + v, j) << " = " << decodedX("n" + std::to_string(v), j) << ";\n";
                    }
                }
            };
            // Z of the V outputs side by side, each in ascending taps: taps below R - V are in the window already.
            if (activation) {
                const uint32_t first_new = R > V ? R - V : 0;
                for (uint32_t k = 0; k < R; ++k) {
                    if (k == first_new) decodeNewest();
                    for (uint32_t v = 0; v < V; ++v) {
                        for (uint32_t j = 0; j < P; ++j) {
                            const std::string z = "z" + v_j(v, j);
                            const std::string weight = "w" + std::to_string(k) + "_" + std::to_string(j);
                            if (k == 0) {
                                ss << "        float " << z << " = " << weight << " * " << xSlot(base + v, j) << ";\n";
                            } else {
                                ss << "        " << z << " = fmaf(" << weight << ", " << xSlot(base + v + k, j) << ", " << z << ");\n";
                            }
                        }
                    }
                }
            } else if (x_needed) {
                decodeNewest();
            }
            // dZ: zero for an output past the row's end, which does not exist.
            for (uint32_t v = 0; v < V; ++v) {
                for (uint32_t j = 0; j < P; ++j) {
                    std::string value = decodedDy("vg" + std::to_string(v), j);
                    if (activation) {
                        const std::string z = "z" + v_j(v, j);
                        value += " * " + derivativeAt(ss, "        ", f.epilogue, z,
                                                      [&](size_t i) { return "e" + std::to_string(i) + "_" + std::to_string(j); }, z);
                    }
                    ss << "        const float dz" << v_j(v, j) << " = " << output(v) << " < row_end ? " << value << " : 0.0f;\n";
                }
            }
            // dW and dBias: the outputs that are the lane's, in ascending order.
            for (uint32_t v = 0; spec.filter_gradient && v < V; ++v) {
                std::string owned = output(v) + " < u_end";
                if (spec.input_gradient) owned = output(v) + " >= t_begin && " + owned;
                ss << "        if (" << owned << ") {\n";
                for (uint32_t j = 0; j < P; ++j) {
                    const std::string suffix = "_" + std::to_string(j);
                    for (uint32_t k = 0; k < R; ++k) {
                        ss << "          dw" << k << suffix << " = fmaf(dz" << v_j(v, j) << ", " << xSlot(base + v + k, j) << ", dw" << k << suffix
                           << ");\n";
                    }
                    ss << "          db" << suffix << " += dz" << v_j(v, j) << ";\n";
                }
                ss << "        }\n";
            }
            if (spec.input_gradient) {
                for (uint32_t v = 0; v < V; ++v) {
                    for (uint32_t j = 0; j < P; ++j) ss << "        " << gSlot(base + R - 1 + v, j) << " = dz" << v_j(v, j) << ";\n";
                }
                // dX of values t - PRE ... t + V - 1 - PRE side by side, each in ascending taps; stored where the value
                // is the run's.
                for (uint32_t k = 0; k < R; ++k) {
                    for (uint32_t v = 0; v < V; ++v) {
                        for (uint32_t j = 0; j < P; ++j) {
                            const std::string sum = "a" + v_j(v, j);
                            const std::string weight = "w" + std::to_string(k) + "_" + std::to_string(j);
                            if (k == 0) {
                                ss << "        float " << sum << " = " << weight << " * " << gSlot(base + R - 1 + v, j) << ";\n";
                            } else {
                                ss << "        " << sum << " = fmaf(" << weight << ", " << gSlot(base + R - 1 + v - k, j) << ", " << sum << ");\n";
                            }
                        }
                    }
                }
                for (uint32_t v = 0; v < V; ++v) {
                    std::string stored = output(v) + " - PRE >= u";
                    if (v > 0) stored += " && " + output(v) + " < t_last";
                    ss << "        if (" << stored << ") {\n";
                    for (uint32_t j = 0; j < P; ++j) ss << "          float acc_" << j << " = a" << v_j(v, j) << ";\n";
                    epilogueAndStore(ss, "          ", P, Epilogue::none(), f.input_dtype,
                                     "dx_packet + (at + (" + std::to_string((static_cast<long long>(v) - PRE) * channels) + "LL))");
                    ss << "        }\n";
                }
            }
            ss << "      }\n";
            ss << "      t += " << V << "LL;\n";
            ss << "      at += " << static_cast<long long>(V) * channels << "LL;\n";
            ss << "      if (t >= t_last) break;\n";
        }
        ss << "    }\n";
        ss << "    u = u_end;\n";
        ss << "  }\n";
    }

    if (reduce) {
        ss << "  }\n";  // live
        // The block's lanes hold the same channels at the same slots: every strand hands its sums over in shared
        // memory, and the strands of the block's first lane add the lanes' sums in lane order. One set of sums per
        // block goes to dW and dBias where the launch is one block, else to scratch for the finish.
        for (uint32_t j = 0; j < P; ++j) {
            for (uint32_t k = 0; k <= R; ++k) {
                if (k == R && !bias_gradient) continue;
                ss << "  sums[" << (j * (R + 1) + k) << "U * THREADS + threadIdx.x] = " << (k == R ? "db" : "dw" + std::to_string(k)) << "_" << j
                   << ";\n";
            }
        }
        ss << "  __syncthreads();\n";
        ss << "  if (live && threadIdx.x < LANE_SLOTS) {\n";
        ss << "    const bool one_block = active_values <= static_cast<unsigned long long>(values_per_lane) * LANES_PER_BLOCK;\n";
        ss << "    const unsigned long long sums_at = (static_cast<unsigned long long>(blockIdx.x) * CHANNELS + c0) * (TAPS + 1);  // in scratch\n";
        ss << "    for (unsigned int i = 0U; i < " << sums_per_strand << "U; ++i) {\n";
        ss << "      const unsigned int j = i / SUM_TAPS;\n";
        ss << "      const unsigned int k = i % SUM_TAPS;\n";
        if (!bias_gradient) ss << "      if (k == TAPS) continue;\n";
        ss << "      float sum = sums[i * THREADS + threadIdx.x];\n";
        ss << "      for (unsigned int other = 1U; other < LANES_PER_BLOCK; ++other) sum += sums[i * THREADS + threadIdx.x + other * LANE_SLOTS];\n";
        ss << "      if (!one_block) {\n";
        ss << "        scratch[sums_at + i] = sum;\n";
        ss << "      } else if (k < TAPS) {\n";
        ss << "        dw[static_cast<unsigned long long>(c0 + j) * TAPS + k] = " << encode("sum", spec.filter_gradient_dtype) << ";\n";
        if (bias_gradient) {
            ss << "      } else {\n";
            ss << "        dbias[c0 + j] = " << encode("sum", spec.bias_gradient_dtype) << ";\n";
        }
        ss << "      }\n";
        ss << "    }\n";
        ss << "  }\n";
    } else if (spec.filter_gradient) {
        // A strand's channels are its own: a launch of one lane has all of their terms and stores dW and dBias itself.
        // Otherwise the sums go to scratch, per lane and channel the R taps and the bias, for the finish to add.
        ss << "  if (active_values <= values_per_lane) {\n";
        for (uint32_t j = 0; j < P; ++j) {
            const std::string suffix = "_" + std::to_string(j);
            for (uint32_t k = 0; k < R; ++k) {
                ss << "    dw[static_cast<unsigned long long>(c0 + " << j << "U) * TAPS + " << k << "ULL] = "
                   << encode("dw" + std::to_string(k) + suffix, spec.filter_gradient_dtype) << ";\n";
            }
            if (bias_gradient) ss << "    dbias[c0 + " << j << "U] = " << encode("db" + suffix, spec.bias_gradient_dtype) << ";\n";
        }
        ss << "  } else {\n";
        ss << "    const unsigned long long sums_at = (lane * CHANNELS + c0) * (TAPS + 1);  // in scratch\n";
        for (uint32_t j = 0; j < P; ++j) {
            const std::string suffix = "_" + std::to_string(j);
            for (uint32_t k = 0; k < R; ++k) {
                ss << "    scratch[sums_at + " << (static_cast<uint64_t>(j) * (R + 1) + k) << "ULL] = dw" << k << suffix << ";\n";
            }
            if (bias_gradient) ss << "    scratch[sums_at + " << (static_cast<uint64_t>(j) * (R + 1) + R) << "ULL] = db" << suffix << ";\n";
        }
        ss << "  }\n";
    }
    ss << "}\n";
    out.source = ss.str();

    if (spec.filter_gradient) {
        out.finish_kernel_name = "thor_direct_conv1d_ragged_backward_finish";
        out.finish_source = gradientFinishSource(out.finish_kernel_name, f.channels, R, /*segments=*/1, bias_gradient,
                                                 spec.filter_gradient_dtype, spec.bias_gradient_dtype);
    }
    return out;
}

void validate(const RaggedWideFilterGradientSpec& spec) {
    if (!isValueDType(spec.input_dtype) || !isValueDType(spec.gradient_dtype) || !isValueDType(spec.filter_gradient_dtype) ||
        !isValueDType(spec.bias_gradient_dtype))
        throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 values and gradients.");
    if (spec.offsets_dtype != DataType::UINT32 && spec.offsets_dtype != DataType::UINT64)
        throw std::invalid_argument("Direct conv1d row offsets must be UINT32 or UINT64.");
    if (spec.channels == 0 || spec.channels > (1ULL << 31)) throw std::invalid_argument("Direct conv1d channels must be 1 ... 2^31.");
    if (spec.kernel_width == 0 || spec.kernel_width > kMaxWideKernelWidth)
        throw std::invalid_argument("Direct conv1d: the wide filter gradient takes 1 ... " + std::to_string(kMaxWideKernelWidth) + " taps.");
    if (spec.dilation == 0 || spec.dilation > (1U << 20)) throw std::invalid_argument("Direct conv1d dilation must be 1 ... 2^20.");
    if (spec.pre_padding > static_cast<uint64_t>(spec.dilation) * (spec.kernel_width - 1))
        throw std::invalid_argument("Direct conv1d pre_padding must be at most dilation * (kernel_width - 1).");
    if (spec.values_per_step != 1 && spec.values_per_step != 2 && spec.values_per_step != 4 && spec.values_per_step != 8 &&
        spec.values_per_step != 16)
        throw std::invalid_argument("Direct conv1d values_per_step must be 1, 2, 4, 8 or 16.");
    if (spec.values_per_step != 1 && spec.dilation != 1)
        throw std::invalid_argument("Direct conv1d: the wide filter gradient takes several outputs a pass at dilation 1.");
}

RaggedWideFilterGradientSource emitRaggedWideFilterGradient(const RaggedWideFilterGradientSpec& spec) {
    validate(spec);
    const uint32_t R = spec.kernel_width;
    const uint32_t chunk_taps = kWideGradientTapChunk;
    const long long channels = static_cast<long long>(spec.channels);
    const long long dilation = static_cast<long long>(spec.dilation);
    const uint32_t sums = chunk_taps + (spec.bias_gradient ? 1U : 0U);
    const std::string x_type = storageType(spec.input_dtype);
    const std::string g_type = storageType(spec.gradient_dtype);

    RaggedWideFilterGradientSource out;
    out.kernel_name = "thor_direct_conv1d_ragged_wide_filter_gradient";
    out.chunks = (R + chunk_taps - 1) / chunk_taps;
    out.slots = spec.channels * out.chunks;
    out.values_per_step = spec.values_per_step;

    std::vector<DataType> dtypes = {spec.input_dtype, spec.gradient_dtype, spec.filter_gradient_dtype};
    if (spec.bias_gradient) dtypes.push_back(spec.bias_gradient_dtype);
    std::ostringstream ss;
    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << x_type << "* x, const " << g_type << "* dz, const " << storageType(spec.offsets_dtype)
       << "* offsets, " << storageType(spec.filter_gradient_dtype) << "* dw, " << storageType(spec.bias_gradient_dtype)
       << "* dbias, unsigned long long active_values, unsigned int num_rows, unsigned int values_per_lane, unsigned int lanes) {\n";
    ss << "  constexpr long long CHANNELS = " << channels << "LL;\n";
    ss << "  constexpr unsigned long long TAPS = " << R << "ULL;\n";
    ss << "  constexpr unsigned int CHUNK = " << chunk_taps << "U;  // taps a strand sums\n";
    ss << "  constexpr unsigned long long SLOTS = " << out.slots << "ULL;  // a lane's strands: a chunk of taps of a channel each\n";
    ss << "  constexpr long long PRE = " << spec.pre_padding << "LL;\n";
    ss << "  constexpr long long DILATION = " << dilation << "LL;\n";
    ss << "  constexpr unsigned int THREADS = 256U;  // a block\n";
    ss << "  __shared__ float sums[" << sums << "U * THREADS];  // sum i of thread t at i * THREADS + t\n\n";

    // A block holds every lane of its strands: lane by lane, the same strands at the same places.
    ss << "  const unsigned int slots_per_block = THREADS / lanes;\n";
    ss << "  const unsigned int lane = threadIdx.x / slots_per_block;\n";
    ss << "  const unsigned long long slot = static_cast<unsigned long long>(blockIdx.x) * slots_per_block + threadIdx.x % slots_per_block;\n";
    // Adjacent strands are adjacent channels of one chunk: a warp's loads are contiguous.
    ss << "  const unsigned int chunk = static_cast<unsigned int>(slot / static_cast<unsigned long long>(CHANNELS));\n";
    ss << "  const unsigned long long c = slot % static_cast<unsigned long long>(CHANNELS);\n";
    ss << "  const unsigned int k0 = chunk * CHUNK;  // the chunk's first tap\n";
    ss << "  const long long active = static_cast<long long>(active_values);\n";
    ss << "  const long long t_begin = static_cast<long long>(lane) * static_cast<long long>(values_per_lane);\n";
    ss << "  const long long t_end = (t_begin + values_per_lane < active) ? (t_begin + values_per_lane) : active;\n";
    // Every thread reaches the barrier: a strand with nothing to do hands over sums of zero.
    ss << "  const bool live = slot < SLOTS && t_begin < active;\n";
    ss << " ";
    for (uint32_t i = 0; i < chunk_taps; ++i) ss << " float s" << i << " = 0.0f;";
    ss << "\n";
    if (spec.bias_gradient) ss << "  float db = 0.0f;\n";
    ss << "  if (live) {\n";
    // The row holding t_begin, as in the forward.
    ss << "    unsigned int row = 0U;\n";
    ss << "    unsigned int row_above = num_rows;\n";
    ss << "    while (row_above - row > 1U) {\n";
    ss << "      const unsigned int middle = row + ((row_above - row) >> 1);\n";
    ss << "      if (static_cast<long long>(offsets[middle]) <= t_begin) row = middle; else row_above = middle;\n";
    ss << "    }\n";
    ss << "    long long row_begin = static_cast<long long>(offsets[row]);\n";
    ss << "    long long row_end = static_cast<long long>(offsets[row + 1U]);\n";
    ss << "    const " << x_type << "* const x_c = x + c;\n";
    ss << "    const " << g_type << "* const dz_c = dz + c;\n";
    // Tap k0 of output t is the value `shift` values after t.
    ss << "    const long long shift = static_cast<long long>(k0) * DILATION - PRE;\n";
    ss << "    long long at = t_begin * CHANNELS;       // output t's element of dz_c\n";
    ss << "    long long tap_at = at + shift * CHANNELS;  // its tap k0's element of x_c\n";
    // A lane's outputs for a chunk of `taps` taps. One output's terms: dZ once, the taps of x (zero outside the row),
    // `taps` multiply-adds. With V outputs a pass (dilation 1) the V outputs of one row read taps + V - 1 values of x
    // between them: those loads and V of dZ for taps * V multiply-adds, each tap's sum taking its outputs in ascending
    // order, as one output a pass does. What a row or the lane has left after its passes is one more pass that loads
    // and adds the outputs left alone.
    const uint32_t V = spec.values_per_step;
    const auto walk = [&](const std::string& indent, uint32_t taps) {
        const auto advanceRow = [&](const std::string& in) {
            ss << in << "while (t >= row_end && row + 1U < num_rows) {\n";
            ss << in << "  ++row;\n";
            ss << in << "  row_begin = row_end;\n";
            ss << in << "  row_end = static_cast<long long>(offsets[row + 1U]);\n";
            ss << in << "}\n";
        };
        const auto loadX = [&](uint32_t m) { return "x_c[tap_at + (" + std::to_string(static_cast<long long>(m) * dilation * channels) + "LL)]"; };
        const auto single = [&](const std::string& in) {
            ss << in << "const float g = " << decode("dz_c[at]", spec.gradient_dtype) << ";\n";
            ss << in << "const long long p0 = t + shift;\n";
            for (uint32_t i = 0; i < taps; ++i) ss << in << x_type << " x" << i << "{};\n";
            ss << in << "if (p0 >= row_begin && p0 + " << static_cast<long long>(taps - 1) * dilation << "LL < row_end) {\n";
            for (uint32_t i = 0; i < taps; ++i) ss << in << "  x" << i << " = " << loadX(i) << ";\n";
            ss << in << "} else {\n";
            for (uint32_t i = 0; i < taps; ++i) {
                const std::string position = "p0 + " + std::to_string(static_cast<long long>(i) * dilation) + "LL";
                ss << in << "  if (" << position << " >= row_begin && " << position << " < row_end) x" << i << " = " << loadX(i) << ";\n";
            }
            ss << in << "}\n";
            for (uint32_t i = 0; i < taps; ++i) {
                ss << in << "s" << i << " = fmaf(g, " << decode("x" + std::to_string(i), spec.input_dtype) << ", s" << i << ");\n";
            }
            if (spec.bias_gradient) ss << in << "db += g;\n";
        };
        if (V == 1) {
            ss << indent << "for (long long t = t_begin; t < t_end; ++t, at += CHANNELS, tap_at += CHANNELS) {\n";
            advanceRow(indent + "  ");
            single(indent + "  ");
            ss << indent << "}\n";
            return;
        }
        const uint32_t loads = taps + V - 1;
        const std::string step = std::to_string(static_cast<long long>(V) * channels) + "LL";
        // One pass at output t: all V outputs, or (rest) the `left` < V that the row or the lane has left: their dZ is
        // loaded and their terms added; nothing is read or added for the others.
        const auto pass = [&](const std::string& in, bool rest) {
            for (uint32_t v = 0; v < V; ++v) {
                const std::string load = decode("dz_c[at + (" + std::to_string(static_cast<long long>(v) * channels) + "LL)]", spec.gradient_dtype);
                ss << in << "const float g" << v << " = " << (rest && v > 0 ? "left > " + std::to_string(v) + "LL ? " + load + " : 0.0f" : load) << ";\n";
            }
            ss << in << "const long long p0 = t + shift;\n";
            for (uint32_t m = 0; m < loads; ++m) ss << in << x_type << " x" << m << "{};\n";
            ss << in << "if (p0 >= row_begin && p0 + " << (loads - 1) << "LL < row_end) {\n";
            for (uint32_t m = 0; m < loads; ++m) ss << in << "  x" << m << " = " << loadX(m) << ";\n";
            ss << in << "} else {\n";
            for (uint32_t m = 0; m < loads; ++m) {
                const std::string position = "p0 + " + std::to_string(m) + "LL";
                ss << in << "  if (" << position << " >= row_begin && " << position << " < row_end) x" << m << " = " << loadX(m) << ";\n";
            }
            ss << in << "}\n";
            for (uint32_t m = 0; m < loads; ++m) ss << in << "const float d" << m << " = " << decode("x" + std::to_string(m), spec.input_dtype) << ";\n";
            if (!rest) {
                for (uint32_t i = 0; i < taps; ++i) {
                    for (uint32_t v = 0; v < V; ++v) ss << in << "s" << i << " = fmaf(g" << v << ", d" << (v + i) << ", s" << i << ");\n";
                }
                for (uint32_t v = 0; spec.bias_gradient && v < V; ++v) ss << in << "db += g" << v << ";\n";
                return;
            }
            // Output by output, so that one test covers an output's terms; each tap's sum still takes them ascending.
            for (uint32_t v = 0; v < V; ++v) {
                ss << in << (v == 0 ? std::string("{") : "if (left > " + std::to_string(v) + "LL) {") << "\n";
                for (uint32_t i = 0; i < taps; ++i) ss << in << "  s" << i << " = fmaf(g" << v << ", d" << (v + i) << ", s" << i << ");\n";
                if (spec.bias_gradient) ss << in << "  db += g" << v << ";\n";
                ss << in << "}\n";
            }
        };
        ss << indent << "long long t = t_begin;\n";
        ss << indent << "while (t < t_end) {\n";
        advanceRow(indent + "  ");
        ss << indent << "  const long long run_end = row_end < t_end ? row_end : t_end;\n";
        ss << indent << "  for (; t + " << V << "LL <= run_end; t += " << V << "LL, at += " << step << ", tap_at += " << step << ") {\n";
        pass(indent + "    ", /*rest=*/false);
        ss << indent << "  }\n";
        ss << indent << "  if (t < run_end) {\n";
        ss << indent << "    const long long left = run_end - t;\n";
        pass(indent + "    ", /*rest=*/true);
        ss << indent << "    at += left * CHANNELS;\n";
        ss << indent << "    tap_at += left * CHANNELS;\n";
        ss << indent << "    t = run_end;\n";
        ss << indent << "  }\n";
        ss << indent << "}\n";
    };
    if (R % chunk_taps == 0) {
        walk("    ", chunk_taps);
    } else {
        // The last chunk has the taps left.
        ss << "    if (k0 + CHUNK <= TAPS) {\n";
        walk("      ", chunk_taps);
        ss << "    } else {\n";
        walk("      ", R % chunk_taps);
        ss << "    }\n";
    }
    ss << "  }\n";
    for (uint32_t i = 0; i < chunk_taps; ++i) ss << "  sums[" << i << "U * THREADS + threadIdx.x] = s" << i << ";\n";
    if (spec.bias_gradient) ss << "  sums[" << chunk_taps << "U * THREADS + threadIdx.x] = db;\n";
    ss << "  __syncthreads();\n";
    // The first lane's strands add the lanes' sums, in lane order, and store their taps (and the first chunk's the bias).
    ss << "  if (lane != 0U || slot >= SLOTS || active <= 0) return;\n";
    ss << "  for (unsigned int i = 0U; i < " << sums << "U; ++i) {\n";
    ss << "    if (i < CHUNK ? k0 + i >= TAPS : chunk != 0U) continue;\n";
    ss << "    float sum = sums[i * THREADS + threadIdx.x];\n";
    ss << "    for (unsigned int other = 1U; other < lanes; ++other) sum += sums[i * THREADS + threadIdx.x + other * slots_per_block];\n";
    ss << "    if (i < CHUNK) {\n";
    ss << "      dw[c * TAPS + k0 + i] = " << encode("sum", spec.filter_gradient_dtype) << ";\n";
    ss << "    }";
    if (spec.bias_gradient) ss << " else {\n      dbias[c] = " << encode("sum", spec.bias_gradient_dtype) << ";\n    }";
    ss << "\n  }\n";
    ss << "}\n";
    out.source = ss.str();
    return out;
}

RaggedWalkFilterGradientSource emitRaggedWalkFilterGradient(const RaggedWideFilterGradientSpec& spec) {
    // The passes of a forward on x with dZ as its value operand; no filter is read and nothing stored but the sums.
    RaggedForwardSpec walk;
    walk.taps = Taps::WALK;
    walk.input_dtype = walk.filter_dtype = spec.input_dtype;
    walk.output_dtype = spec.gradient_dtype;
    walk.offsets_dtype = spec.offsets_dtype;
    walk.channels = spec.channels;
    walk.kernel_width = spec.kernel_width;
    walk.dilation = spec.dilation;
    walk.pre_padding = spec.pre_padding;
    walk.values_per_step = spec.values_per_step;
    walk.epilogue.value_operands = {spec.gradient_dtype};
    validate(walk);
    if (!isValueDType(spec.filter_gradient_dtype) || !isValueDType(spec.bias_gradient_dtype))
        throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 gradients.");
    const ChannelsLastForwardSpec shape = walkShape(walk);
    const uint32_t P = packetElements(shape), R = spec.kernel_width, V = spec.values_per_step;

    RaggedWalkFilterGradientSource out;
    out.kernel_name = "thor_direct_conv1d_ragged_walk_filter_gradient";
    out.packet_elements = P;
    out.lane_slots = laneSlots(walk);
    out.values_per_step = V;
    out.scratch_values_per_sum = spec.channels * (R + 1ULL);
    out.finish_kernel_name = "thor_direct_conv1d_ragged_walk_filter_gradient_finish";
    out.finish_source = channelsLastFinishSource(out.finish_kernel_name, spec.channels, R, spec.bias_gradient, spec.filter_gradient_dtype,
                                                 spec.bias_gradient_dtype);
    out.finish_threads = channelsLastFinishThreads(spec.channels, R, spec.bias_gradient);

    std::ostringstream ss;
    const ChannelsLastPasses passes(ss, shape, V);
    const auto sum = [](uint32_t k, uint32_t j) { return "dw" + std::to_string(k) + "_" + std::to_string(j); };
    const std::string in_type = storageType(spec.input_dtype), dz_type = storageType(spec.gradient_dtype);
    std::vector<DataType> dtypes = dtypesOf(shape);
    dtypes.push_back(spec.filter_gradient_dtype);
    dtypes.push_back(spec.bias_gradient_dtype);
    ss << formatIncludes(dtypes) << "\n";
    const auto declareSums = [&]() {
        for (uint32_t j = 0; j < P; ++j) {
            for (uint32_t k = 0; k < R; ++k) ss << "  float " << sum(k, j) << " = 0.0f;\n";
            if (spec.bias_gradient) ss << "  float db_" << j << " = 0.0f;\n";
        }
    };
    // Every output's terms, ascending: dZ of an output past the run is 0 and adds nothing.
    const auto addTerms = [&](const std::string& in) {
        for (uint32_t v = 0; v < V; ++v) {
            for (uint32_t j = 0; j < P; ++j) {
                const std::string z = "z" + std::to_string(v) + "_" + std::to_string(j);
                ss << in << "const float " << z << " = " << passes.valueAt(0, v, j) << ";\n";
                for (uint32_t k = 0; k < R; ++k) {
                    ss << in << sum(k, j) << " = fmaf(" << z << ", " << ChannelsLastPasses::slotName(passes.slotOf(v, k), j) << ", " << sum(k, j) << ");\n";
                }
                if (spec.bias_gradient) ss << in << "db_" << j << " += " << z << ";\n";
            }
        }
    };
    // A strand's channels are its own: a launch of one lane stores dW and dBias, a larger one a set of sums a lane.
    const auto storeSums = [&]() {
        ss << "  if (active <= static_cast<long long>(values_per_lane)) {\n";
        for (uint32_t j = 0; j < P; ++j) {
            const std::string channel = "(c0 + " + std::to_string(j) + "LL)";
            for (uint32_t k = 0; k < R; ++k) {
                ss << "    dw[" << channel << " * TAPS + " << k << "LL] = " << encode(sum(k, j), spec.filter_gradient_dtype) << ";\n";
            }
            if (spec.bias_gradient) ss << "    dbias[" << channel << "] = " << encode("db_" + std::to_string(j), spec.bias_gradient_dtype) << ";\n";
        }
        ss << "  } else {\n";
        ss << "    float* const set = scratch + (static_cast<long long>(lane) * (TAPS + 1LL) * CHANNELS + c0);\n";
        for (uint32_t j = 0; j < P; ++j) {
            for (uint32_t k = 0; k < R; ++k) ss << "    set[" << k << "LL * CHANNELS + " << j << "LL] = " << sum(k, j) << ";\n";
            if (spec.bias_gradient) ss << "    set[TAPS * CHANNELS + " << j << "LL] = db_" << j << ";\n";
        }
        ss << "  }\n";
    };
    emitRaggedWalkKernel(ss, out.kernel_name,
                         "const " + in_type + "* x, const " + dz_type + "* v0, const " + storageType(spec.offsets_dtype) + "* offsets, float* scratch, " +
                             storageType(spec.filter_gradient_dtype) + "* dw, " + storageType(spec.bias_gradient_dtype) + "* dbias",
                         shape, passes, V, out.lane_slots, {raggedRowPointer(in_type, "x", true), raggedRowPointer(dz_type, "v0", true)}, declareSums, addTerms,
                         storeSums);
    out.source = ss.str();
    return out;
}

RaggedWideBackwardPlan planRaggedWideBackward(const RaggedBackwardSpec& spec) {
    validate(spec);
    const RaggedForwardSpec& f = spec.forward;
    const bool walk = f.taps == Taps::WALK;
    if (!isWide(f) && !walk)
        throw std::invalid_argument("Direct conv1d: the wide backward is for filters past " + std::to_string(kMaxKernelWidth) +
                                    " taps, read by tap, or with walk taps.");
    RaggedWideBackwardPlan plan;
    plan.walk = walk;
    plan.preactivation_gradient = !f.epilogue.derivative.empty();
    plan.gradient_dtype = plan.preactivation_gradient ? DataType::FP32 : f.output_dtype;
    plan.input_gradient = spec.input_gradient;
    plan.filter_gradient = spec.filter_gradient;

    RaggedForwardSpec shape = f;
    if (!walk) shape.taps = Taps::GATHER;
    shape.reversed_filter = false;
    shape.values_per_step = preferredValuesPerStep(shape);
    if (plan.preactivation_gradient) {
        // The forward, with dY * derivative(Z) in place of the epilogue's result.
        RaggedForwardSpec& g = plan.preactivation_gradient_spec;
        g = shape;
        g.output_dtype = DataType::FP32;
        Epilogue epilogue;
        epilogue.channel_operands = f.epilogue.channel_operands;
        epilogue.statements = f.epilogue.derivative_statements;
        epilogue.result = "({v0} * " + f.epilogue.derivative + ")";
        epilogue.value_operands = {f.output_dtype};
        g.epilogue = epilogue;
    }
    if (plan.input_gradient) {
        // dX[u] = sum over k of filter[k] * dZ[u + PRE - k * dilation]: the forward on dZ, its taps the filter's
        // reversed, with the zeros before a row that the convolution leaves after it.
        RaggedForwardSpec& g = plan.input_gradient_spec;
        g = shape;
        g.input_dtype = plan.gradient_dtype;
        g.output_dtype = f.input_dtype;
        g.epilogue = Epilogue::none();
        g.reversed_filter = true;
        g.pre_padding = f.dilation * (f.kernel_width - 1) - f.pre_padding;
    }
    if (plan.filter_gradient) {
        RaggedWideFilterGradientSpec& g = plan.filter_gradient_spec;
        g.input_dtype = f.input_dtype;
        g.gradient_dtype = plan.gradient_dtype;
        g.offsets_dtype = f.offsets_dtype;
        g.channels = f.channels;
        g.kernel_width = f.kernel_width;
        g.dilation = f.dilation;
        g.pre_padding = f.pre_padding;
        g.bias_gradient = f.epilogue.bias_operand >= 0;
        g.values_per_step = shape.values_per_step;
        if (walk) {
            // The dense dW's passes: its window, dZ of the pass and its sums within what registers were seen to hold.
            g.values_per_step = f.kernel_width > 16 ? 16 : 8;
            while (g.values_per_step > 1 && 2 * (f.kernel_width + g.values_per_step) > kChannelsLastBackwardSumsHeldLimitAt16WithoutDx) g.values_per_step /= 2;
        }
        g.filter_gradient_dtype = spec.filter_gradient_dtype;
        g.bias_gradient_dtype = spec.bias_gradient_dtype;
    }
    return plan;
}

void validate(const RaggedUnfoldSpec& spec) {
    validate(spec.fold);
    if (!spec.fold.fold) throw std::invalid_argument("Direct conv1d unfold: the forward spec must be a fold.");
    if (!isValueDType(spec.bias_gradient_dtype)) throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 gradients.");
    const Epilogue& epilogue = spec.fold.epilogue;
    if (epilogue.bias_operand < -1 || epilogue.bias_operand >= static_cast<int>(epilogue.channel_operands.size()))
        throw std::invalid_argument("Direct conv1d epilogue bias_operand must name a channel operand or be -1.");
    if (spec.derivative_from != DerivativeFrom::PREACTIVATION && spec.derivative_from != DerivativeFrom::RESULT)
        throw std::invalid_argument("Direct conv1d unfold: unknown derivative source.");
    if (!epilogue.derivative.empty() && spec.derivative_from == DerivativeFrom::RESULT && epilogue.result_derivative.empty())
        throw std::invalid_argument("Direct conv1d unfold: the epilogue's derivative cannot be taken from its result.");
}

uint32_t raggedUnfoldLanesPerSum(const RaggedUnfoldSpec& spec) {
    validate(spec);
    if (!spec.bias_gradient || spec.fold.epilogue.bias_operand < 0) return 1;
    // Lanes are whole in a block of 256 where their slots divide it.
    const uint64_t slots = laneSlots(spec.fold);
    if (slots > 128 || 256 % slots != 0) return 1;
    return static_cast<uint32_t>(256 / slots);
}

RaggedUnfoldSource emitRaggedUnfold(const RaggedUnfoldSpec& spec) {
    validate(spec);
    const RaggedForwardSpec& f = spec.fold;
    const uint32_t P = packetElements(f);
    const uint32_t R = f.kernel_width;
    const long long D = f.dilation;
    const long long PRE = f.pre_padding;
    const long long SPAN = D * (R - 1);
    const long long EDGE = std::max(PRE, SPAN - PRE);  // values from a row's ends within which a tap leaves the row
    const long long channels = static_cast<long long>(f.channels);
    const size_t operands = f.epilogue.channel_operands.size();
    const bool derivative = !f.epilogue.derivative.empty();
    const bool from_result = derivative && spec.derivative_from == DerivativeFrom::RESULT;
    const bool bias_gradient = spec.bias_gradient && f.epilogue.bias_operand >= 0;
    const DataType plane_dtype = f.input_dtype;      // dP
    const DataType gradient_dtype = f.output_dtype;  // dY, and what the derivative is taken at
    const uint32_t plane_bytes = P * elementBytes(plane_dtype);
    const uint32_t gradient_bytes = P * elementBytes(gradient_dtype);
    const std::string plane_type = storageType(plane_dtype);
    const std::string gradient_type = storageType(gradient_dtype);
    const std::string gradient_packet = packetType(gradient_bytes, gradient_dtype);

    RaggedUnfoldSource out;
    out.kernel_name = "thor_direct_conv1d_ragged_unfold";
    out.packet_elements = P;
    out.packets_per_row = f.channels / P;
    out.lane_slots = laneSlots(f);
    out.lanes_per_sum = raggedUnfoldLanesPerSum(spec);
    out.scratch_values_per_sum = bias_gradient ? f.channels : 0;
    out.plane_packet_bytes = plane_bytes;
    out.gradient_packet_bytes = gradient_bytes;
    out.derivative = derivative;
    out.bias_gradient = bias_gradient;
    // Where a block holds several whole lanes, their strands of the same channels add their sums in the block.
    const bool reduce = out.lanes_per_sum > 1;

    std::vector<DataType> dtypes = {plane_dtype, gradient_dtype};
    if (derivative) dtypes.insert(dtypes.end(), f.epilogue.channel_operands.begin(), f.epilogue.channel_operands.end());
    if (bias_gradient) dtypes.push_back(spec.bias_gradient_dtype);

    std::ostringstream ss;
    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(";
    if (derivative) ss << "const " << gradient_type << "* " << (from_result ? "y" : "z") << ", ";
    ss << "const " << gradient_type << "* dy, const " << storageType(f.offsets_dtype) << "* offsets";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(f.epilogue.channel_operands[i]) << "* e" << i;
    ss << ", " << plane_type << "* dp, float* scratch, " << storageType(spec.bias_gradient_dtype)
       << "* dbias, unsigned long long active_values, unsigned int num_rows, unsigned int values_per_lane"
       << (f.tap_chunk ? ", unsigned int first_tap" : "") << ") {\n";
    ss << "  constexpr long long CHANNELS = " << channels << "LL;\n";
    ss << "  constexpr long long PLANES = " << static_cast<long long>(R) * channels << "LL;  // elements of dp a value\n";
    ss << "  constexpr unsigned long long PACKETS_PER_ROW = " << out.packets_per_row << "ULL;\n";
    ss << "  constexpr unsigned long long LANE_SLOTS = " << out.lane_slots << "ULL;\n";
    ss << "  constexpr unsigned int PACKET = " << P << "U;\n";
    if (f.tap_chunk) {
        // The chunk's first tap is the whole filter's tap first_tap: neither PRE nor EDGE is a constant.
        ss << "  const long long PRE = " << PRE << "LL - static_cast<long long>(first_tap) * " << D << "LL;\n";
        ss << "  const long long EDGE = PRE > " << SPAN << "LL - PRE ? PRE : " << SPAN << "LL - PRE;\n";
    } else {
        ss << "  constexpr long long PRE = " << PRE << "LL;\n";
        ss << "  constexpr long long EDGE = " << EDGE << "LL;\n";
    }
    if (reduce) {
        ss << "  constexpr unsigned int THREADS = 256U;  // a block\n";
        ss << "  constexpr unsigned int LANES_PER_BLOCK = " << out.lanes_per_sum << "U;\n";
        ss << "  __shared__ float sums[" << P << "U * THREADS];  // sum j of thread t at j * THREADS + t\n";
    }
    ss << "\n";

    // The strand's lane and channel packet, as in the fold.
    ss << "  const unsigned long long strand = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    ss << "  const unsigned long long lane = strand / LANE_SLOTS;\n";
    ss << "  const unsigned long long slot = strand % LANE_SLOTS;\n";
    ss << "  const unsigned int c0 = static_cast<unsigned int>(slot) * PACKET;\n";
    ss << "  const long long active = static_cast<long long>(active_values);\n";
    ss << "  const long long t_begin = static_cast<long long>(lane * values_per_lane);\n";
    if (!reduce) ss << "  if (t_begin >= active) return;\n";
    ss << "  const long long t_end = (t_begin + values_per_lane < active) ? (t_begin + values_per_lane) : active;\n\n";
    if (bias_gradient) {
        // The strand's partial sums: its channels' dZ over its lane's outputs, in ascending order.
        ss << " ";
        for (uint32_t j = 0; j < P; ++j) ss << " float db_" << j << " = 0.0f;";
        ss << "\n";
    }
    if (reduce) {
        // Every thread reaches the barrier at the end: a strand with nothing to do skips the work, with sums of zero.
        ss << "  const bool live = slot < PACKETS_PER_ROW && t_begin < active;\n";
        ss << "  if (live) {\n";
    }
    if (derivative) {
        for (size_t i = 0; i < operands; ++i) {
            for (uint32_t j = 0; j < P; ++j) {
                ss << "  const float e" << i << "_" << j << " = "
                   << decode("e" + std::to_string(i) + "[c0 + " + std::to_string(j) + "U]", f.epilogue.channel_operands[i]) << ";\n";
            }
        }
    }

    // The row holding t_begin, as in the fold.
    ss << "  unsigned int row = 0U;\n";
    ss << "  unsigned int row_above = num_rows;\n";
    ss << "  while (row_above - row > 1U) {\n";
    ss << "    const unsigned int middle = row + ((row_above - row) >> 1);\n";
    ss << "    if (static_cast<long long>(offsets[middle]) <= t_begin) row = middle; else row_above = middle;\n";
    ss << "  }\n";
    ss << "  long long row_begin = static_cast<long long>(offsets[row]);\n";
    ss << "  long long row_end = static_cast<long long>(offsets[row + 1U]);\n\n";

    const std::string at_name = from_result ? "y" : "z";
    ss << "  const " << gradient_type << "* const dy_packet = dy + c0;\n";
    if (derivative) ss << "  const " << gradient_type << "* const " << at_name << "_packet = " << at_name << " + c0;\n";
    // Planes laid by group, as the fold reads them.
    const long long plane_step = static_cast<long long>(f.fold_group_channels != 0 ? f.fold_group_channels : f.channels);
    if (plane_step != channels) {
        ss << "  " << plane_type << "* const dp_packet = dp + c0 + static_cast<unsigned long long>(c0 / " << plane_step << "U) * "
           << static_cast<unsigned long long>(R - 1) * static_cast<unsigned long long>(plane_step) << "ULL;\n";
    } else {
        ss << "  " << plane_type << "* const dp_packet = dp + c0;\n";
    }
    ss << "  const " << packetType(plane_bytes, plane_dtype) << " zero{};\n";
    // Value t's packets are at element `at` of dy (and z or y) and at element `p_at` of dp, plane 0.
    ss << "  long long at = t_begin * CHANNELS;\n";
    ss << "  long long p_at = t_begin * PLANES;\n";
    // A chunk: plane 0 of the value PRE values before t, where output t's first tap is.
    if (f.tap_chunk) ss << "  long long q_at = (t_begin - PRE) * PLANES;\n";
    const long long tap_stride = D * static_cast<long long>(R) * channels + plane_step;
    // Where output t's tap k is stored, the position of that value, and the output that reads plane k of value t.
    const auto tapPlace = [&](uint32_t k) {
        if (f.tap_chunk) return "dp_packet + (q_at + (" + std::to_string(static_cast<long long>(k) * tap_stride) + "LL))";
        return "dp_packet + (p_at + (" + std::to_string((static_cast<long long>(k) * D - PRE) * R * channels + static_cast<long long>(k) * plane_step) +
               "LL))";
    };
    const auto tapPosition = [&](uint32_t k) {
        if (f.tap_chunk) return "t - PRE + (" + std::to_string(static_cast<long long>(k) * D) + "LL)";
        return "t + (" + std::to_string(static_cast<long long>(k) * D - PRE) + "LL)";
    };
    const auto tapReader = [&](uint32_t k) {
        if (f.tap_chunk) return "t + PRE - (" + std::to_string(static_cast<long long>(k) * D) + "LL)";
        return "t + (" + std::to_string(PRE - static_cast<long long>(k) * D) + "LL)";
    };
    const auto loadPacket = [&](const std::string& pointer) {
        if (gradient_bytes == elementBytes(gradient_dtype)) return "*(" + pointer + " + at)";
        return "*reinterpret_cast<const " + gradient_packet + "*>(" + pointer + " + at)";
    };
    // Plane `tap` of the value `values` after t (negative: before).
    const auto planeAt = [&](long long values, uint32_t tap) {
        return "dp_packet + (p_at + (" + std::to_string(values * R * channels + static_cast<long long>(tap) * plane_step) + "LL))";
    };
    ss << "  for (long long t = t_begin; t < t_end; ++t, at += CHANNELS, p_at += PLANES" << (f.tap_chunk ? ", q_at += PLANES" : "") << ") {\n";
    ss << "    while (t >= row_end && row + 1U < num_rows) {\n";
    ss << "      ++row;\n";
    ss << "      row_begin = row_end;\n";
    ss << "      row_end = static_cast<long long>(offsets[row + 1U]);\n";
    ss << "    }\n";
    // dZ of output t.
    ss << "    const " << gradient_packet << " g = " << loadPacket("dy_packet") << ";\n";
    if (derivative) ss << "    const " << gradient_packet << " a = " << loadPacket(at_name + "_packet") << ";\n";
    for (uint32_t j = 0; j < P; ++j) {
        const std::string suffix = "_" + std::to_string(j);
        const std::string dy_value = decode(packetLane("g", gradient_bytes, gradient_dtype, j, /*for_write=*/false), gradient_dtype);
        if (!derivative) {
            ss << "    const float dz" << suffix << " = " << dy_value << ";\n";
        } else {
            ss << "    const float a" << suffix << " = "
               << decode(packetLane("a", gradient_bytes, gradient_dtype, j, /*for_write=*/false), gradient_dtype) << ";\n";
            const auto operand = [&](size_t i) { return "e" + std::to_string(i) + suffix; };
            std::string factor;
            if (from_result) {
                const auto fill = [&](std::string text) {
                    replaceAll(text, "{y}", "a" + suffix);
                    for (size_t i = 0; i < operands; ++i) replaceAll(text, "{e" + std::to_string(i) + "}", operand(i));
                    replaceAll(text, "{j}", suffix);
                    return text;
                };
                for (const std::string& statement : f.epilogue.result_derivative_statements) ss << "    " << fill(statement) << "\n";
                factor = fill(f.epilogue.result_derivative);
            } else {
                factor = derivativeAt(ss, "    ", f.epilogue, "a" + suffix, operand, std::to_string(j));
            }
            ss << "    const float dz" << suffix << " = " << dy_value << " * " << factor << ";\n";
        }
        if (bias_gradient) ss << "    db" << suffix << " += dz" << suffix << ";\n";
    }
    encodePacket(ss, "    ", P, plane_dtype, "q", [](uint32_t j) { return "dz_" + std::to_string(j); });
    // Inside the row every tap of output t is in the row, and every plane of value t is read by an output of the row:
    // R stores. Near the row's ends each is checked, and the planes of value t that no output reads get zeros.
    ss << "    if (t - EDGE >= row_begin && t + EDGE < row_end) {\n";
    if (R > kMaxKernelWidth) {
        // A wide unfold: the same stores as loops. Tap k's place is TAP_STRIDE elements after tap k - 1's (dilation
        // values on, one plane up); the plane of value t itself that tap k reads is one plane up from tap k - 1's.
        const std::string first_tap = f.tap_chunk ? std::string("q_at") : "p_at - " + std::to_string(PRE * static_cast<long long>(R) * channels) + "LL";
        ss << "      long long tap_at = " << first_tap << ";\n";
        ss << "      for (unsigned int k = 0U; k < " << R << "U; ++k, tap_at += " << tap_stride << "LL) "
           << storeAt("dp_packet + tap_at", plane_bytes, plane_dtype) << "q;\n";
        ss << "    } else {\n";
        ss << "      long long tap_at = " << first_tap << ";\n";
        ss << "      long long position = t - PRE;\n";
        ss << "      for (unsigned int k = 0U; k < " << R << "U; ++k, tap_at += " << tap_stride << "LL, position += " << D << "LL) {\n";
        ss << "        if (position >= row_begin && position < row_end) " << storeAt("dp_packet + tap_at", plane_bytes, plane_dtype) << "q;\n";
        ss << "      }\n";
        ss << "      long long own_at = p_at;\n";
        ss << "      long long reader = t + PRE;\n";
        ss << "      for (unsigned int k = 0U; k < " << R << "U; ++k, own_at += " << plane_step << "LL, reader -= " << D << "LL) {\n";
        ss << "        if (reader < row_begin || reader >= row_end) " << storeAt("dp_packet + own_at", plane_bytes, plane_dtype) << "zero;\n";
        ss << "      }\n";
    } else {
        for (uint32_t k = 0; k < R; ++k) ss << "      " << storeAt(tapPlace(k), plane_bytes, plane_dtype) << "q;\n";
        ss << "    } else {\n";
        for (uint32_t k = 0; k < R; ++k) {
            const std::string position = tapPosition(k);
            ss << "      if (" << position << " >= row_begin && " << position << " < row_end) " << storeAt(tapPlace(k), plane_bytes, plane_dtype)
               << "q;\n";
        }
        for (uint32_t k = 0; k < R; ++k) {
            const std::string reader = tapReader(k);
            ss << "      if (" << reader << " < row_begin || " << reader << " >= row_end) " << storeAt(planeAt(0, k), plane_bytes, plane_dtype)
               << "zero;\n";
        }
    }
    ss << "    }\n";
    ss << "  }\n";

    if (reduce) {
        ss << "  }\n";  // live
        // The block's lanes hold the same channels at the same slots: every strand hands its sums over in shared
        // memory, and the strands of the block's first lane add the lanes' sums in lane order. One set of sums per
        // block goes to dBias where the launch is one block, else to scratch for the finish.
        for (uint32_t j = 0; j < P; ++j) ss << "  sums[" << j << "U * THREADS + threadIdx.x] = db_" << j << ";\n";
        ss << "  __syncthreads();\n";
        ss << "  if (live && threadIdx.x < LANE_SLOTS) {\n";
        ss << "    const bool one_block = active_values <= static_cast<unsigned long long>(values_per_lane) * LANES_PER_BLOCK;\n";
        ss << "    for (unsigned int j = 0U; j < PACKET; ++j) {\n";
        ss << "      float sum = sums[j * THREADS + threadIdx.x];\n";
        ss << "      for (unsigned int other = 1U; other < LANES_PER_BLOCK; ++other) sum += sums[j * THREADS + threadIdx.x + other * LANE_SLOTS];\n";
        ss << "      if (!one_block) {\n";
        ss << "        scratch[static_cast<unsigned long long>(blockIdx.x) * CHANNELS + c0 + j] = sum;\n";
        ss << "      } else {\n";
        ss << "        dbias[c0 + j] = " << encode("sum", spec.bias_gradient_dtype) << ";\n";
        ss << "      }\n";
        ss << "    }\n";
        ss << "  }\n";
    } else if (bias_gradient) {
        // A strand's channels are its own: a launch of one lane has all of their terms and stores dBias itself.
        // Otherwise the sums go to scratch, per lane and channel, for the finish to add.
        ss << "  if (active_values <= values_per_lane) {\n";
        for (uint32_t j = 0; j < P; ++j) {
            ss << "    dbias[c0 + " << j << "U] = " << encode("db_" + std::to_string(j), spec.bias_gradient_dtype) << ";\n";
        }
        ss << "  } else {\n";
        for (uint32_t j = 0; j < P; ++j) ss << "    scratch[lane * CHANNELS + c0 + " << j << "U] = db_" << j << ";\n";
        ss << "  }\n";
    }
    ss << "}\n";
    out.source = ss.str();

    if (bias_gradient) {
        // The backward's finish with no filter taps: a channel's sums are its bias gradient's.
        out.finish_kernel_name = "thor_direct_conv1d_ragged_unfold_finish";
        out.finish_source = gradientFinishSource(out.finish_kernel_name, f.channels, /*R=*/0, /*segments=*/1, /*bias_gradient=*/true,
                                                 DataType::FP32, spec.bias_gradient_dtype);
    }
    return out;
}

void validate(const FilterPlanesSpec& spec) {
    if (!isValueDType(spec.input_dtype) || !isValueDType(spec.output_dtype))
        throw std::invalid_argument("Direct conv1d supports FP16, BF16 and FP32 filters.");
    if (spec.input_channels == 0 || spec.output_channels == 0) throw std::invalid_argument("Direct conv1d needs at least one channel.");
    if (spec.kernel_width == 0 || spec.kernel_width > kMaxFoldKernelWidth)
        throw std::invalid_argument("Direct conv1d kernel_width must be 1 ... " + std::to_string(kMaxFoldKernelWidth) + ".");
    if (spec.input_channels > (1ULL << 40) / spec.kernel_width / spec.output_channels)
        throw std::invalid_argument("Direct conv1d: the filter has too many elements.");
}

FilterPlanesSource emitFilterPlanes(const FilterPlanesSpec& spec) {
    validate(spec);
    FilterPlanesSource out;
    out.kernel_name = spec.to_planes ? "thor_direct_conv1d_filter_to_planes" : "thor_direct_conv1d_filter_from_planes";
    out.elements = spec.input_channels * spec.kernel_width * spec.output_channels;

    std::ostringstream ss;
    ss << formatIncludes({spec.input_dtype, spec.output_dtype}) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << storageType(spec.input_dtype) << "* in, " << storageType(spec.output_dtype)
       << "* out) {\n";
    ss << "  constexpr unsigned long long C_IN = " << spec.input_channels << "ULL;\n";
    ss << "  constexpr unsigned long long C_OUT = " << spec.output_channels << "ULL;\n";
    ss << "  constexpr unsigned long long TAPS = " << spec.kernel_width << "ULL;\n";
    ss << "  const unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n";
    ss << "  if (i >= C_IN * TAPS * C_OUT) return;\n";
    if (spec.to_planes) {
        // Output element i is planes[ci, k * C_OUT + co].
        ss << "  const unsigned long long ci = i / (TAPS * C_OUT);\n";
        ss << "  const unsigned long long k = (i / C_OUT) % TAPS;\n";
        ss << "  const unsigned long long co = i % C_OUT;\n";
        ss << "  const unsigned long long from = (co * C_IN + ci) * TAPS + k;\n";
    } else {
        // Output element i is filter[co, ci, k].
        ss << "  const unsigned long long co = i / (C_IN * TAPS);\n";
        ss << "  const unsigned long long ci = (i / TAPS) % C_IN;\n";
        ss << "  const unsigned long long k = i % TAPS;\n";
        ss << "  const unsigned long long from = (ci * TAPS + k) * C_OUT + co;\n";
    }
    if (spec.input_dtype == spec.output_dtype) {
        ss << "  out[i] = in[from];\n";
    } else {
        ss << "  out[i] = " << encode(decode("in[from]", spec.input_dtype), spec.output_dtype) << ";\n";
    }
    ss << "}\n";
    out.source = ss.str();
    return out;
}

}  // namespace ThorImplementation::DirectConv1d
