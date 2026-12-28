#include "Utilities/Expression/Fp8BlockStoreSource.h"

#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/RoundingSource.h"
#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/Expression/KernelStitcher.h"

#include <algorithm>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ThorImplementation::Fp8BlockStore {

using namespace DirectConvText;

namespace {

// Columns to the next multiple of 128: the tiles' columns.
uint64_t paddedColumns(const Spec& spec) { return (spec.columns + 127) / 128 * 128; }

// The elements of dtype a 16-byte packet holds.
uint32_t packetElements(DataType dtype) { return 16U / elementBytes(dtype); }

std::string index(uint32_t k) { return std::to_string(k); }

// The tiles of a block, by rows and by columns. The scales of 4 blocks of K lie side by side, so the block spans 4 of
// them for the tensor it stores: 4 tiles of columns for one along rows (and for both), 4 of rows for one along columns.
struct Region {
    uint32_t rows;
    uint32_t columns;
};
Region regionOf(const Spec& spec) { return spec.along_rows.has_value() ? Region{2, 4} : Region{4, 2}; }

// The kernel block's scales of one tensor, stored by one warp: `scale(group, block)` is the shared array's element for
// outer index outer0 + 32 * group + lane and K's block block0 + block. A lane's scales lie in 16 bytes (Rounding.h,
// ue8m0ScaleOffset), 4 bytes a group.
void storeScales(std::ostringstream& ss,
                 const std::string& scales,
                 const std::string& outer0,
                 const std::string& block0,
                 const std::string& padded_blocks,
                 uint32_t groups,
                 uint32_t blocks,
                 const std::function<std::string(uint32_t, uint32_t)>& scale) {
    ss << "        unsigned char* const at = " << scales << " + thor::rounding::ue8m0ScaleOffset(" << outer0 << " + lane, " << block0 << ", "
       << padded_blocks << ");\n";
    const auto bytes = [&](uint32_t group) {
        std::string word;
        for (uint32_t b = 0; b < blocks; ++b)
            word += (b == 0 ? "" : " | ") + std::string("static_cast<unsigned int>(") + scale(group, b) + ")" + (b == 0 ? "" : " << " + index(8 * b));
        return word;
    };
    if (blocks == 4) {
        ss << "        *reinterpret_cast<unsigned long long*>(at) = static_cast<unsigned long long>(" << bytes(0)
           << ") | static_cast<unsigned long long>(" << bytes(1) << ") << 32;\n";
    } else {
        for (uint32_t group = 0; group < groups; ++group)
            ss << "        *reinterpret_cast<unsigned short*>(at + " << 4 * group << ") = static_cast<unsigned short>(" << bytes(group) << ");\n";
    }
}

}  // namespace

uint64_t zPitch(const Spec& spec) { return spec.z_pitch == 0 ? spec.columns : spec.z_pitch; }

uint64_t operandColumns(const Spec& spec) { return spec.windows.empty() ? spec.columns : spec.windows.front().width; }

uint64_t valueOperandPitch(const Spec& spec, size_t n) {
    return n < spec.value_operand_pitches.size() && spec.value_operand_pitches[n] != 0 ? spec.value_operand_pitches[n] : operandColumns(spec);
}

void validate(const Spec& spec) {
    if (!isValueDType(spec.input_dtype)) throw std::invalid_argument("FP8 block store: z is FP32, FP16 or BF16.");
    if (spec.columns == 0 || spec.columns % 16 != 0)
        throw std::invalid_argument("FP8 block store: the columns are a multiple of 16 (the FP8 GEMMs take no other count).");
    if (spec.columns > (1ULL << 31)) throw std::invalid_argument("FP8 block store: too many columns.");
    if (!spec.along_rows.has_value() && !spec.along_columns.has_value())
        throw std::invalid_argument("FP8 block store: it stores a tensor along rows, along columns, or both.");
    for (const std::optional<DataType>& fp8 : {spec.along_rows, spec.along_columns})
        if (fp8.has_value() && !isFp8DType(fp8.value())) throw std::invalid_argument("FP8 block store: a block-scaled tensor is FP8.");
    if (spec.values.has_value() && !isValueDType(spec.values.value()))
        throw std::invalid_argument("FP8 block store: the values beside are FP32, FP16 or BF16.");
    for (DataType dtype : spec.epilogue.channel_operands)
        if (!isValueDType(dtype)) throw std::invalid_argument("FP8 block store: a channel operand is FP32, FP16 or BF16.");
    for (DataType dtype : spec.epilogue.value_operands)
        if (!isValueDType(dtype)) throw std::invalid_argument("FP8 block store: a value operand is FP32, FP16 or BF16.");
    if (spec.epilogue.value_operands.size() > kMaxValueOperands) throw std::invalid_argument("FP8 block store: too many value operands.");
    if (spec.value_operand_pitches.size() > spec.epilogue.value_operands.size())
        throw std::invalid_argument("FP8 block store: a pitch for a value operand it does not have.");
    const auto requirePitch = [&](uint64_t pitch, DataType dtype) {
        if (pitch < operandColumns(spec) || pitch > (1ULL << 32) || pitch * elementBytes(dtype) % 16 != 0)
            throw std::invalid_argument("FP8 block store: a row pitch is at least the columns and a multiple of 16 bytes.");
    };
    if (!spec.windows.empty()) {
        if (!spec.epilogue.channel_operands.empty() || spec.z_pitch != 0 || !spec.epilogue.statements.empty())
            throw std::invalid_argument("FP8 block store: windows read value operands only, and their own epilogues.");
        if (spec.epilogue.value_operands.empty() || spec.value_operand_pitches.size() != spec.epilogue.value_operands.size())
            throw std::invalid_argument("FP8 block store: windows read value operands, each at a pitch given.");
        uint64_t end = 0;
        for (const Window& window : spec.windows) {
            if (window.width == 0 || window.width % kTile != 0 || window.begin % kTile != 0 || window.begin < end ||
                window.begin + window.width > spec.columns || window.width != spec.windows.front().width || window.result.empty())
                throw std::invalid_argument("FP8 block store: windows of one width, on 32 columns, in order and apart, in the matrix.");
            end = window.begin + window.width;
        }
    } else {
        requirePitch(zPitch(spec), spec.input_dtype);
    }
    for (size_t n = 0; n < spec.epilogue.value_operands.size(); ++n) requirePitch(valueOperandPitch(spec, n), spec.epilogue.value_operands[n]);
}

uint64_t tiles(const Spec& spec, uint64_t rows) { return (rows + 127) / 128 * 4 * (paddedColumns(spec) / kTile); }

uint64_t gridBlocks(const Spec& spec, uint64_t rows) { return (tiles(spec, rows) + kWarpsPerBlock - 1) / kWarpsPerBlock; }

uint64_t alongRowsScaleBytes(const Spec& spec, uint64_t rows) { return thor::rounding::ue8m0ScaleBytes(rows, spec.columns); }

uint64_t alongColumnsScaleBytes(const Spec& spec, uint64_t rows) { return thor::rounding::ue8m0ScaleBytes(spec.columns, rows); }

namespace {

// The kernel's parameters, in order: the standalone function's, and the stitcher's (fusableSource).
std::vector<KernelStitcher::KernelParameter> parametersOf(const Spec& spec) {
    const DirectConv1d::Epilogue& epilogue = spec.epilogue;
    std::vector<KernelStitcher::KernelParameter> parameters;
    if (spec.windows.empty()) parameters.push_back({"const " + storageType(spec.input_dtype) + "*", "z", {}});
    for (size_t i = 0; i < epilogue.channel_operands.size(); ++i)
        parameters.push_back({"const " + storageType(epilogue.channel_operands[i]) + "*", "e" + std::to_string(i), {}});
    for (size_t i = 0; i < epilogue.value_operands.size(); ++i)
        parameters.push_back({"const " + storageType(epilogue.value_operands[i]) + "*", "v" + std::to_string(i), {}});
    if (spec.values.has_value()) parameters.push_back({storageType(spec.values.value()) + "*", "y", {}});
    for (const auto& [copy, name] : {std::pair{spec.along_rows, std::string("yr")}, std::pair{spec.along_columns, std::string("yc")}}) {
        if (!copy.has_value()) continue;
        const thor::rounding::Fp8BlockStoreText text{name, copy.value() == DataType::FP8_E5M2};
        parameters.push_back({text.storage() + "*", name, {}});
        parameters.push_back({"unsigned char*", text.scales(), {}});
    }
    parameters.push_back({"unsigned long long", "rows", {}});
    return parameters;
}

std::string body(const Spec& spec, bool marks);

}  // namespace

Source emit(const Spec& spec) {
    validate(spec);
    const DirectConv1d::Epilogue& epilogue = spec.epilogue;
    std::vector<DataType> dtypes = {spec.input_dtype};
    dtypes.insert(dtypes.end(), epilogue.channel_operands.begin(), epilogue.channel_operands.end());
    dtypes.insert(dtypes.end(), epilogue.value_operands.begin(), epilogue.value_operands.end());
    if (spec.values.has_value()) dtypes.push_back(spec.values.value());
    if (spec.along_rows.has_value()) dtypes.push_back(spec.along_rows.value());
    if (spec.along_columns.has_value()) dtypes.push_back(spec.along_columns.value());
    Source out;
    out.kernel_name = "thor_fp8_block_store";
    std::string parameters;
    for (const KernelStitcher::KernelParameter& parameter : parametersOf(spec)) parameters += (parameters.empty() ? "" : ", ") + parameter.type + " " + parameter.name;
    out.source = formatIncludes(dtypes) + "\nextern \"C\" __global__\nvoid " + out.kernel_name + "(" + parameters + ") {\n" + body(spec, false) + "}\n";
    return out;
}

KernelStitcher::KernelSource fusableSource(const Spec& spec, uint64_t rows) {
    validate(spec);
    if (!spec.windows.empty() || zPitch(spec) != spec.columns)
        throw std::invalid_argument("FP8 block store: a stitched store reads a dense z, not windows or rows at a pitch.");
    for (size_t n = 0; n < spec.epilogue.value_operands.size(); ++n)
        if (valueOperandPitch(spec, n) != spec.columns) throw std::invalid_argument("FP8 block store: a stitched store reads dense value operands.");
    if (rows == 0) throw std::invalid_argument("FP8 block store: a stitched store has rows.");
    const DirectConv1d::Epilogue& epilogue = spec.epilogue;
    const uint32_t P = packetElements(spec.input_dtype);
    const uint64_t elements = rows * spec.columns;
    KernelStitcher::KernelSource source;
    source.label = "fp8_block_store";
    source.channels = spec.columns;
    source.body = body(spec, true);
    source.block_threads = kBlockThreads;
    source.elements_per_slot = P;
    source.parameters = parametersOf(spec);
    // Tuned to its registers and its shared memory: a group with it is timed against its kernels apart.
    source.sensitive = true;
    // What a lane loads or stores at once of each tensor: a packet of P elements, up to 16 bytes.
    const auto packet = [&](DataType dtype) { return std::min(16U, P * elementBytes(dtype)); };
    using KernelStitcher::PortAccess;
    source.inputs.push_back({"z", "", spec.input_dtype, PortAccess::Elementwise, elements, 0, {}, {}});
    for (size_t i = 0; i < epilogue.channel_operands.size(); ++i)
        source.inputs.push_back({"e" + std::to_string(i), "", epilogue.channel_operands[i], PortAccess::Other, spec.columns, packet(epilogue.channel_operands[i]), {}, {}});
    for (size_t i = 0; i < epilogue.value_operands.size(); ++i)
        source.inputs.push_back({"v" + std::to_string(i), "", epilogue.value_operands[i], PortAccess::Other, elements, packet(epilogue.value_operands[i]), {}, {}});
    if (spec.values.has_value()) source.outputs.push_back({"y", "", spec.values.value(), PortAccess::Other, elements, packet(spec.values.value()), {}, {}});
    // A lane's bytes of a copy are P at once; a warp's scales 8 at once (2 where a kernel block has two blocks of K).
    if (spec.along_rows.has_value()) {
        source.outputs.push_back({"yr", "", spec.along_rows.value(), PortAccess::Other, elements, P, {}, {}});
        source.outputs.push_back({"yr_scales", "", DataType::UINT8, PortAccess::Other, alongRowsScaleBytes(spec, rows), 8, {}, {}});
    }
    if (spec.along_columns.has_value()) {
        source.outputs.push_back({"yc", "", spec.along_columns.value(), PortAccess::Other, elements, P, {}, {}});
        source.outputs.push_back({"yc_scales", "", DataType::UINT8, PortAccess::Other, alongColumnsScaleBytes(spec, rows), 8, {}, {}});
    }
    source.scalars.push_back({"unsigned long long", "rows"});
    return source;
}

namespace {

// The function's body. marks: z is loaded at a stitcher's load mark (KernelStitcher::Marks), a step's slot of P columns
// of one row, so that a kernel that makes z runs there; its channels are the columns, set up once a lane.
// Value k of a lane is its row of step k / P, its column k % P.
std::string body(const Spec& spec, bool marks) {
    const DirectConv1d::Epilogue& epilogue = spec.epilogue;
    const size_t operands = epilogue.channel_operands.size();
    const size_t values = epilogue.value_operands.size();
    const bool rows_store = spec.along_rows.has_value();
    const bool columns_store = spec.along_columns.has_value();
    const thor::rounding::Fp8BlockStoreText yr{"yr", rows_store && spec.along_rows.value() == DataType::FP8_E5M2};
    const thor::rounding::Fp8BlockStoreText yc{"yc", columns_store && spec.along_columns.value() == DataType::FP8_E5M2};
    const Region region = regionOf(spec);
    const uint32_t P = packetElements(spec.input_dtype);  // columns a lane holds: 16 bytes of z
    const uint32_t lanes_a_row = kTile / P;
    const uint32_t rows_a_step = P;        // kTile / lanes_a_row
    const uint32_t steps = lanes_a_row;    // kTile / rows_a_step
    // Shared memory a warp, in floats. A row block's parts: step i's of lane L at i * 33 + L. A column block's parts:
    // column q's of lane L at q * (32 + lanes a row) + L. Then what each block's values are multiplied by: the tile's
    // rows', and its columns'. Each layout puts a warp's writes and its owners' reads in a bank a lane.
    const uint32_t row_parts = steps * (kTile + 1);
    const uint32_t column_stride = kTile + lanes_a_row;
    const uint32_t column_parts = P * column_stride;

    const bool windowed = !spec.windows.empty();
    std::ostringstream ss;
    ss << "    // A warp a tile of " << kTile << " rows by " << kTile << " columns; " << lanes_a_row << " lanes a row, " << P
       << " columns each; " << rows_a_step << " rows a step, " << steps << " steps.\n";
    ss << "    const unsigned int lane = threadIdx.x & " << kTile - 1 << "u;\n";
    ss << "    const unsigned int warp = threadIdx.x >> 5;\n";
    ss << "    const unsigned long long block_row = blockIdx.x / " << paddedColumns(spec) / kTile / region.columns << "ull * " << region.rows
       << "ull;  // the block's first tile: it is " << region.rows << " tiles of rows by " << region.columns << " of columns\n";
    ss << "    const unsigned long long block_column = blockIdx.x % " << paddedColumns(spec) / kTile / region.columns << "ull * " << region.columns
       << "ull;\n";
    ss << "    const unsigned long long tile_row = block_row + warp / " << region.columns << "u;\n";
    ss << "    const unsigned long long tile_column = block_column + warp % " << region.columns << "u;\n";
    ss << "    if (block_row * " << kTile << "ull >= (rows + 127ull) / 128ull * 128ull) return;\n";
    ss << "    const unsigned int g = lane % " << lanes_a_row << "u;  // which of a row's lanes\n";
    ss << "    const unsigned int p = lane / " << lanes_a_row << "u;  // which of a step's rows\n";
    ss << "    const unsigned long long r0 = tile_row * " << kTile << "ull;\n";
    ss << "    const unsigned long long c0 = tile_column * " << kTile << "ull;\n";
    ss << "    const unsigned long long c = c0 + g * " << P << "u;  // the lane's first column\n";
    ss << "    const bool column_in = c < " << spec.columns << "ull;\n";
    ss << "    const unsigned long long first = (r0 + p) * " << spec.columns << "ull + c;  // its elements of its first row\n";
    const uint64_t step_elements = static_cast<uint64_t>(rows_a_step) * spec.columns;
    // An input whose rows are `pitch` apart (rows of a wider tensor) is read from its own first element; a dense one
    // (pitch: the columns) from `first`. Step i's element for it.
    const auto inputAt = [&](const std::string& name, uint64_t pitch, uint32_t i) {
        if (pitch == spec.columns) return "first + " + std::to_string(i * step_elements) + "ull";
        return name + "_first + " + std::to_string(static_cast<uint64_t>(i) * rows_a_step * pitch) + "ull";
    };
    if (!windowed && zPitch(spec) != spec.columns)
        ss << "    const unsigned long long z_first = (r0 + p) * " << zPitch(spec) << "ull + c;  // z's rows are " << zPitch(spec)
           << " apart\n";
    for (size_t n = 0; n < values && !windowed; ++n)
        if (valueOperandPitch(spec, n) != spec.columns)
            ss << "    const unsigned long long v" << n << "_first = (r0 + p) * " << valueOperandPitch(spec, n) << "ull + c;  // v" << n
               << "'s rows are " << valueOperandPitch(spec, n) << " apart\n";
    for (uint32_t i = 0; i < steps; ++i)
        ss << "    const bool row_in_" << i << " = column_in && r0 + p + " << i * rows_a_step << "ull < rows;\n";
    for (uint32_t k = 0; k < kTile; ++k) ss << (k % 8 == 0 ? "    float " : "") << "u_" << k << " = 0.0f" << (k % 8 == 7 ? ";\n" : ", ");

    // P FP32 values named by `name` (name(q) for q < P) from P elements of dtype at `pointer`: packets of 16 bytes, or
    // of 8 where P elements are no more.
    const auto load = [&](const std::string& indent, const std::function<std::string(uint32_t)>& name, const std::string& tag,
                          const std::string& pointer, DataType dtype) {
        const uint32_t packet_bytes = std::min(16U, P * elementBytes(dtype));
        const uint32_t per = packet_bytes / elementBytes(dtype);
        const std::string packet_type = packetType(packet_bytes, dtype);
        for (uint32_t first_element = 0; first_element < P; first_element += per) {
            const std::string packet = tag + "_packet_" + index(first_element);
            ss << indent << "const " << packet_type << " " << packet << " = *reinterpret_cast<const " << packet_type << "*>(" << pointer << " + "
               << first_element << ");\n";
            for (uint32_t q = 0; q < per; ++q)
                ss << indent << "const float " << name(first_element + q) << " = "
                   << decode(packetLane(packet, packet_bytes, dtype, q, /*for_write=*/false), dtype) << ";\n";
        }
    };

    ss << "    if (column_in) {\n";
    if (marks) ss << "        " << KernelStitcher::Marks::setup("c");
    // A channel operand's P values are the lane's for every row.
    for (size_t n = 0; n < operands; ++n)
        load("        ", [&](uint32_t q) { return "e" + index(n) + "_column_" + index(q); }, "e" + index(n), "e" + index(n) + " + c",
             epilogue.channel_operands[n]);
    // A window's operands, those its epilogue reads.
    const auto readsOperand = [](const Window& window, size_t n) {
        const std::string token = "{v" + std::to_string(n) + "}";
        if (window.result.find(token) != std::string::npos) return true;
        for (const std::string& statement : window.statements)
            if (statement.find(token) != std::string::npos) return true;
        return false;
    };
    for (uint32_t i = 0; i < steps; ++i) {
        ss << "        if (row_in_" << i << ") {\n";
        const std::string indent = "            ";
        const std::string at = "first + " + std::to_string(i * step_elements) + "ull";
        if (windowed) {
            // The tile's window: one branch a warp. The lane's column in it, lc, reads each operand at its pitch.
            for (size_t w = 0; w < spec.windows.size(); ++w) {
                const Window& window = spec.windows[w];
                ss << indent << (w == 0 ? "if" : "} else if") << " (c0 >= " << window.begin << "ull && c0 < " << window.begin + window.width
                   << "ull) {  // columns " << window.begin << " to " << window.begin + window.width << "\n";
                const std::string inner = indent + "    ";
                ss << inner << "const unsigned long long lc = c - " << window.begin << "ull;\n";
                for (size_t n = 0; n < values; ++n) {
                    if (!readsOperand(window, n)) continue;
                    const std::string pointer = "v" + index(n) + " + (r0 + p + " + std::to_string(static_cast<uint64_t>(i) * rows_a_step) + "ull) * " +
                                                std::to_string(valueOperandPitch(spec, n)) + "ull + lc";
                    load(inner, [&](uint32_t q) { return "v" + index(n) + "_" + index(i * P + q); }, "v" + index(n) + "_" + index(i), pointer,
                         epilogue.value_operands[n]);
                }
                for (uint32_t q = 0; q < P; ++q) {
                    const uint32_t k = i * P + q;
                    for (const std::string& statement : window.statements) ss << inner << substitute(statement, k, 0) << "\n";
                    ss << inner << "u_" << k << " = " << substitute(window.result, k, 0) << ";\n";
                }
            }
            ss << indent << "}\n";
        } else {
            if (marks) {
                std::vector<std::string> acc;
                for (uint32_t q = 0; q < P; ++q) acc.push_back("acc_" + index(i * P + q));
                for (const std::string& name : acc) ss << indent << "float " << name << ";\n";
                ss << indent << KernelStitcher::Marks::load("z", i, at, acc);
            } else {
                load(indent, [&](uint32_t q) { return "acc_" + index(i * P + q); }, "acc_" + index(i), "z + " + inputAt("z", zPitch(spec), i),
                     spec.input_dtype);
            }
            for (size_t n = 0; n < values; ++n)
                load(indent, [&](uint32_t q) { return "v" + index(n) + "_" + index(i * P + q); }, "v" + index(n) + "_" + index(i),
                     "v" + index(n) + " + " + inputAt("v" + index(n), valueOperandPitch(spec, n), i), epilogue.value_operands[n]);
            for (uint32_t q = 0; q < P; ++q) {
                const uint32_t k = i * P + q;
                for (size_t n = 0; n < operands; ++n)
                    ss << indent << "const float e" << n << "_" << k << " = e" << n << "_column_" << q << ";\n";
                for (const std::string& statement : epilogue.statements) ss << indent << substitute(statement, k, operands) << "\n";
                ss << indent << "u_" << k << " = " << substitute(epilogue.result, k, operands) << ";\n";
            }
        }
        if (spec.values.has_value()) {
            const DataType dtype = spec.values.value();
            const uint32_t packet_bytes = std::min(16U, P * elementBytes(dtype));
            const uint32_t per = packet_bytes / elementBytes(dtype);
            for (uint32_t first_element = 0; first_element < P; first_element += per) {
                ss << indent << "{\n";
                encodePacket(ss, indent + "    ", per, dtype, "y_packet", [&](uint32_t q) { return "u_" + index(i * P + first_element + q); });
                ss << indent << "    " << storeAt("y + " + at + " + " + index(first_element), packet_bytes, dtype) << "y_packet;\n";
                ss << indent << "}\n";
            }
        }
        ss << "        }\n";
    }
    ss << "    }\n";

    // The amax of the lane's part of each block, to shared memory.
    if (rows_store) {
        ss << "    __shared__ float row_parts[" << kWarpsPerBlock * row_parts << "];\n";
        ss << "    __shared__ float row_reciprocals[" << kWarpsPerBlock * kTile << "];\n";
        ss << "    float* const rp = row_parts + warp * " << row_parts << "u;\n";
        ss << "    float* const rr = row_reciprocals + warp * " << kTile << "u;\n";
        ss << "    __shared__ unsigned char row_scales[" << kBlockThreads << "];\n";
        for (uint32_t i = 0; i < steps; ++i) {
            std::vector<std::string> part;
            for (uint32_t q = 0; q < P; ++q) part.push_back("u_" + index(i * P + q));
            ss << yr.amax("row_part_" + index(i), part, "    ");
            ss << "    rp[" << i * (kTile + 1) << "u + lane] = row_part_" << i << ";\n";
        }
    }
    if (columns_store) {
        ss << "    __shared__ float column_parts[" << kWarpsPerBlock * column_parts << "];\n";
        ss << "    __shared__ float column_reciprocals[" << kWarpsPerBlock * kTile << "];\n";
        ss << "    float* const cp = column_parts + warp * " << column_parts << "u;\n";
        ss << "    float* const cr = column_reciprocals + warp * " << kTile << "u;\n";
        ss << "    __shared__ unsigned char column_scales[" << kBlockThreads << "];\n";
        for (uint32_t q = 0; q < P; ++q) {
            std::vector<std::string> part;
            for (uint32_t i = 0; i < steps; ++i) part.push_back("u_" + index(i * P + q));
            ss << yc.amax("column_part_" + index(q), part, "    ");
            ss << "    cp[" << q * column_stride << "u + lane] = column_part_" << q << ";\n";
        }
    }
    ss << "    __syncwarp();\n";

    // Lane L owns the tile's row L and its column L: each block's parts together, its scale left for the kernel block's
    // store of them, in or out of the matrix, and what its values are multiplied by for the lanes that hold them.
    ss << "    {\n";
    ss << "        const unsigned int high = lane / " << P << "u, low = lane % " << P << "u;\n";
    if (rows_store) {
        // Row L is step L / (rows a step)'s, of the lanes whose p is L % (rows a step).
        std::vector<std::string> parts;
        for (uint32_t other = 0; other < lanes_a_row; ++other)
            parts.push_back("rp[high * " + index(kTile + 1) + "u + low * " + index(lanes_a_row) + "u + " + index(other) + "u]");
        ss << yr.amax("row_amax", parts, "        ");
        ss << yr.scaleOf("sr", "row_amax", "        ");
        ss << "        row_scales[threadIdx.x] = sr;\n";
        ss << "        rr[lane] = " << yr.reciprocal("sr") << ";\n";
    }
    if (columns_store) {
        // Column L is column L % P of the lanes whose g is L / P.
        std::vector<std::string> parts;
        for (uint32_t other = 0; other < rows_a_step; ++other)
            parts.push_back("cp[low * " + index(column_stride) + "u + " + index(other * lanes_a_row) + "u + high]");
        ss << yc.amax("column_amax", parts, "        ");
        ss << yc.scaleOf("sc", "column_amax", "        ");
        ss << "        column_scales[threadIdx.x] = sc;\n";
        ss << "        cr[lane] = " << yc.reciprocal("sc") << ";\n";
    }
    ss << "    }\n";
    ss << "    __syncwarp();\n";

    // The lane's bytes of each tensor: P a step, under its row's scale along rows, each under its column's along columns.
    if (rows_store)
        for (uint32_t i = 0; i < steps; ++i) ss << "    const float row_reciprocal_" << i << " = rr[" << i * rows_a_step << "u + p];\n";
    if (columns_store)
        for (uint32_t q = 0; q < P; ++q) ss << "    const float column_reciprocal_" << q << " = cr[g * " << P << "u + " << q << "u];\n";
    const auto storeBytes = [&](const thor::rounding::Fp8BlockStoreText& text, uint32_t i, const std::function<std::string(uint32_t)>& reciprocal) {
        const auto quad = [&](uint32_t q0) {
            const auto scaled = [&](uint32_t q) { return "u_" + index(i * P + q) + " * " + reciprocal(q); };
            return text.encodedQuad(scaled(q0), scaled(q0 + 1), scaled(q0 + 2), scaled(q0 + 3));
        };
        const std::string at = text.tensor + " + first + " + std::to_string(i * step_elements) + "ull";
        if (P == 4) {
            ss << "        *reinterpret_cast<unsigned int*>(" << at << ") = " << quad(0) << ";\n";
        } else {
            ss << "        *reinterpret_cast<unsigned long long*>(" << at << ") = static_cast<unsigned long long>(" << quad(0)
               << ") | static_cast<unsigned long long>(" << quad(4) << ") << 32;\n";
        }
    };
    for (uint32_t i = 0; i < steps; ++i) {
        ss << "    if (row_in_" << i << ") {\n";
        if (rows_store) storeBytes(yr, i, [&](uint32_t) { return "row_reciprocal_" + index(i); });
        if (columns_store) storeBytes(yc, i, [&](uint32_t q) { return "column_reciprocal_" + index(q); });
        ss << "    }\n";
    }

    // The kernel block's scales, by the lanes of one warp a tensor.
    ss << "    __syncthreads();\n";
    const auto tileOf = [&](uint32_t row, uint32_t column) { return index((row * region.columns + column) * kTile) + "u + lane"; };
    if (rows_store) {
        ss << "    if (warp == 0u) {\n";
        storeScales(ss, yr.scales(), "block_row * " + index(kTile) + "ull", "block_column",
                    std::to_string(thor::rounding::ue8m0PaddedBlocks(spec.columns)) + "ull", region.rows, region.columns,
                    [&](uint32_t group, uint32_t block) { return "row_scales[" + tileOf(group, block) + "]"; });
        ss << "    }\n";
    }
    if (columns_store) {
        ss << "    if (warp == 1u) {\n";
        storeScales(ss, yc.scales(), "block_column * " + index(kTile) + "ull", "block_row", "thor::rounding::ue8m0PaddedBlocks(rows)", region.columns,
                    region.rows, [&](uint32_t group, uint32_t block) { return "column_scales[" + tileOf(block, group) + "]"; });
        ss << "    }\n";
    }
    return ss.str();
}

}  // namespace

}  // namespace ThorImplementation::Fp8BlockStore
