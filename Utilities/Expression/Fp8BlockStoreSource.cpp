#include "Utilities/Expression/Fp8BlockStoreSource.h"

#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/RoundingSource.h"
#include "Utilities/Expression/DirectConvSourceText.h"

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

}  // namespace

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
}

uint64_t tiles(const Spec& spec, uint64_t rows) { return (rows + 127) / 128 * 4 * (paddedColumns(spec) / kTile); }

uint64_t gridBlocks(const Spec& spec, uint64_t rows) { return (tiles(spec, rows) + kWarpsPerBlock - 1) / kWarpsPerBlock; }

uint64_t alongRowsScaleBytes(const Spec& spec, uint64_t rows) { return thor::rounding::ue8m0ScaleBytes(rows, spec.columns); }

uint64_t alongColumnsScaleBytes(const Spec& spec, uint64_t rows) { return thor::rounding::ue8m0ScaleBytes(spec.columns, rows); }

Source emit(const Spec& spec) {
    validate(spec);
    const DirectConv1d::Epilogue& epilogue = spec.epilogue;
    const size_t operands = epilogue.channel_operands.size();
    const size_t values = epilogue.value_operands.size();
    const bool rows_store = spec.along_rows.has_value();
    const bool columns_store = spec.along_columns.has_value();
    const thor::rounding::Fp8BlockStoreText yr{"yr", rows_store && spec.along_rows.value() == DataType::FP8_E5M2};
    const thor::rounding::Fp8BlockStoreText yc{"yc", columns_store && spec.along_columns.value() == DataType::FP8_E5M2};

    std::vector<DataType> dtypes = {spec.input_dtype};
    dtypes.insert(dtypes.end(), epilogue.channel_operands.begin(), epilogue.channel_operands.end());
    dtypes.insert(dtypes.end(), epilogue.value_operands.begin(), epilogue.value_operands.end());
    if (spec.values.has_value()) dtypes.push_back(spec.values.value());
    if (rows_store) dtypes.push_back(spec.along_rows.value());
    if (columns_store) dtypes.push_back(spec.along_columns.value());

    Source out;
    out.kernel_name = "thor_fp8_block_store";
    std::ostringstream ss;
    ss << formatIncludes(dtypes) << "\n";
    ss << "extern \"C\" __global__\n";
    ss << "void " << out.kernel_name << "(const " << storageType(spec.input_dtype) << "* z";
    for (size_t i = 0; i < operands; ++i) ss << ", const " << storageType(epilogue.channel_operands[i]) << "* e" << i;
    for (size_t i = 0; i < values; ++i) ss << ", const " << storageType(epilogue.value_operands[i]) << "* v" << i;
    if (spec.values.has_value()) ss << ", " << storageType(spec.values.value()) << "* y";
    if (rows_store) ss << ", " << yr.arguments();
    if (columns_store) ss << ", " << yc.arguments();
    ss << ", unsigned long long rows) {\n";

    ss << "    // A warp a tile of " << kTile << " rows by " << kTile << " columns, a lane a row.\n";
    ss << "    const unsigned int lane = threadIdx.x & " << kTile - 1 << "u;\n";
    ss << "    const unsigned int warp = threadIdx.x >> 5;\n";
    ss << "    const unsigned long long tile = static_cast<unsigned long long>(blockIdx.x) * " << kWarpsPerBlock << "ull + warp;\n";
    ss << "    const unsigned long long tile_row = tile / " << paddedColumns(spec) / kTile << "ull;\n";
    ss << "    const unsigned long long tile_column = tile % " << paddedColumns(spec) / kTile << "ull;\n";
    ss << "    if (tile_row * " << kTile << "ull >= (rows + 127ull) / 128ull * 128ull) return;\n";
    ss << "    const unsigned long long r = tile_row * " << kTile << "ull + lane;\n";
    ss << "    const unsigned long long c0 = tile_column * " << kTile << "ull;\n";
    ss << "    const bool row_in = r < rows;\n";
    ss << "    const unsigned long long at = r * " << spec.columns << "ull + c0;\n";
    for (uint32_t k = 0; k < kTile; ++k) ss << (k % 8 == 0 ? "    float " : "") << "u_" << k << " = 0.0f" << (k % 8 == 7 ? ";\n" : ", ");

    // The lane's row, 16 columns at a time (a row is whole sixteens): loads in 16-byte packets, the epilogue, the values
    // beside. What is outside the matrix stays 0.
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t first = half * 16;
        ss << "    if (row_in && c0 + " << first << "ull < " << spec.columns << "ull) {\n";
        const std::string indent = "        ";
        // name_k (FP32) for the 16 elements from `pointer`, in packets.
        const auto load = [&](const std::string& name, const std::string& pointer, DataType dtype) {
            const uint32_t per = packetElements(dtype);
            const std::string packet_type = packetType(16, dtype);
            for (uint32_t p = 0; p < 16 / per; ++p) {
                const std::string packet = name + "_packet_" + index(first + p * per);
                ss << indent << "const " << packet_type << " " << packet << " = *reinterpret_cast<const " << packet_type << "*>(" << pointer << " + "
                   << first + p * per << ");\n";
                for (uint32_t q = 0; q < per; ++q)
                    ss << indent << "const float " << name << "_" << first + p * per + q << " = "
                       << decode(packetLane(packet, 16, dtype, q, /*for_write=*/false), dtype) << ";\n";
            }
        };
        load("acc", "z + at", spec.input_dtype);
        for (size_t i = 0; i < operands; ++i) load("e" + index(i), "e" + index(i) + " + c0", epilogue.channel_operands[i]);
        for (size_t i = 0; i < values; ++i) load("v" + index(i), "v" + index(i) + " + at", epilogue.value_operands[i]);
        for (uint32_t k = first; k < first + 16; ++k) {
            for (const std::string& statement : epilogue.statements) ss << indent << substitute(statement, k, operands) << "\n";
            ss << indent << "u_" << k << " = " << substitute(epilogue.result, k, operands) << ";\n";
        }
        if (spec.values.has_value()) {
            const DataType dtype = spec.values.value();
            const uint32_t per = packetElements(dtype);
            for (uint32_t p = 0; p < 16 / per; ++p) {
                const uint32_t k0 = first + p * per;
                ss << indent << "{\n";
                encodePacket(ss, indent + "    ", per, dtype, "y_packet", [&](uint32_t q) { return "u_" + index(k0 + q); });
                ss << indent << "    " << storeAt("y + at + " + index(k0), 16, dtype) << "y_packet;\n";
                ss << indent << "}\n";
            }
        }
        ss << "    }\n";
    }

    const auto tileValues = [&](const std::string& prefix) {
        std::vector<std::string> names;
        for (uint32_t k = 0; k < kTile; ++k) names.push_back(prefix + index(k));
        return names;
    };

    if (rows_store) {
        ss << "    // Along rows: the lane's 32 values are a block. Its scale goes to (row, block of columns), in or out of the\n";
        ss << "    // matrix; its bytes where the matrix has them.\n";
        ss << "    {\n";
        ss << yr.scale("sr", tileValues("u_"), "        ");
        ss << "        " << yr.storeScale("sr", "r", "tile_column", index(thor::rounding::ue8m0PaddedBlocks(spec.columns)) + "ull") << "\n";
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t first = half * 16;
            ss << "        if (row_in && c0 + " << first << "ull < " << spec.columns << "ull) {\n";
            ss << "            uint4 bytes;\n";
            static const char* const components[4] = {"x", "y", "z", "w"};
            for (uint32_t q = 0; q < 4; ++q) {
                const uint32_t k = first + q * 4;
                ss << "            bytes." << components[q] << " = "
                   << yr.encodedQuad("u_" + index(k), "u_" + index(k + 1), "u_" + index(k + 2), "u_" + index(k + 3), "sr") << ";\n";
            }
            ss << "            *reinterpret_cast<uint4*>(yr + at + " << first << ") = bytes;\n";
            ss << "        }\n";
        }
        ss << "    }\n";
    }

    if (columns_store) {
        ss << "    // Along columns: the tile through shared memory, 33 floats a row; then the lane is a column.\n";
        ss << "    __shared__ float tiles[" << kWarpsPerBlock * kTile * (kTile + 1) << "];\n";
        ss << "    float* const mine = tiles + warp * " << kTile * (kTile + 1) << "u;\n";
        for (uint32_t k = 0; k < kTile; ++k) ss << "    mine[lane * " << kTile + 1 << "u + " << k << "u] = u_" << k << ";\n";
        ss << "    __syncwarp();\n";
        for (uint32_t i = 0; i < kTile; ++i) ss << "    const float w_" << i << " = mine[" << i * (kTile + 1) << "u + lane];\n";
        ss << "    {\n";
        ss << "        const unsigned long long c = c0 + lane;\n";
        ss << yc.scale("sc", tileValues("w_"), "        ");
        ss << "        " << yc.storeScale("sc", "c", "tile_row", "thor::rounding::ue8m0PaddedBlocks(rows)") << "\n";
        ss << "        if (c < " << spec.columns << "ull) {\n";
        ss << "            const unsigned long long r0 = tile_row * " << kTile << "ull;\n";
        ss << "            const unsigned long long here = r0 < rows ? rows - r0 : 0ull;  // the tile's rows in the matrix\n";
        ss << "            " << yc.storage() << "* const column = yc + r0 * " << spec.columns << "ull + c;\n";
        for (uint32_t i = 0; i < kTile; ++i)
            ss << "            if (" << i << "ull < here) column[" << i << "ull * " << spec.columns << "ull] = " << yc.encoded("w_" + index(i), "sc")
               << ";\n";
        ss << "        }\n";
        ss << "    }\n";
    }
    ss << "}\n";
    out.source = ss.str();
    return out;
}

}  // namespace ThorImplementation::Fp8BlockStore
