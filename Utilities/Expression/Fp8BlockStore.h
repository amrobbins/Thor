#pragma once

// The block-quantizing epilogue (Fp8BlockStoreSource.h), compiled for a device and launched.

#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/Fp8BlockStoreSource.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cstdint>
#include <map>
#include <string>
#include <optional>
#include <vector>

namespace ThorImplementation {

class Fp8BlockStoreKernel {
   public:
    Fp8BlockStoreKernel(const Fp8BlockStore::Spec& spec, int device_num);
    ~Fp8BlockStoreKernel();
    Fp8BlockStoreKernel(const Fp8BlockStoreKernel&) = delete;
    Fp8BlockStoreKernel& operator=(const Fp8BlockStoreKernel&) = delete;

    // What a launch writes. Each is given exactly where the spec has it. A tensor of values is [rows, columns] (or
    // longer); a tensor of scales is UINT8, at least Fp8BlockStore::alongRowsScaleBytes / alongColumnsScaleBytes long
    // for the launch's rows, and every one of those bytes is written.
    struct Outputs {
        Tensor* values = nullptr;
        Tensor* along_rows = nullptr;
        Tensor* along_rows_scales = nullptr;
        Tensor* along_columns = nullptr;
        Tensor* along_columns_scales = nullptr;
    };

    // z [rows, columns] through the epilogue into the outputs. Channel operands are [columns], value operands
    // [rows, columns], in the epilogue's order. rows is the K of the GEMM that reads the tensor stored along columns.
    // Dense tensors: the spec's pitches are the columns.
    void run(const Tensor& z,
             const std::vector<Tensor>& channel_operands,
             const std::vector<Tensor>& value_operands,
             const Outputs& outputs,
             uint64_t rows,
             Stream& stream) const;
    // The same on spans: z and each value operand `rows` rows of the columns at the spec's pitch for it (rowPitch), from
    // an address on 16 bytes; a channel operand a dense row of the columns. A dense tensor is a span of pitch columns.
    // With windows (Spec::windows) z is not read (pass an empty span) and a value operand is rows of the windows' width.
    void runOnSpans(const StridedSpan& z,
                    const std::vector<StridedSpan>& channel_operands,
                    const std::vector<StridedSpan>& value_operands,
                    const Outputs& outputs,
                    uint64_t rows,
                    Stream& stream) const;

    // The elements between a span's rows where it is rows of its last dimension, each dense, at one pitch: its leading
    // axes together walk its rows at that pitch (a dense tensor's is its last dimension; a GLU half's that of the
    // tensor it is half of). Nothing for any other layout.
    [[nodiscard]] static std::optional<uint64_t> rowPitch(const StridedSpan& span);

    // The launch of a kernel with no epilogue operands on addresses, for a caller whose tensors lie in one allocation:
    // each as large as run asks, null exactly where the spec stores nothing.
    struct Addresses {
        const void* z = nullptr;
        void* values = nullptr;
        void* along_rows = nullptr;
        void* along_rows_scales = nullptr;
        void* along_columns = nullptr;
        void* along_columns_scales = nullptr;
    };
    void launch(const Addresses& addresses, uint64_t rows, Stream& stream) const;

    // The kernel as the kernel stitcher joins it (Fp8BlockStore::fusableSource), on `rows` rows of the spec, with its launch:
    // tensors names the tensor of each port (z, e0.., v0.., y, yr, yr_scales, yc, yc_scales; each that the spec has).
    // Throws std::invalid_argument for a spec it does not take (windows, a pitch) or a port without a tensor.
    [[nodiscard]] static FusableKernel fusable(const Fp8BlockStore::Spec& spec, uint64_t rows, const std::map<std::string, std::string>& tensors);

    [[nodiscard]] const Fp8BlockStore::Spec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms; }

   private:
    // arguments: the kernel's, all but the rows, whose place is after them.
    void launchOn(void** arguments, size_t count, uint64_t rows, Stream& stream) const;

    Fp8BlockStore::Spec spec_;
    Fp8BlockStore::Source source_;
    int device_num_;
    DirectConv1dKernel kernel_;
};

}  // namespace ThorImplementation
