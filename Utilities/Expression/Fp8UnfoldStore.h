#pragma once

// The unfold that writes FP8 blocks (Fp8UnfoldStoreSource.h), compiled for a device and launched. A convolution's FP8
// passes run it (Fp8Convolution.h); by itself it is measured by thor_conv_block_benchmark --engines (engine unfold_fp8).

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/Fp8UnfoldStoreSource.h"

#include <cstdint>

namespace ThorImplementation {

class Fp8UnfoldStoreKernel {
   public:
    Fp8UnfoldStoreKernel(const Fp8UnfoldStore::Spec& spec, int device_num);
    ~Fp8UnfoldStoreKernel();
    Fp8UnfoldStoreKernel(const Fp8UnfoldStoreKernel&) = delete;
    Fp8UnfoldStoreKernel& operator=(const Fp8UnfoldStoreKernel&) = delete;

    // What a launch writes, each given exactly where the spec has it: a tensor of its rows by its columns, and its
    // scales, UINT8, at least Fp8UnfoldStore::along...ScaleBytes long. Every one of those bytes is written.
    struct Outputs {
        Tensor* along_rows = nullptr;
        Tensor* along_rows_scales = nullptr;
        Tensor* along_columns = nullptr;
        Tensor* along_columns_scales = nullptr;
    };

    // x is [images, H, W, C]; scratch is UINT8, at least Fp8UnfoldStore::scratchBytes long, and holds nothing afterwards
    // that anyone needs. Two launches: the values, then the scales. For a benchmark, either by itself.
    enum class Launches { BOTH, VALUES, SCALES };
    void run(const Tensor& x, const Outputs& outputs, Tensor& scratch, uint64_t images, Stream& stream, Launches launches = Launches::BOTH) const;

    // The same launches on addresses, for a caller whose tensors lie in one allocation: each as large as run asks, null
    // exactly where the spec stores nothing. Nothing is checked but the launch's size.
    struct Addresses {
        const void* x = nullptr;
        void* along_rows = nullptr;
        void* along_rows_scales = nullptr;
        void* along_columns = nullptr;
        void* along_columns_scales = nullptr;
        void* scratch = nullptr;
    };
    void launch(const Addresses& addresses, uint64_t images, Stream& stream, Launches launches = Launches::BOTH) const;

    [[nodiscard]] const Fp8UnfoldStore::Spec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }

   private:
    Fp8UnfoldStore::Spec spec_;
    Fp8UnfoldStore::Source source_;
    int device_num_;
    DirectConv1dKernel kernel_;
    DirectConv1dKernel scales_kernel_;
};

}  // namespace ThorImplementation
