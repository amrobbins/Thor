#pragma once

// The store of an FP16 GEMM operand under a tensor-wide scale (Fp16TensorScale.h): z (FP32, BF16 or FP16) times 2^e into
// FP16, saturated at 65504, its amax recorded, and the next write's exponent and the copy's scale (the exponent it was
// stored with) set by the last of its blocks. One pass over z: z read once, the FP16 tensor written once.
//
// The kernel: a fixed grid (the blocks the device holds at once, or fewer for a small tensor) walks z in packets of 8
// elements (16 bytes of the FP16 tensor; 32 of an FP32 z), a packet a thread a step. Each thread keeps the largest magnitude
// it saw (the bits of |z|, so a NaN or an infinity is the largest), the block puts its threads' together in shared memory
// (no shuffles), and thread 0 leaves it in the block's slot of the state. Then one atomic add a block: the last to arrive
// reads every slot, and its thread 0 writes the Record and the copy's scale.
//
//   void thor_fp16_tensor_store(const Z* z, __half* y, unsigned char* state, unsigned int* scale_out,
//                               unsigned long long elements)
//
// z and y are dense, from 16 bytes. Elements past the last whole packet are the first threads' of block 0.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/Fp16TensorScale.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ThorImplementation::Fp16TensorStore {

inline constexpr uint32_t kBlockThreads = 256;
inline constexpr uint32_t kPacket = 8;  // elements a thread a step

struct Spec {
    DataType input_dtype = DataType::FP32;  // z's: FP32, BF16 or FP16

    bool operator==(const Spec&) const = default;
};

struct Source {
    std::string source;
    std::string kernel_name;
};

// Throws std::invalid_argument for a spec the kernel does not run.
void validate(const Spec& spec);
[[nodiscard]] Source emit(const Spec& spec);

}  // namespace ThorImplementation::Fp16TensorStore

namespace ThorImplementation {

class Fp16TensorStoreKernel {
   public:
    Fp16TensorStoreKernel(const Fp16TensorStore::Spec& spec, int device_num);
    ~Fp16TensorStoreKernel();
    Fp16TensorStoreKernel(const Fp16TensorStoreKernel&) = delete;
    Fp16TensorStoreKernel& operator=(const Fp16TensorStoreKernel&) = delete;

    // The blocks of a launch on `elements`, and the bytes of the State buffer a tensor written by this kernel needs: its
    // Record and a slot a block of the largest launch (resident blocks).
    [[nodiscard]] uint64_t gridBlocks(uint64_t elements) const;
    [[nodiscard]] uint64_t stateBytes() const { return Fp16TensorScale::State::bytes(kernel_.resident_blocks); }

    // y (FP16) = z times 2^e, z of the spec's dtype and y's element count; state: UINT8, at least stateBytes(), zeroed
    // before the tensor's first write (Fp16TensorStoreKernel::resetState) and left alone between writes; scale: UINT32,
    // Fp16TensorScale::kScaleElements, the stored copy's (Fp16TensorScale::Scale). Tensors on the kernel's GPU, from 16
    // bytes.
    void run(const Tensor& z, Tensor& y, Tensor& state, Tensor& scale, Stream& stream) const;
    // The write under the exponent of its own amax: the kernel twice, the first pass for the amax (what it stores the second
    // stores again). For a tensor's first write, the one write of frozen or inference weights, and values that do not
    // continue the previous write's (Fp16TensorScale.h). Whatever the state held, the stored values are under this write's
    // exponent, unless its amax is 0 or not finite.
    void runWithOwnScale(const Tensor& z, Tensor& y, Tensor& state, Tensor& scale, Stream& stream) const;
    void launch(const void* z, void* y, void* state, void* scale, uint64_t elements, Stream& stream) const;

    // A tensor not yet written: zero.
    static void resetState(Tensor& state, Stream& stream);

    [[nodiscard]] const Fp16TensorStore::Spec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }

   private:
    Fp16TensorStore::Spec spec_;
    Fp16TensorStore::Source source_;
    int device_num_;
    DirectConv1dKernel kernel_;
};

}  // namespace ThorImplementation
