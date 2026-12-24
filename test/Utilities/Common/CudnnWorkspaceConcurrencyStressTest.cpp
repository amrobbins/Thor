#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"

#include "cuda_fp16.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

using namespace ThorImplementation;
using namespace std;

namespace {

constexpr int GPU_NUM = 0;
constexpr size_t BRANCH_COUNT = 4;
constexpr int STRESS_ITERATIONS = 20;

int cudaDeviceCount() {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess)
        return 0;
    return count;
}

optional<Tensor> allocateWorkspace(const TensorPlacement& placement, uint64_t bytes) {
    if (bytes == 0)
        return nullopt;
    return Tensor(placement, TensorDescriptor(DataType::UINT8, {bytes}), 256);
}

uint64_t elementCount(const Tensor& tensor) {
    uint64_t elements = 1;
    for (const uint64_t dim : tensor.getDimensions())
        elements *= dim;
    return elements;
}

vector<float> copyFp16ToHost(const Tensor& gpuTensor, Stream& stream) {
    Tensor cpu = gpuTensor.clone(TensorPlacement(TensorPlacement::MemDevices::CPU));
    cpu.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    const half* values = cpu.getMemPtr<half>();
    vector<float> converted(elementCount(cpu));
    for (uint64_t i = 0; i < converted.size(); ++i)
        converted[i] = __half2float(values[i]);
    return converted;
}

CudnnAttentionDescriptor makeAttentionDescriptor() {
    CudnnAttentionDescriptor descriptor;
    descriptor.q = AttentionTensorSpec::bhsd(2, 4, 64, 64, DataType::FP16);
    descriptor.k = AttentionTensorSpec::bhsd(2, 4, 64, 64, DataType::FP16);
    descriptor.v = AttentionTensorSpec::bhsd(2, 4, 64, 64, DataType::FP16);
    descriptor.o = AttentionTensorSpec::bhsd(2, 4, 64, 64, DataType::FP16);
    descriptor.computeDataType = DataType::FP32;
    descriptor.intermediateDataType = DataType::FP32;
    descriptor.generateStats = true;
    descriptor.debugName = "workspace_concurrency_stress_attention";
    return descriptor;
}

vector<uint64_t> dimsFor(const AttentionTensorSpec& spec) {
    vector<uint64_t> dims;
    dims.reserve(spec.dimensions.size());
    for (const int64_t dim : spec.dimensions)
        dims.push_back(static_cast<uint64_t>(dim));
    return dims;
}

struct AttentionBranch {
    Tensor q;
    Tensor k;
    Tensor v;
    Tensor o;
    Tensor stats;
    Tensor dO;
    Tensor dQ;
    Tensor dK;
    Tensor dV;
    optional<Tensor> forwardWorkspace;
    optional<Tensor> backwardWorkspace;
};

AttentionBranch makeAttentionBranch(const TensorPlacement& placement,
                                    const CudnnAttentionDescriptor& descriptor,
                                    uint64_t forwardBytes,
                                    uint64_t backwardBytes) {
    const vector<uint64_t> statsDims{static_cast<uint64_t>(descriptor.batchSize()),
                                     static_cast<uint64_t>(descriptor.queryHeads()),
                                     static_cast<uint64_t>(descriptor.queryLength()),
                                     1};
    return AttentionBranch{
        Tensor(placement, TensorDescriptor(descriptor.q.dataType, dimsFor(descriptor.q))),
        Tensor(placement, TensorDescriptor(descriptor.k.dataType, dimsFor(descriptor.k))),
        Tensor(placement, TensorDescriptor(descriptor.v.dataType, dimsFor(descriptor.v))),
        Tensor(placement, TensorDescriptor(descriptor.o.dataType, dimsFor(descriptor.o))),
        Tensor(placement, TensorDescriptor(DataType::FP32, statsDims)),
        Tensor(placement, TensorDescriptor(descriptor.o.dataType, dimsFor(descriptor.o))),
        Tensor(placement, TensorDescriptor(descriptor.q.dataType, dimsFor(descriptor.q))),
        Tensor(placement, TensorDescriptor(descriptor.k.dataType, dimsFor(descriptor.k))),
        Tensor(placement, TensorDescriptor(descriptor.v.dataType, dimsFor(descriptor.v))),
        allocateWorkspace(placement, forwardBytes),
        allocateWorkspace(placement, backwardBytes),
    };
}

CudnnAttentionForwardArgs attentionForwardArgs(AttentionBranch& branch) {
    CudnnAttentionForwardArgs args{.q = branch.q, .k = branch.k, .v = branch.v, .o = branch.o};
    args.stats = branch.stats;
    return args;
}

CudnnAttentionBackwardArgs attentionBackwardArgs(AttentionBranch& branch) {
    return CudnnAttentionBackwardArgs{.q = branch.q,
                                      .k = branch.k,
                                      .v = branch.v,
                                      .o = branch.o,
                                      .dO = branch.dO,
                                      .stats = branch.stats,
                                      .dQ = branch.dQ,
                                      .dK = branch.dK,
                                      .dV = branch.dV};
}

template <typename Branch>
void expectDistinctWorkspacePointers(const array<Branch, BRANCH_COUNT>& branches, bool forward) {
    vector<const void*> pointers;
    for (const Branch& branch : branches) {
        const optional<Tensor>& workspace = forward ? branch.forwardWorkspace : branch.backwardWorkspace;
        if (workspace.has_value())
            pointers.push_back(workspace->getMemPtr<void>());
    }
    for (size_t i = 0; i < pointers.size(); ++i) {
        for (size_t j = i + 1; j < pointers.size(); ++j)
            EXPECT_NE(pointers[i], pointers[j]);
    }
}

}  // namespace

// cuDNN's attention plans, prepared per branch, run concurrently on independent scratch (the norms run Thor's kernels).
TEST(CudnnWorkspaceConcurrencyStress, LocalAttentionPlansUseIndependentScratchAcrossBranches) {
    if (cudaDeviceCount() < 1)
        GTEST_SKIP() << "CUDA device is required for cuDNN workspace concurrency stress.";

    const TensorPlacement placement(TensorPlacement::MemDevices::GPU, GPU_NUM);

    CudnnScaledDotProductAttention& attention = CudnnScaledDotProductAttention::instance();
    attention.clearSelectionCache();

    const CudnnAttentionDescriptor attentionDescriptor = makeAttentionDescriptor();
    const uint64_t attentionForwardBytes = attention.forwardWorkspaceSizeInBytes(attentionDescriptor, GPU_NUM);
    const uint64_t attentionBackwardBytes = attention.backwardWorkspaceSizeInBytes(attentionDescriptor, GPU_NUM);
    ASSERT_EQ(attention.cachedSelectionCount(), 2U);

    array<AttentionBranch, BRANCH_COUNT> attentionBranches{
        makeAttentionBranch(placement, attentionDescriptor, attentionForwardBytes, attentionBackwardBytes),
        makeAttentionBranch(placement, attentionDescriptor, attentionForwardBytes, attentionBackwardBytes),
        makeAttentionBranch(placement, attentionDescriptor, attentionForwardBytes, attentionBackwardBytes),
        makeAttentionBranch(placement, attentionDescriptor, attentionForwardBytes, attentionBackwardBytes),
    };
    array<optional<CudnnAttentionExecutablePlan>, BRANCH_COUNT> attentionForwardPlans;
    array<optional<CudnnAttentionExecutablePlan>, BRANCH_COUNT> attentionBackwardPlans;
    Stream attentionPreparationStream(GPU_NUM);
    for (size_t i = 0; i < BRANCH_COUNT; ++i) {
        CudnnAttentionForwardArgs forwardArgs = attentionForwardArgs(attentionBranches[i]);
        CudnnAttentionBackwardArgs backwardArgs = attentionBackwardArgs(attentionBranches[i]);
        attentionForwardPlans[i].emplace(attention.prepareForward(attentionDescriptor, forwardArgs, attentionPreparationStream));
        attentionBackwardPlans[i].emplace(attention.prepareBackward(attentionDescriptor, backwardArgs, attentionPreparationStream));
    }
    const uint64_t preparationsAfterStamping = cudnnFrontendExecutablePreparationCountForTests();

    for (size_t i = 0; i < BRANCH_COUNT; ++i) {
        EXPECT_EQ(attentionForwardPlans[i]->selection(), attentionForwardPlans[0]->selection());
        EXPECT_EQ(attentionBackwardPlans[i]->selection(), attentionBackwardPlans[0]->selection());
        for (size_t j = i + 1; j < BRANCH_COUNT; ++j) {
            EXPECT_NE(attentionForwardPlans[i]->executableId(), attentionForwardPlans[j]->executableId());
            EXPECT_NE(attentionBackwardPlans[i]->executableId(), attentionBackwardPlans[j]->executableId());
        }
    }

    expectDistinctWorkspacePointers(attentionBranches, true);
    expectDistinctWorkspacePointers(attentionBranches, false);

    // This runtime gate deliberately removes the global recipes before any
    // concurrent launch. Every branch must remain fully executable using only
    // its independently prepared graph and workspace.
    attention.clearSelectionCache();
    ASSERT_EQ(attention.cachedSelectionCount(), 0U);

    array<unique_ptr<Stream>, BRANCH_COUNT> streams;
    for (size_t i = 0; i < BRANCH_COUNT; ++i) {
        streams[i] = make_unique<Stream>(GPU_NUM);
        attentionBranches[i].q.fill(0.125, *streams[i]);
        attentionBranches[i].k.fill(0.25, *streams[i]);
        attentionBranches[i].v.fill(0.5, *streams[i]);
        attentionBranches[i].dO.fill(1.0, *streams[i]);
    }

    for (size_t i = 0; i < BRANCH_COUNT; ++i)
        streams[i]->synchronize();

    for (int iteration = 0; iteration < STRESS_ITERATIONS; ++iteration) {
        for (size_t i = 0; i < BRANCH_COUNT; ++i) {
            CudnnAttentionForwardArgs attentionForward = attentionForwardArgs(attentionBranches[i]);
            attention.forward(attentionForwardPlans[i].value(), attentionForward, attentionBranches[i].forwardWorkspace, *streams[i]);

            CudnnAttentionBackwardArgs attentionBackward = attentionBackwardArgs(attentionBranches[i]);
            attention.backward(attentionBackwardPlans[i].value(), attentionBackward, attentionBranches[i].backwardWorkspace, *streams[i]);
        }
    }

    for (size_t i = 0; i < BRANCH_COUNT; ++i)
        streams[i]->synchronize();

    // Repeated execution uses only branch-local executable plans; neither
    // preparation nor global selection state changes in the hot path.
    EXPECT_EQ(attention.cachedSelectionCount(), 0U);
    EXPECT_EQ(cudnnFrontendExecutablePreparationCountForTests(), preparationsAfterStamping);

    for (size_t i = 0; i < BRANCH_COUNT; ++i) {
        const vector<float> attentionValues = copyFp16ToHost(attentionBranches[i].o, *streams[i]);
        for (const float value : attentionValues)
            EXPECT_NEAR(value, 0.5f, 2.0e-3f);

        const vector<float> attentionDvValues = copyFp16ToHost(attentionBranches[i].dV, *streams[i]);
        for (const float value : attentionDvValues)
            EXPECT_TRUE(isfinite(value));
    }
}
