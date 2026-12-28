#pragma once

// The pointwise work behind a convolution, as cuDNN takes it into its own graph (CudnnFusedConvolution.h): adding the bias
// and a skip, scaling, an activation. It is read from the kernels that the network's fusion would run behind the convolution
// (FusableKernel::values), so whatever they compute, across layers too, is what the graph computes.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace ThorImplementation {

struct CudnnEpilogue {
    // cuDNN's pointwise operations that have the values of Thor's. Relu, Gelu and Swish are found in what Thor's expressions
    // write them as (max(x, 0), x * normcdf(x), x * sigmoid(x)): cuDNN has more and faster engines for a graph that names them.
    enum class Op {
        Add, Subtract, Multiply, Divide, Maximum, Minimum,
        Negate, Absolute, Exponential, Logarithm, SquareRoot, Sine, Cosine, Tangent, Floor, Ceiling, ErrorFunction,
        Sigmoid, Tanh, Relu, Gelu, Swish,
    };
    struct Value {
        enum class Kind { Sums, Input, Step, Constant };  // Sums: the convolution's own
        Kind kind = Kind::Sums;
        size_t index = 0;  // of an Input or a Step
        float constant = 0.0F;

        bool operator==(const Value&) const = default;
    };
    struct Step {
        Op op = Op::Add;
        Value a;
        std::optional<Value> b;     // of an operation of two values
        std::optional<float> most;  // Relu: no value is above it
        float slope = 0.0F;         // Relu: of the values below 0

        bool operator==(const Step&) const = default;
    };
    struct Input {
        std::string tensor;
        DataType dtype = DataType::FP32;
        bool by_channel = false;  // one value a channel; else one an element of the sums
    };
    struct Output {
        std::string tensor;
        DataType dtype = DataType::FP32;
        Value value;
    };
    std::vector<Input> inputs;
    std::vector<Step> steps;  // each of values before it
    std::vector<Output> outputs;

    // Equal for graphs that compute the same of tensors of the same dtypes, whatever these are called.
    [[nodiscard]] std::string key() const;
};

// The epilogue that the kernels are, run one after another on the sums (a tensor of `elements`, `channels` of them a position);
// it writes the tensors they make that are in `stored`. None where cuDNN's graph does not have it: a kernel that is not
// emitted from a pointwise expression, that reads something at other places, or an operation or a dtype cuDNN has not.
struct CudnnEpilogueFound {
    std::optional<CudnnEpilogue> epilogue;
    std::string why_not;
};
[[nodiscard]] CudnnEpilogueFound cudnnEpilogueOf(const std::vector<FusableKernel>& kernels, const std::string& sums, uint64_t elements, uint64_t channels, const std::set<std::string>& stored);

}  // namespace ThorImplementation
