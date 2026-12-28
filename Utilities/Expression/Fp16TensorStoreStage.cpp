#include "Utilities/Expression/Fp16TensorStoreStage.h"

#include <stdexcept>

#include "Utilities/Expression/StageIoDiagnostic.h"

namespace ThorImplementation {

StampedFp16TensorStore::StampedFp16TensorStore(Tensor input, Tensor copy, Tensor scale, const Stream& stream)
    : input(std::move(input)), copy(std::move(copy)), scale(std::move(scale)), stream(stream) {
    if (!this->input.isInitialized() || !this->copy.isInitialized() || !this->scale.isInitialized()) {
        throw std::runtime_error("StampedFp16TensorStore takes its matrix, its copy and the copy's scale.");
    }
    if (this->copy.getDataType() != DataType::FP16 || this->copy.getTotalNumElements() != this->input.getTotalNumElements() ||
        this->scale.getDataType() != DataType::UINT32 || this->scale.getTotalNumElements() != Fp16TensorScale::kScaleElements) {
        throw std::runtime_error("StampedFp16TensorStore writes an FP16 copy of its matrix's elements and the copy's scale (UINT32).");
    }
    if (this->copy.getMemPtr() == this->input.getMemPtr()) {
        throw std::runtime_error("StampedFp16TensorStore output must not share storage with its input.");
    }
    Fp16TensorStore::Spec spec;
    spec.input_dtype = this->input.getDataType();
    kernel = std::make_shared<const Fp16TensorStoreKernel>(spec, static_cast<int>(this->input.getPlacement().getDeviceNum()));
    state = Tensor(this->input.getPlacement(), TensorDescriptor(DataType::UINT8, {kernel->stateBytes()}));
    Stream reset_stream = stream;
    Fp16TensorStoreKernel::resetState(state, reset_stream);
}

StageIoDiagnostic StampedFp16TensorStore::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.detail = "FP16 tensor store";
    diagnostic.executable = reinterpret_cast<uintptr_t>(kernel.get());
    detail::addStageTensor(diagnostic.reads, "input", input);
    detail::addStageTensor(diagnostic.writes, "copy", copy);
    detail::addStageTensor(diagnostic.writes, "scale", scale);
    return diagnostic;
}

void StampedFp16TensorStore::runOn(Stream& run_stream) const {
    if (written) {
        kernel->run(input, copy, state, scale, run_stream);
    } else {
        kernel->runWithOwnScale(input, copy, state, scale, run_stream);
        written = true;
    }
}

}  // namespace ThorImplementation
