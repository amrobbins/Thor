#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

// Tests' copy for a destination whose placement and data type may both differ from the source's. Tensor::copyFromAsync
// changes one or the other, not both; this converts on the GPU side through a staging tensor: on the source GPU before
// the copy (from a GPU), or on the destination GPU after it (to a GPU). It synchronizes the stream before returning, so
// the staging tensor outlives its use.
inline void copyConvertingAcrossPlacements(ThorImplementation::Tensor dest, ThorImplementation::Tensor source,
                                           Stream stream) {
    using ThorImplementation::Tensor;
    using ThorImplementation::TensorDescriptor;
    using ThorImplementation::TensorPlacement;
    if (dest.getDataType() == source.getDataType() || dest.getPlacement() == source.getPlacement()) {
        dest.copyFromAsync(source, stream);
        stream.synchronize();
        return;
    }
    if (source.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU) {
        Tensor converted(source.getPlacement(), TensorDescriptor(dest.getDataType(), source.getDimensions()));
        converted.copyFromAsync(source, stream);
        dest.copyFromAsync(converted, stream);
        stream.synchronize();
        return;
    }
    Tensor staged(dest.getPlacement(), source.getDescriptor());
    staged.copyFromAsync(source, stream);
    dest.copyFromAsync(staged, stream);
    stream.synchronize();
}
