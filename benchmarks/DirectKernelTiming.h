#pragma once

// What the direct kernels' benchmarks share (thor_conv1d_kernel_compare, thor_convnd_kernel_benchmark): random
// tensors, list arguments and the timing of a run.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace ThorImplementation::DirectKernelTiming {

inline std::string format(const char* fmt, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    return std::string(buffer);
}

inline std::vector<std::string> splitList(const std::string& text, char separator) {
    std::vector<std::string> items;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, separator)) {
        if (!item.empty()) items.push_back(item);
    }
    return items;
}

inline Tensor randomTensor(DataType dtype, const std::vector<uint64_t>& dims, Stream& stream) {
    Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(dtype, dims));
    tensor.fillRandom(-1.0, 1.0, stream);
    return tensor;
}

// The median of 9 passes' time a run, each pass about 2 ms of runs (at least 10), after 20 runs.
inline double medianMicroseconds(const std::function<void()>& run, Stream& stream) {
    for (int i = 0; i < 10; ++i) run();
    Event start = stream.putEvent(true);
    for (int i = 0; i < 10; ++i) run();
    Event stop = stream.putEvent(true, true);
    const double estimate_us = 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / 10.0;
    const int iterations = std::max(10, static_cast<int>(2000.0 / std::max(estimate_us, 0.1)));
    std::vector<double> per_run;
    for (int pass = 0; pass < 9; ++pass) {
        Event pass_start = stream.putEvent(true);
        for (int i = 0; i < iterations; ++i) run();
        Event pass_stop = stream.putEvent(true, true);
        per_run.push_back(1000.0 * pass_stop.synchronizeAndReportElapsedTimeInMilliseconds(pass_start) / iterations);
    }
    std::sort(per_run.begin(), per_run.end());
    return per_run[per_run.size() / 2];
}

}  // namespace ThorImplementation::DirectKernelTiming
