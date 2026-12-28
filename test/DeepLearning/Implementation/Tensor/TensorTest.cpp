#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "test/Utilities/TensorOperations/CopyConvertingAcrossPlacements.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "cuda.h"
#include "cuda_runtime.h"

#include "test/Utilities/TensorOperations/GpuMatrixMultiply/MatrixMultiplyTestHelper.h"

#pragma GCC diagnostic ignored "-Wsign-compare"
#include "gtest/gtest.h"

#include "Utilities/Common/LowPrecisionFloat.h"

#include <cmath>
#include <cstring>
#include <limits>
#pragma GCC diagnostic pop

using namespace ThorImplementation;
using namespace std;

static vector<DataType> allWholeElementTensorDataTypes() {
    return {DataType::FP16,
            DataType::BF16,
            DataType::FP8_E4M3,
            DataType::FP8_E5M2,
            DataType::FP32,
            DataType::FP64,
            DataType::INT8,
            DataType::INT16,
            DataType::INT32,
            DataType::INT64,
            DataType::UINT8,
            DataType::UINT16,
            DataType::UINT32,
            DataType::UINT64,
            DataType::BOOLEAN};
}

static vector<DataType> allTensorDataTypes() { return allWholeElementTensorDataTypes(); }

static Tensor copyToCpuFp32ForVerification(Tensor source, Stream stream) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Tensor result(cpuPlacement, TensorDescriptor(DataType::FP32, source.getDimensions()));
    // copyFromAsync changes the placement or the data type, not both: from a GPU, convert there first.
    copyConvertingAcrossPlacements(result, source, stream);
    return result;
}

TEST(Tensor, Copies) {
    srand(time(nullptr));

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpu0Placement(TensorPlacement::MemDevices::GPU, 0);
    TensorPlacement gpu1Placement(TensorPlacement::MemDevices::GPU, 1);

    for (uint32_t t = 0; t < 20; ++t) {
        Stream stream(0);
        vector<unsigned long> dimensions;
        dimensions.push_back(1 + (rand() % 200));
        dimensions.push_back(1 + (rand() % 200));
        TensorDescriptor descriptor(DataType::FP32, dimensions);

        vector<Tensor> tensors;
        tensors.emplace_back(cpuPlacement, descriptor);
        for (uint32_t i = 0; i < 10; ++i) {
            TensorPlacement placement;
            int num = rand() % 3;
            if (num == 0)
                placement = cpuPlacement;
            else if (num == 1)
                placement = gpu0Placement;
            else
                placement = gpu1Placement;
        }
        tensors.emplace_back(cpuPlacement, descriptor);

        float *inputTensorMem = (float *)tensors[0].getMemPtr();
        for (uint32_t i = 0; i < dimensions[0] * dimensions[1]; ++i) {
            inputTensorMem[i] = ((rand() % 1000) / 10.0f) - 50.0f;
        }

        for (uint32_t i = 1; i < tensors.size(); ++i) {
            tensors[i].copyFromAsync(tensors[i - 1], stream);
        }
        stream.synchronize();

        float *outputTensorMem = (float *)tensors.back().getMemPtr();
        ASSERT_NE(inputTensorMem, outputTensorMem);
        for (uint32_t i = 0; i < dimensions[0] * dimensions[1]; ++i) {
            ASSERT_EQ(inputTensorMem[i], outputTensorMem[i]);
        }
    }
}


TEST(TensorSharedOwnership, CopiesAndSpansKeepAllocationAliveAfterOriginalReset) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorDescriptor descriptor(DataType::FP32, {8});

    Tensor original(cpuPlacement, descriptor);
    float *originalMemory = original.getMemPtr<float>();
    for (uint32_t i = 0; i < 8; ++i)
        originalMemory[i] = 10.0f + static_cast<float>(i);

    const uint64_t tensorId = original.getTensorId();
    Tensor copy = original;
    const StridedSpan alias(original, 2, {4}, {1});

    original.dropReference();

    ASSERT_FALSE(original.isInitialized());
    ASSERT_EQ(original.getTensorId(), 0U);
    ASSERT_TRUE(copy.isInitialized());
    ASSERT_TRUE(alias.isInitialized());
    ASSERT_EQ(copy.getTensorId(), tensorId);
    ASSERT_EQ(alias.getSourceTensor().getTensorId(), tensorId);
    ASSERT_EQ(copy.getMemPtr<float>(), originalMemory);
    ASSERT_EQ(alias.getMemPtr<float>(), originalMemory + 2);

    for (uint32_t i = 0; i < 4; ++i)
        ASSERT_EQ(alias.getMemPtr<float>()[i], 12.0f + static_cast<float>(i));
}

TEST(TensorSharedOwnership, MoveTransfersHandleAndMovedFromTensorIsUninitialized) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorDescriptor descriptor(DataType::FP32, {4});

    Tensor original(cpuPlacement, descriptor);
    const uint64_t tensorId = original.getTensorId();
    float *memory = original.getMemPtr<float>();

    Tensor moved = std::move(original);

    ASSERT_FALSE(original.isInitialized());
    ASSERT_EQ(original.getTensorId(), 0U);
    ASSERT_TRUE(moved.isInitialized());
    ASSERT_EQ(moved.getTensorId(), tensorId);
    ASSERT_EQ(moved.getMemPtr<float>(), memory);
}

TEST(TensorSharedOwnership, DistinctHandlesCanCopyMoveAndDestroyConcurrently) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorDescriptor descriptor(DataType::FP32, {16});
    Tensor stableSource(cpuPlacement, descriptor);

    const uint64_t tensorId = stableSource.getTensorId();
    float *memory = stableSource.getMemPtr<float>();
    std::atomic<bool> failed{false};

    constexpr uint32_t numThreads = 8;
    constexpr uint32_t iterationsPerThread = 10000;
    std::vector<std::thread> threads;
    threads.reserve(numThreads);

    for (uint32_t threadIndex = 0; threadIndex < numThreads; ++threadIndex) {
        threads.emplace_back([&]() {
            for (uint32_t iteration = 0; iteration < iterationsPerThread; ++iteration) {
                Tensor copy = stableSource;
                Tensor moved = std::move(copy);
                Tensor assigned;
                assigned = moved;

                if (copy.isInitialized() || copy.getTensorId() != 0U || !moved.isInitialized() || !assigned.isInitialized() ||
                    moved.getTensorId() != tensorId || assigned.getTensorId() != tensorId || moved.getMemPtr<float>() != memory ||
                    assigned.getMemPtr<float>() != memory) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }

    for (std::thread &thread : threads)
        thread.join();

    ASSERT_FALSE(failed.load(std::memory_order_relaxed));
    ASSERT_TRUE(stableSource.isInitialized());
    ASSERT_EQ(stableSource.getTensorId(), tensorId);
    ASSERT_EQ(stableSource.getMemPtr<float>(), memory);
}

// Reshape keeps contents unchanged
TEST(Tensor, PreservingCpuToCpuDowncastStaysCpuOnly) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Stream stream(0);

    TensorDescriptor sourceDescriptor(DataType::FP64, {6});
    TensorDescriptor destDescriptor(DataType::FP32, {6});
    Tensor source(cpuPlacement, sourceDescriptor);
    Tensor dest(cpuPlacement, destDescriptor);

    double *sourceMem = static_cast<double *>(source.getMemPtr());
    for (uint32_t i = 0; i < 6; ++i) {
        sourceMem[i] = 1.25 + static_cast<double>(i);
    }

    dest.copyFromAsync(source, stream);
    stream.synchronize();

    float *destMem = static_cast<float *>(dest.getMemPtr());
    for (uint32_t i = 0; i < 6; ++i) {
        ASSERT_EQ(destMem[i], static_cast<float>(sourceMem[i]));
        ASSERT_EQ(sourceMem[i], 1.25 + static_cast<double>(i));
    }
}

// copyFromAsync changes the placement or the data type, not both, whichever way the type goes; the source is left as it
// was. The explicit two steps (convert on the GPU side through a staging tensor) give the converted values.
TEST(Tensor, CrossPlacementTypeChangeThrowsAndTwoExplicitStepsConvert) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    struct Case {
        TensorPlacement sourcePlacement;
        DataType sourceType;
        TensorPlacement destPlacement;
        DataType destType;
    };
    for (const Case c : {Case{cpuPlacement, DataType::FP32, gpuPlacement, DataType::FP16},
                         Case{cpuPlacement, DataType::FP16, gpuPlacement, DataType::FP32},
                         Case{gpuPlacement, DataType::FP16, cpuPlacement, DataType::FP32},
                         Case{gpuPlacement, DataType::FP32, cpuPlacement, DataType::FP16}}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(c.sourceType) + " to " + TensorDescriptor::getElementTypeName(c.destType));
        Tensor sourceHost(cpuPlacement, TensorDescriptor(DataType::FP32, {6}));
        float *values = static_cast<float *>(sourceHost.getMemPtr());
        for (uint32_t i = 0; i < 6; ++i)
            values[i] = 1.25f + static_cast<float>(i);
        Tensor sourceHostTyped(cpuPlacement, TensorDescriptor(c.sourceType, {6}));
        sourceHostTyped.copyFromAsync(sourceHost, stream);  // a CPU conversion: one placement
        Tensor source(c.sourcePlacement, TensorDescriptor(c.sourceType, {6}));
        source.copyFromAsync(sourceHostTyped, stream);
        stream.synchronize();

        Tensor dest(c.destPlacement, TensorDescriptor(c.destType, {6}));
        try {
            dest.copyFromAsync(source, stream);
            FAIL() << "Expected a copy that changes both placement and data type to be refused";
        } catch (const std::runtime_error &e) {
            ASSERT_NE(std::string(e.what()).find("changes both the placement and the data type"), std::string::npos) << e.what();
        }

        copyConvertingAcrossPlacements(dest, source, stream);
        Tensor destFp32 = copyToCpuFp32ForVerification(dest, stream);
        stream.synchronize();
        for (uint32_t i = 0; i < 6; ++i)
            EXPECT_EQ(destFp32.getMemPtr<float>()[i], 1.25f + static_cast<float>(i)) << i;
    }
}

TEST(Tensor, Reshapes) {
    srand(time(nullptr));

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

    for (uint32_t t = 0; t < 5; ++t) {
        Stream stream(0);
        vector<unsigned long> dimensions;
        dimensions.push_back(1 + (rand() % 200));
        dimensions.push_back(1 + (rand() % 200));
        TensorDescriptor descriptor(DataType::FP32, dimensions);

        TensorPlacement placement;
        placement = cpuPlacement;

        Tensor tensor(placement, descriptor);
        ASSERT_EQ(tensor.getDescriptor().getDimensions(), dimensions);

        // Write data to the tensor
        float *mem = (float *)tensor.getMemPtr();
        float *expected = new float[dimensions[0] * dimensions[1]];
        for (uint32_t i = 0; i < dimensions[0] * dimensions[1]; ++i) {
            expected[i] = (rand() % 1000) / 10;
            mem[i] = expected[i];
        }

        uint32_t d0;
        uint32_t d1;
        do {
            d0 = (rand() % (dimensions[0] * dimensions[1])) + 1;
            d1 = (dimensions[0] * dimensions[1]) / d0;
        } while (d0 * d1 != dimensions[0] * dimensions[1]);
        dimensions.clear();
        dimensions.push_back(d0);
        dimensions.push_back(d1);
        tensor.reshape(dimensions);
        ASSERT_EQ(tensor.getDescriptor().getDimensions(), dimensions);
        for (uint32_t i = 0; i < dimensions[0] * dimensions[1]; ++i) {
            ASSERT_EQ(mem[i], expected[i]);
        }

        delete[] expected;
    }
}

TEST(Tensor, identityMatrixCpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 2;
        if (dt == 0)
            dataType = DataType::FP16;
        else
            dataType = DataType::FP32;

        uint32_t N = 1 + (rand() % 300);

        Tensor I = Tensor::identityMatrix(N, cpuPlacement, dataType, stream);
        stream.synchronize();

        if (dt == 0) {
            half *mem = I.getMemPtr<half>();
            for (uint32_t row = 0; row < N; ++row) {
                for (uint32_t col = 0; col < N; ++col) {
                    if (row == col)
                        ASSERT_EQ(mem[row * N + col], half(1.0f));
                    else
                        ASSERT_EQ(mem[row * N + col], half(0.0f));
                }
            }
        } else {
            float *mem = I.getMemPtr<float>();
            for (uint32_t row = 0; row < N; ++row) {
                for (uint32_t col = 0; col < N; ++col) {
                    if (row == col)
                        ASSERT_EQ(mem[row * N + col], 1.0f);
                    else
                        ASSERT_EQ(mem[row * N + col], 0.0f);
                }
            }
        }
    }

    // Ensure that the async host function works properly when the only reference to the tensor is immediately dropped
    Tensor::identityMatrix(300, cpuPlacement, DataType::FP32, stream);
}

TEST(Tensor, identityMatrixGpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 2;
        if (dt == 0)
            dataType = DataType::FP16;
        else
            dataType = DataType::FP32;

        uint32_t N = 1 + (rand() % 300);

        Tensor I = Tensor::identityMatrix(N, gpuPlacement, dataType, stream);
        Tensor I_h = I.clone(cpuPlacement);
        I_h.copyFromAsync(I, stream);
        stream.synchronize();

        if (dt == 0) {
            half *mem = I_h.getMemPtr<half>();
            for (uint32_t row = 0; row < N; ++row) {
                for (uint32_t col = 0; col < N; ++col) {
                    if (row == col)
                        ASSERT_EQ(mem[row * N + col], half(1.0f));
                    else
                        ASSERT_EQ(mem[row * N + col], half(0.0f));
                }
            }
        } else {
            float *mem = I_h.getMemPtr<float>();
            for (uint32_t row = 0; row < N; ++row) {
                for (uint32_t col = 0; col < N; ++col) {
                    if (row == col)
                        ASSERT_EQ(mem[row * N + col], 1.0f);
                    else
                        ASSERT_EQ(mem[row * N + col], 0.0f);
                }
            }
        }
    }

    // Ensure that the async host function works properly when the only reference to the tensor is immediately dropped
    Tensor::identityMatrix(300, cpuPlacement, DataType::FP32, stream);
}

TEST(Tensor, identityMatrixSupportsAllDataTypesCpuAndGpu) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);
    const uint32_t N = 11;

    for (DataType dataType : allWholeElementTensorDataTypes()) {
        for (TensorPlacement placement : {cpuPlacement, gpuPlacement}) {
            Tensor identity = Tensor::identityMatrix(N, placement, dataType, stream);
            Tensor identityFp32 = copyToCpuFp32ForVerification(identity, stream);
            stream.synchronize();

            float *mem = identityFp32.getMemPtr<float>();
            for (uint32_t row = 0; row < N; ++row) {
                for (uint32_t col = 0; col < N; ++col) {
                    ASSERT_EQ(mem[row * N + col], row == col ? 1.0f : 0.0f)
                        << "dataType=" << TensorDescriptor::getElementTypeName(dataType) << " row=" << row << " col=" << col;
                }
            }
        }
    }
}

TEST(Tensor, zerosCpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::INT8;
        else if (dt == 3)
            dataType = DataType::INT16;
        else if (dt == 4)
            dataType = DataType::INT32;
        else if (dt == 5)
            dataType = DataType::UINT8;
        else if (dt == 6)
            dataType = DataType::UINT16;
        else if (dt == 7)
            dataType = DataType::UINT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        uint32_t numDimensions = 1 + (rand() % 5);
        uint32_t maxDimension = pow(100000.0, 1.0 / numDimensions);
        if (rand() % 5 == 0)
            maxDimension = pow(10000000.0, 1.0 / numDimensions);
        vector<uint64_t> dimensions;
        for (uint32_t i = 0; i < numDimensions; ++i) {
            dimensions.push_back(1 + (rand() % maxDimension));
        }
        Tensor tensor = Tensor::zeros(cpuPlacement, TensorDescriptor(dataType, dimensions), stream);
        Tensor tensorFp32 = tensor.clone(DataType::FP32);
        tensorFp32.copyFromAsync(tensor, stream);
        stream.synchronize();

        float *mem = tensorFp32.getMemPtr<float>();
        for (uint32_t i = 0; i < tensor.getTotalNumElements(); ++i) {
            ASSERT_TRUE(mem[i] == 0.0f);
        }
    }
}

TEST(Tensor, zerosGpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::INT8;
        else if (dt == 3)
            dataType = DataType::INT16;
        else if (dt == 4)
            dataType = DataType::INT32;
        else if (dt == 5)
            dataType = DataType::UINT8;
        else if (dt == 6)
            dataType = DataType::UINT16;
        else if (dt == 7)
            dataType = DataType::UINT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        uint32_t numDimensions = 1 + (rand() % 5);
        uint32_t maxDimension = pow(100000.0, 1.0 / numDimensions);
        if (rand() % 5 == 0)
            maxDimension = pow(10000000.0, 1.0 / numDimensions);
        vector<uint64_t> dimensions;
        for (uint32_t i = 0; i < numDimensions; ++i) {
            dimensions.push_back(1 + (rand() % maxDimension));
        }
        Tensor tensor = Tensor::zeros(gpuPlacement, TensorDescriptor(dataType, dimensions), stream);
        Tensor tensorFp32 = tensor.clone(cpuPlacement, DataType::FP32);
        copyConvertingAcrossPlacements(tensorFp32, tensor, stream);
        stream.synchronize();

        float *mem = tensorFp32.getMemPtr<float>();
        for (uint32_t i = 0; i < tensor.getTotalNumElements(); ++i) {
            ASSERT_TRUE(mem[i] == 0.0f);
        }
    }
}

TEST(Tensor, randomsCpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::INT8;
        else if (dt == 3)
            dataType = DataType::INT16;
        else if (dt == 4)
            dataType = DataType::INT32;
        else if (dt == 5)
            dataType = DataType::UINT8;
        else if (dt == 6)
            dataType = DataType::UINT16;
        else if (dt == 7)
            dataType = DataType::UINT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        uint32_t numDimensions = 1 + (rand() % 5);
        uint32_t maxDimension = pow(100000.0, 1.0 / numDimensions);
        if (rand() % 5 == 0)
            maxDimension = pow(10000000.0, 1.0 / numDimensions);
        vector<uint64_t> dimensions;
        for (uint32_t i = 0; i < numDimensions; ++i) {
            dimensions.push_back(1 + (rand() % maxDimension));
        }
        int16_t minValue;
        int16_t maxValue;
        if (dt < 5) {
            int r = rand() % 3;
            if (r == 0) {
                minValue = -100;
                maxValue = 100;
            } else if (r == 1) {
                minValue = 10;
                maxValue = 100;
            } else {
                minValue = -100;
                maxValue = -10;
            }
        } else if (dt < 8) {
            minValue = 10;
            maxValue = 200;
        } else if (dt == 8) {
            minValue = false;
            maxValue = true;
        } else {
            minValue = 0;
            maxValue = 255;
        }
        Tensor tensor = Tensor::randoms(cpuPlacement, TensorDescriptor(dataType, dimensions), stream, minValue, maxValue);
        stream.synchronize();

        {
            Tensor tensorFp32_h = tensor.clone(DataType::FP32);
            tensorFp32_h.copyFromAsync(tensor, stream);
            stream.synchronize();
            float *mem = tensorFp32_h.getMemPtr<float>();
            for (uint32_t i = 0; i < tensor.getTotalNumElements(); ++i) {
                ASSERT_TRUE(mem[i] <= maxValue && mem[i] >= minValue);
            }
        }
    }
}

TEST(Tensor, randomsGpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::INT8;
        else if (dt == 3)
            dataType = DataType::INT16;
        else if (dt == 4)
            dataType = DataType::INT32;
        else if (dt == 5)
            dataType = DataType::UINT8;
        else if (dt == 6)
            dataType = DataType::UINT16;
        else if (dt == 7)
            dataType = DataType::UINT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        uint32_t numDimensions = 1 + (rand() % 5);
        uint32_t maxDimension = pow(100000.0, 1.0 / numDimensions);
        if (rand() % 5 == 0)
            maxDimension = pow(10000000.0, 1.0 / numDimensions);
        vector<uint64_t> dimensions;
        for (uint32_t i = 0; i < numDimensions; ++i) {
            dimensions.push_back(1 + (rand() % maxDimension));
        }
        int16_t minValue;
        int16_t maxValue;
        if (dt < 5) {
            int r = rand() % 3;
            if (r == 0) {
                minValue = -100;
                maxValue = 100;
            } else if (r == 1) {
                minValue = 10;
                maxValue = 100;
            } else {
                minValue = -100;
                maxValue = -10;
            }
        } else if (dt < 8) {
            minValue = 10;
            maxValue = 200;
        } else if (dt == 8) {
            minValue = false;
            maxValue = true;
        } else {
            minValue = 0;
            maxValue = 255;
        }
        Tensor tensor = Tensor::randoms(gpuPlacement, TensorDescriptor(dataType, dimensions), stream, minValue, maxValue);
        stream.synchronize();

        {
            Tensor tensorFp32_h = tensor.clone(cpuPlacement, DataType::FP32);
            copyConvertingAcrossPlacements(tensorFp32_h, tensor, stream);
            stream.synchronize();
            float *mem = tensorFp32_h.getMemPtr<float>();
            for (uint32_t i = 0; i < tensor.getTotalNumElements(); ++i) {
                ASSERT_TRUE(mem[i] <= maxValue && mem[i] >= minValue);
            }
        }
    }
}

TEST(Tensor, valuesCpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::INT8;
        else if (dt == 3)
            dataType = DataType::INT16;
        else if (dt == 4)
            dataType = DataType::INT32;
        else if (dt == 5)
            dataType = DataType::UINT8;
        else if (dt == 6)
            dataType = DataType::UINT16;
        else if (dt == 7)
            dataType = DataType::UINT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        uint32_t numDimensions = 1 + (rand() % 5);
        uint32_t maxDimension = pow(100000.0, 1.0 / numDimensions);
        if (rand() % 5 == 0)
            maxDimension = pow(10000000.0, 1.0 / numDimensions);
        vector<uint64_t> dimensions;
        for (uint32_t i = 0; i < numDimensions; ++i) {
            dimensions.push_back(1 + (rand() % maxDimension));
        }
        int16_t value;
        if (dt < 5) {
            value = (rand() % 200) - 100;
        } else if (dt < 8) {
            value = rand() % 200;
        } else if (dt >= 8) {
            value = rand() % 2;
        }
        Tensor tensor = Tensor::values(cpuPlacement, TensorDescriptor(dataType, dimensions), stream, value);
        stream.synchronize();

        {
            Tensor tensorFp32 = tensor.clone(DataType::FP32);
            tensorFp32.copyFromAsync(tensor, stream);
            stream.synchronize();
            float *mem = tensorFp32.getMemPtr<float>();
            for (uint32_t i = 0; i < tensor.getTotalNumElements(); ++i) {
                if (mem[i] != value)
                    printf("dt %d i %d actual %f vs expected %d\n", dt, i, mem[i], value);
                ASSERT_TRUE(mem[i] == value);
            }
        }
    }
}

TEST(Tensor, valuesGpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::INT8;
        else if (dt == 3)
            dataType = DataType::INT16;
        else if (dt == 4)
            dataType = DataType::INT32;
        else if (dt == 5)
            dataType = DataType::UINT8;
        else if (dt == 6)
            dataType = DataType::UINT16;
        else if (dt == 7)
            dataType = DataType::UINT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        uint32_t numDimensions = 1 + (rand() % 5);
        uint32_t maxDimension = pow(100000.0, 1.0 / numDimensions);
        if (rand() % 5 == 0)
            maxDimension = pow(10000000.0, 1.0 / numDimensions);
        vector<uint64_t> dimensions;
        for (uint32_t i = 0; i < numDimensions; ++i) {
            dimensions.push_back(1 + (rand() % maxDimension));
        }
        int16_t value;
        if (dt < 5) {
            value = (rand() % 200) - 100;
        } else if (dt < 8) {
            value = rand() % 200;
        } else if (dt >= 8) {
            value = rand() % 2;
        }
        Tensor tensor = Tensor::values(gpuPlacement, TensorDescriptor(dataType, dimensions), stream, value);
        stream.synchronize();

        {
            Tensor tensorFp32 = copyToCpuFp32ForVerification(tensor, stream);
            stream.synchronize();
            float *mem = tensorFp32.getMemPtr<float>();
            for (uint32_t i = 0; i < tensor.getTotalNumElements(); ++i) {
                if (mem[i] != value)
                    printf("dt %d i %d actual %f vs expected %d\n", dt, i, mem[i], value);
                ASSERT_TRUE(mem[i] == value);
            }
        }
    }
}

TEST(Tensor, valuesSupportsAllDataTypesCpuAndGpu) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);
    vector<uint64_t> dimensions{37};

    for (DataType dataType : allTensorDataTypes()) {
        for (TensorPlacement placement : {cpuPlacement, gpuPlacement}) {
            Tensor tensor = Tensor::values(placement, TensorDescriptor(dataType, dimensions), stream, 1.0);
            Tensor tensorFp32 = copyToCpuFp32ForVerification(tensor, stream);
            stream.synchronize();

            float *mem = tensorFp32.getMemPtr<float>();
            for (uint64_t i = 0; i < tensor.getTotalNumElements(); ++i) {
                ASSERT_EQ(mem[i], 1.0f) << "dataType=" << TensorDescriptor::getElementTypeName(dataType) << " i=" << i;
            }
        }
    }
}

TEST(Tensor, fillRandomCpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::INT8;
        else if (dt == 3)
            dataType = DataType::INT16;
        else if (dt == 4)
            dataType = DataType::INT32;
        else if (dt == 5)
            dataType = DataType::UINT8;
        else if (dt == 6)
            dataType = DataType::UINT16;
        else if (dt == 7)
            dataType = DataType::UINT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        uint32_t numDimensions = 1 + (rand() % 5);
        uint32_t maxDimension = pow(100000.0, 1.0 / numDimensions);
        if (rand() % 5 == 0)
            maxDimension = pow(10000000.0, 1.0 / numDimensions);
        vector<uint64_t> dimensions;
        for (uint32_t i = 0; i < numDimensions; ++i) {
            dimensions.push_back(1 + (rand() % maxDimension));
        }
        Tensor tensor(cpuPlacement, TensorDescriptor(dataType, dimensions));
        int16_t minValue;
        int16_t maxValue;
        if (dt < 5) {
            int r = rand() % 3;
            if (r == 0) {
                minValue = -100;
                maxValue = 100;
            } else if (r == 1) {
                minValue = 10;
                maxValue = 100;
            } else {
                minValue = -100;
                maxValue = -10;
            }
        } else if (dt < 8) {
            minValue = 10;
            maxValue = 200;
        } else if (dt == 8) {
            minValue = false;
            maxValue = true;
        } else {
            minValue = 0;
            maxValue = 255;
        }
        tensor.fillRandom(minValue, maxValue, stream);
        stream.synchronize();

        {
            Tensor tensorFp32_h = tensor.clone(DataType::FP32);
            tensorFp32_h.copyFromAsync(tensor, stream);
            stream.synchronize();
            float *mem = tensorFp32_h.getMemPtr<float>();
            for (uint32_t i = 0; i < tensor.getTotalNumElements(); ++i) {
                if (!(mem[i] <= maxValue && mem[i] >= minValue))
                    printf("[%d] %d <= %f <= %d failed.   dt = %d\n", i, minValue, mem[i], maxValue, dt);
                ASSERT_TRUE(mem[i] <= maxValue && mem[i] >= minValue);
            }
        }
    }
}

TEST(Tensor, fillRandomGpu) {
    srand(time(nullptr));
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);

    for (uint32_t t = 0; t < 20; ++t) {
        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::INT8;
        else if (dt == 3)
            dataType = DataType::INT16;
        else if (dt == 4)
            dataType = DataType::INT32;
        else if (dt == 5)
            dataType = DataType::UINT8;
        else if (dt == 6)
            dataType = DataType::UINT16;
        else if (dt == 7)
            dataType = DataType::UINT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        uint32_t numDimensions = 1 + (rand() % 5);
        uint32_t maxDimension = pow(100000.0, 1.0 / numDimensions);
        if (rand() % 5 == 0)
            maxDimension = pow(10000000.0, 1.0 / numDimensions);
        vector<uint64_t> dimensions;
        for (uint32_t i = 0; i < numDimensions; ++i) {
            dimensions.push_back(1 + (rand() % maxDimension));
        }
        Tensor tensor(gpuPlacement, TensorDescriptor(dataType, dimensions));
        int16_t minValue;
        int16_t maxValue;
        if (dt < 5) {
            int r = rand() % 3;
            if (r == 0) {
                minValue = -100;
                maxValue = 100;
            } else if (r == 1) {
                minValue = 10;
                maxValue = 100;
            } else {
                minValue = -100;
                maxValue = -10;
            }
        } else if (dt < 8) {
            minValue = 10;
            maxValue = 200;
        } else if (dt == 8) {
            minValue = false;
            maxValue = true;
        } else {
            minValue = 0;
            maxValue = 255;
        }
        tensor.fillRandom(minValue, maxValue, stream);
        stream.synchronize();

        {
            Tensor tensorFp32_h = tensor.clone(cpuPlacement, DataType::FP32);
            copyConvertingAcrossPlacements(tensorFp32_h, tensor, stream);
            stream.synchronize();
            float *mem = tensorFp32_h.getMemPtr<float>();
            for (uint32_t i = 0; i < tensor.getTotalNumElements(); ++i) {
                if (!(mem[i] <= maxValue && mem[i] >= minValue))
                    printf("[%d] %d <= %f <= %d failed.   dt = %d\n", i, minValue, mem[i], maxValue, dt);
                ASSERT_TRUE(mem[i] <= maxValue && mem[i] >= minValue);
            }
        }
    }
}

TEST(Tensor, fillRandomSupportsAllDataTypesCpuAndGpu) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);
    vector<uint64_t> dimensions{257};

    for (DataType dataType : allTensorDataTypes()) {
        double minValue = -1.0;
        double maxValue = 1.0;
        if (dataType == DataType::UINT8 || dataType == DataType::UINT16 || dataType == DataType::UINT32 || dataType == DataType::UINT64 ||
            dataType == DataType::BOOLEAN) {
            minValue = 0.0;
            maxValue = dataType == DataType::BOOLEAN ? 1.0 : 5.0;
        }

        for (TensorPlacement placement : {cpuPlacement, gpuPlacement}) {
            Tensor tensor(placement, TensorDescriptor(dataType, dimensions));
            tensor.fillRandom(minValue, maxValue, stream);
            Tensor tensorFp32 = copyToCpuFp32ForVerification(tensor, stream);
            stream.synchronize();

            float *mem = tensorFp32.getMemPtr<float>();
            for (uint64_t i = 0; i < tensor.getTotalNumElements(); ++i) {
                ASSERT_GE(mem[i], minValue) << "dataType=" << TensorDescriptor::getElementTypeName(dataType) << " i=" << i;
                ASSERT_LE(mem[i], maxValue) << "dataType=" << TensorDescriptor::getElementTypeName(dataType) << " i=" << i;
            }
        }
    }
}

// The GPU fill draws integers uniformly over [trunc(min), trunc(max)], both ends included, as the CPU fill does. (It
// once widened the range by 0.99999 an end and truncated toward zero, so a signed range across 0 drew 0 twice as often.)
TEST(Tensor, fillRandomGpuIntegersAreUniformOverTheirRange) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);
    constexpr uint64_t kSamples = 1ull << 20;
    struct Case {
        DataType dataType;
        double minValue;
        double maxValue;
    };
    for (const Case c : {Case{DataType::INT8, -3, 3}, Case{DataType::INT16, -3, 3}, Case{DataType::INT32, -3, 3},
                         Case{DataType::INT64, -3, 3}, Case{DataType::UINT8, 0, 255}, Case{DataType::UINT16, 1000, 1003},
                         Case{DataType::UINT32, 7, 9}, Case{DataType::UINT64, 0, 4}, Case{DataType::INT8, -128, 127},
                         Case{DataType::BOOLEAN, 0, 1}}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(c.dataType) + " [" + std::to_string(c.minValue) + ", " +
                     std::to_string(c.maxValue) + "]");
        Tensor tensor(gpuPlacement, TensorDescriptor(c.dataType, {kSamples}));
        tensor.fillRandom(c.minValue, c.maxValue, stream);
        Tensor values = copyToCpuFp32ForVerification(tensor, stream);
        stream.synchronize();
        const int64_t lo = static_cast<int64_t>(c.minValue);
        const int64_t hi = static_cast<int64_t>(c.maxValue);
        std::vector<uint64_t> counts(static_cast<size_t>(hi - lo + 1), 0);
        const float *mem = values.getMemPtr<float>();
        for (uint64_t i = 0; i < kSamples; ++i) {
            const int64_t v = static_cast<int64_t>(mem[i]);
            ASSERT_EQ(static_cast<float>(v), mem[i]) << i;
            ASSERT_GE(v, lo) << i;
            ASSERT_LE(v, hi) << i;
            ++counts[static_cast<size_t>(v - lo)];
        }
        // 2^20 samples: a value's count is within a few percent of the mean for up to 256 values (about 4 standard
        // deviations at 256 values, far more at fewer).
        const double expected = static_cast<double>(kSamples) / static_cast<double>(counts.size());
        const double tolerance = counts.size() > 16 ? 0.10 : 0.02;
        for (size_t k = 0; k < counts.size(); ++k) {
            EXPECT_NEAR(static_cast<double>(counts[k]), expected, tolerance * expected) << "value " << lo + int64_t(k);
        }
    }
}

// Wide integer ranges reach both ends of the type (the draw is 64-bit, not a float), and wide floating ranges stay
// finite and inside the bounds (a range past FLT_MAX is drawn in double).
TEST(Tensor, fillRandomGpuWideRangesReachTheirEnds) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);
    constexpr uint64_t kSamples = 1ull << 16;

    Tensor wideSigned(gpuPlacement, TensorDescriptor(DataType::INT64, {kSamples}));
    wideSigned.fillRandom(-std::ldexp(1.0, 63), std::ldexp(1.0, 63) - 1024.0, stream);
    Tensor wideSigned_h = wideSigned.clone(cpuPlacement);
    wideSigned_h.copyFromAsync(wideSigned, stream);
    Tensor wideUnsigned(gpuPlacement, TensorDescriptor(DataType::UINT32, {kSamples}));
    wideUnsigned.fillRandom(0.0, 4294967295.0, stream);
    Tensor wideUnsigned_h = wideUnsigned.clone(cpuPlacement);
    wideUnsigned_h.copyFromAsync(wideUnsigned, stream);
    Tensor wideFloat(gpuPlacement, TensorDescriptor(DataType::FP32, {kSamples}));
    const double flt = static_cast<double>(std::numeric_limits<float>::max());
    wideFloat.fillRandom(-flt, flt, stream);
    Tensor wideFloat_h = wideFloat.clone(cpuPlacement);
    wideFloat_h.copyFromAsync(wideFloat, stream);
    stream.synchronize();

    const int64_t *signedValues = wideSigned_h.getMemPtr<int64_t>();
    const uint32_t *unsignedValues = wideUnsigned_h.getMemPtr<uint32_t>();
    const float *floatValues = wideFloat_h.getMemPtr<float>();
    int64_t smallestSigned = std::numeric_limits<int64_t>::max();
    int64_t largestSigned = std::numeric_limits<int64_t>::min();
    uint32_t smallestUnsigned = std::numeric_limits<uint32_t>::max();
    uint32_t largestUnsigned = 0;
    uint64_t negativeFloats = 0;
    for (uint64_t i = 0; i < kSamples; ++i) {
        smallestSigned = std::min(smallestSigned, signedValues[i]);
        largestSigned = std::max(largestSigned, signedValues[i]);
        smallestUnsigned = std::min(smallestUnsigned, unsignedValues[i]);
        largestUnsigned = std::max(largestUnsigned, unsignedValues[i]);
        ASSERT_TRUE(std::isfinite(floatValues[i])) << i;
        if (floatValues[i] < 0.0f)
            ++negativeFloats;
    }
    // 2^16 uniform draws: each extreme is within 2^-10 of its range's width of the end but for a chance under e^-30.
    EXPECT_LT(static_cast<double>(smallestSigned), -std::ldexp(1.0, 63) * (1.0 - 1.0 / 512.0));
    EXPECT_GT(static_cast<double>(largestSigned), std::ldexp(1.0, 63) * (1.0 - 1.0 / 512.0));
    EXPECT_LT(smallestUnsigned, 4294967295u / 1024u);
    EXPECT_GT(largestUnsigned, 4294967295u - 4294967295u / 1024u);
    EXPECT_NEAR(static_cast<double>(negativeFloats), kSamples / 2.0, kSamples * 0.02);
}

// A tensor past 2^32 elements is filled to its end, by fill and by fillRandom. (Both kernels' 32-bit indices wrapped
// there: the elements past 2^32 were never written, and their writes landed at the start.) Probes of a MiB: the start,
// around 2^32, the end. Needs about 4.3 GB of device memory.
TEST(Tensor, fillAndFillRandomGpuPast2To32Elements) {
    constexpr uint64_t kProbe = 1ull << 20;
    constexpr uint64_t kElements = (1ull << 32) + kProbe + 4099;
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
    if (freeBytes < kElements + (512ull << 20))
        GTEST_SKIP() << "needs " << kElements << " bytes of device memory, " << freeBytes << " free";

    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);
    Tensor tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {kElements}));
    const uint8_t *device = static_cast<const uint8_t *>(tensor.getMemPtr());
    const uint64_t probeStarts[3] = {0, (1ull << 32) - kProbe / 2, kElements - kProbe};
    std::vector<uint8_t> head(kProbe);
    std::vector<uint8_t> aroundTheWrap(kProbe);
    std::vector<uint8_t> tail(kProbe);
    std::vector<uint8_t> *probes[3] = {&head, &aroundTheWrap, &tail};
    auto readProbes = [&]() {
        for (uint32_t p = 0; p < 3; ++p) {
            ASSERT_EQ(cudaMemcpyAsync(probes[p]->data(), device + probeStarts[p], kProbe, cudaMemcpyDeviceToHost, stream.getStream()),
                      cudaSuccess);
        }
        stream.synchronize();
    };

    tensor.fill(17.0, stream);
    readProbes();
    for (uint32_t p = 0; p < 3; ++p) {
        for (uint64_t i = 0; i < kProbe; ++i)
            ASSERT_EQ((*probes[p])[i], 17u) << "fill, probe at " << probeStarts[p] << " i=" << i;
    }

    tensor.fill(255.0, stream);
    cudaEvent_t start;
    cudaEvent_t stop;
    ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(start, stream.getStream()), cudaSuccess);
    tensor.fillRandom(0.0, 9.0, stream);
    ASSERT_EQ(cudaEventRecord(stop, stream.getStream()), cudaSuccess);
    readProbes();
    float milliseconds = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&milliseconds, start, stop), cudaSuccess);
    printf("fillRandom of %llu UINT8 elements: %.3f ms, %.3f TB/s\n", static_cast<unsigned long long>(kElements), milliseconds,
           static_cast<double>(kElements) / (milliseconds * 1.0e9));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    for (uint32_t p = 0; p < 3; ++p) {
        std::vector<uint64_t> counts(10, 0);
        for (uint64_t i = 0; i < kProbe; ++i) {
            ASSERT_LE((*probes[p])[i], 9u) << "fillRandom, probe at " << probeStarts[p] << " i=" << i;
            ++counts[(*probes[p])[i]];
        }
        for (uint64_t count : counts)
            EXPECT_NEAR(static_cast<double>(count), kProbe / 10.0, kProbe * 0.005);
    }
}

// fill writes every element of the tensor and nothing after it, for every element width and for lengths around the
// 16-byte vector (the tail past the last whole vector element by element). The bytes after the tensor are the
// allocation's padding; before, the last vector was stored whole into it.
TEST(Tensor, FillGpuWritesExactlyTheTensor) {
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);
    constexpr uint8_t kGuard = 0xA5;
    constexpr uint64_t kGuardBytes = 64;
    for (const DataType dataType : {DataType::UINT8, DataType::FP16, DataType::FP32, DataType::FP64}) {
        for (const uint64_t n : {1ull, 2ull, 3ull, 7ull, 8ull, 15ull, 16ull, 17ull, 31ull, 33ull, 100ull, 4099ull, 100003ull}) {
            SCOPED_TRACE(TensorDescriptor::getElementTypeName(dataType) + " x " + std::to_string(n));
            Tensor tensor(gpuPlacement, TensorDescriptor(dataType, {n}));
            const uint64_t bytes = tensor.getArraySizeInBytes();
            ASSERT_EQ(cudaMemsetAsync(tensor.getMemPtr(), kGuard, bytes + kGuardBytes, stream.getStream()), cudaSuccess);
            tensor.fill(1.0, stream);
            std::vector<uint8_t> got(bytes + kGuardBytes);
            ASSERT_EQ(cudaMemcpyAsync(got.data(), tensor.getMemPtr(), got.size(), cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
            stream.synchronize();
            const uint64_t elementBytes = bytes / n;
            std::vector<uint8_t> one(elementBytes);
            if (dataType == DataType::UINT8) {
                one[0] = 1;
            } else if (dataType == DataType::FP16) {
                const uint16_t bits = 0x3C00;
                std::memcpy(one.data(), &bits, 2);
            } else if (dataType == DataType::FP32) {
                const float value = 1.0f;
                std::memcpy(one.data(), &value, 4);
            } else {
                const double value = 1.0;
                std::memcpy(one.data(), &value, 8);
            }
            for (uint64_t e = 0; e < n; ++e)
                ASSERT_EQ(std::memcmp(got.data() + e * elementBytes, one.data(), elementBytes), 0) << "element " << e;
            for (uint64_t b = bytes; b < got.size(); ++b)
                ASSERT_EQ(got[b], kGuard) << "byte " << b - bytes << " past the tensor";
        }
    }
}

TEST(Tensor, FillCpu) {
    srand(time(nullptr));

    Stream stream(0);
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);

    for (uint32_t test = 0; test < 20; ++test) {
        uint32_t numDimensions = 1 + (rand() % 5);
        vector<uint64_t> dimensions;
        uint32_t maxDimensionSize = pow(100000.0, 1.0 / numDimensions);
        if (rand() % 5 == 0)
            maxDimensionSize = pow(10000000.0, 1.0 / numDimensions);
        uint32_t totalNumElements = 1;
        while (dimensions.size() < numDimensions) {
            dimensions.push_back(1 + (rand() % maxDimensionSize));
            totalNumElements *= dimensions.back();
        }

        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::UINT8;
        else if (dt == 3)
            dataType = DataType::UINT16;
        else if (dt == 4)
            dataType = DataType::UINT32;
        else if (dt == 5)
            dataType = DataType::INT8;
        else if (dt == 6)
            dataType = DataType::INT16;
        else if (dt == 7)
            dataType = DataType::INT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        TensorDescriptor descriptor(dataType, dimensions);

        float fillValue;
        if (dt < 2) {
            fillValue = (rand() % 100) / (1.0 + (rand() % 50));
            if (rand() % 2)
                fillValue = -fillValue;
        } else if (dt == 2) {
            fillValue = rand() % 100;
        } else if (dt == 3) {
            fillValue = rand() % 1000;
        } else if (dt == 4) {
            fillValue = rand() % 10000;
        } else if (dt == 5) {
            fillValue = rand() % 100;
            if (rand() % 2)
                fillValue = -fillValue;
        } else if (dt == 6) {
            fillValue = rand() % 1000;
            if (rand() % 2)
                fillValue = -fillValue;
        } else if (dt == 7) {
            fillValue = rand() % 10000;
            if (rand() % 2)
                fillValue = -fillValue;
        } else {
            fillValue = rand() % 2 ? true : false;
        }

        Tensor t_h(cpuPlacement, descriptor);
        t_h.fill(fillValue, stream);
        stream.synchronize();

        if (dt == 0) {
            half *mem = (half *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                half value = mem[i];
                ASSERT_EQ((half)fillValue, value);
            }
        } else if (dt == 1) {
            float *mem = (float *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                float value = mem[i];
                ASSERT_EQ((float)fillValue, value);
            }
        } else if (dt == 2) {
            uint8_t *mem = (uint8_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                uint8_t value = mem[i];
                ASSERT_EQ((uint8_t)fillValue, value);
            }
        } else if (dt == 3) {
            uint16_t *mem = (uint16_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                uint16_t value = mem[i];
                ASSERT_EQ((uint16_t)fillValue, value);
            }
        } else if (dt == 4) {
            uint32_t *mem = (uint32_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                uint32_t value = mem[i];
                ASSERT_EQ((uint32_t)fillValue, value);
            }
        } else if (dt == 5) {
            int8_t *mem = (int8_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                int8_t value = mem[i];
                ASSERT_EQ((int8_t)fillValue, value);
            }
        } else if (dt == 6) {
            int16_t *mem = (int16_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                int16_t value = mem[i];
                ASSERT_EQ((int16_t)fillValue, value);
            }
        } else if (dt == 7) {
            int32_t *mem = (int32_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                int32_t value = mem[i];
                ASSERT_EQ((int32_t)fillValue, value);
            }
        } else if (dt == 8) {
            bool *mem = (bool *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                bool value = mem[i];
                ASSERT_EQ((bool)fillValue, value);
            }
        }
    }
}

TEST(Tensor, FillGpu) {
    srand(time(nullptr));

    Stream stream(0);
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);

    for (uint32_t test = 0; test < 1; ++test) {
        uint32_t numDimensions = 1 + (rand() % 5);
        vector<uint64_t> dimensions;
        uint32_t maxDimensionSize = pow(100000.0, 1.0 / numDimensions);
        uint32_t totalNumElements = 1;
        while (dimensions.size() < numDimensions) {
            dimensions.push_back(1 + (rand() % maxDimensionSize));
            totalNumElements *= dimensions.back();
        }

        DataType dataType;
        uint32_t dt = rand() % 9;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::UINT8;
        else if (dt == 3)
            dataType = DataType::UINT16;
        else if (dt == 4)
            dataType = DataType::UINT32;
        else if (dt == 5)
            dataType = DataType::INT8;
        else if (dt == 6)
            dataType = DataType::INT16;
        else if (dt == 7)
            dataType = DataType::INT32;
        else if (dt == 8)
            dataType = DataType::BOOLEAN;

        TensorDescriptor descriptor(dataType, dimensions);

        float fillValue;
        if (dt < 2) {
            fillValue = (rand() % 100) / (1.0 + (rand() % 50));
            if (rand() % 2)
                fillValue = -fillValue;
        } else if (dt == 2) {
            fillValue = rand() % 100;
        } else if (dt == 3) {
            fillValue = rand() % 1000;
        } else if (dt == 4) {
            fillValue = rand() % 10000;
        } else if (dt == 5) {
            fillValue = rand() % 100;
            if (rand() % 2)
                fillValue = -fillValue;
        } else if (dt == 6) {
            fillValue = rand() % 1000;
            if (rand() % 2)
                fillValue = -fillValue;
        } else if (dt == 7) {
            fillValue = rand() % 10000;
            if (rand() % 2)
                fillValue = -fillValue;
        } else {
            fillValue = rand() % 2 ? true : false;
        }

        Tensor t_h(cpuPlacement, descriptor);
        Tensor t_d = t_h.clone(gpuPlacement);
        t_d.fill(fillValue, stream);
        t_h.copyFromAsync(t_d, stream);
        stream.synchronize();

        if (dt == 0) {
            half *mem = (half *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                half value = mem[i];
                ASSERT_EQ((half)fillValue, value);
            }
        } else if (dt == 1) {
            float *mem = (float *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                float value = mem[i];
                ASSERT_EQ((float)fillValue, value);
            }
        } else if (dt == 2) {
            uint8_t *mem = (uint8_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                uint8_t value = mem[i];
                ASSERT_EQ((uint8_t)fillValue, value);
            }
        } else if (dt == 3) {
            uint16_t *mem = (uint16_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                uint16_t value = mem[i];
                ASSERT_EQ((uint16_t)fillValue, value);
            }
        } else if (dt == 4) {
            uint32_t *mem = (uint32_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                uint32_t value = mem[i];
                ASSERT_EQ((uint32_t)fillValue, value);
            }
        } else if (dt == 5) {
            int8_t *mem = (int8_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                int8_t value = mem[i];
                ASSERT_EQ((int8_t)fillValue, value);
            }
        } else if (dt == 6) {
            int16_t *mem = (int16_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                int16_t value = mem[i];
                ASSERT_EQ((int16_t)fillValue, value);
            }
        } else if (dt == 7) {
            int32_t *mem = (int32_t *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                int32_t value = mem[i];
                ASSERT_EQ((int32_t)fillValue, value);
            }
        } else if (dt == 8) {
            bool *mem = (bool *)t_h.getMemPtr();
            for (uint32_t i = 0; i < totalNumElements; ++i) {
                bool value = mem[i];
                ASSERT_EQ((bool)fillValue, value);
            }
        }
    }
}

TEST(Tensor, MemsetCpu) {
    srand(time(nullptr));

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);

    for (uint32_t test = 0; test < 5; ++test) {
        uint32_t numDimensions = 1 + (rand() % 5);
        vector<uint64_t> dimensions;
        uint32_t maxDimensionSize = pow(100000.0, 1.0 / numDimensions);
        uint32_t totalNumElements = 1;
        while (dimensions.size() < numDimensions) {
            dimensions.push_back(1 + (rand() % maxDimensionSize));
            totalNumElements *= dimensions.back();
        }

        DataType dataType;
        uint32_t dt = rand() % 8;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::UINT8;
        else if (dt == 3)
            dataType = DataType::UINT16;
        else if (dt == 4)
            dataType = DataType::UINT32;
        else if (dt == 5)
            dataType = DataType::INT8;
        else if (dt == 6)
            dataType = DataType::INT16;
        else
            dataType = DataType::INT32;

        TensorDescriptor descriptor(dataType, dimensions);

        int8_t fillValue;
        fillValue = rand() % 20;
        uint64_t numElementToSet = 1 + rand() % totalNumElements;

        Tensor t_h(cpuPlacement, descriptor);
        // First set all elements to a value representing their prior state
        // Then set the desired number of elements, then need to check all elements
        t_h.memset(fillValue + 1);
        t_h.memset(fillValue, numElementToSet);

        int8_t *tMem_h = (int8_t *)t_h.getMemPtr();
        uint64_t totalNumFilledBytes = numElementToSet * (t_h.getArraySizeInBytes() / t_h.getTotalNumElements());
        for (uint64_t i = 0; i < totalNumFilledBytes; ++i) {
            int8_t expected = fillValue;
            if (i >= totalNumFilledBytes)
                expected = fillValue + 1;

            int8_t actual = tMem_h[i];

            if (expected != actual)
                printf("numElementsToSet %ld i %ld fillValue %d, value %d dt %d\n",
                       numElementToSet,
                       i,
                       (int32_t)fillValue,
                       (int32_t)actual,
                       dt);
            ASSERT_EQ((uint32_t)expected, (uint32_t)actual);
        }
    }
}

TEST(Tensor, MemsetAsyncCpu) {
    srand(time(nullptr));

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Stream stream(0);

    for (uint32_t test = 0; test < 5; ++test) {
        uint32_t numDimensions = 1 + (rand() % 5);
        vector<uint64_t> dimensions;
        uint32_t maxDimensionSize = pow(100000.0, 1.0 / numDimensions);
        uint32_t totalNumElements = 1;
        while (dimensions.size() < numDimensions) {
            dimensions.push_back(1 + (rand() % maxDimensionSize));
            totalNumElements *= dimensions.back();
        }

        DataType dataType;
        uint32_t dt = rand() % 8;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::UINT8;
        else if (dt == 3)
            dataType = DataType::UINT16;
        else if (dt == 4)
            dataType = DataType::UINT32;
        else if (dt == 5)
            dataType = DataType::INT8;
        else if (dt == 6)
            dataType = DataType::INT16;
        else
            dataType = DataType::INT32;

        TensorDescriptor descriptor(dataType, dimensions);

        int8_t fillValue;
        fillValue = rand() % 20;
        uint64_t numElementToSet = 1 + rand() % totalNumElements;

        Tensor t_h(cpuPlacement, descriptor);
        // First set all elements to a value representing their prior state
        // Then set the desired number of elements, then need to check all elements
        t_h.memsetAsync(stream, fillValue + 1);
        t_h.memsetAsync(stream, fillValue, numElementToSet);
        stream.synchronize();

        int8_t *tMem_h = (int8_t *)t_h.getMemPtr();
        uint64_t totalNumFilledBytes = numElementToSet * (t_h.getArraySizeInBytes() / t_h.getTotalNumElements());
        for (uint64_t i = 0; i < totalNumFilledBytes; ++i) {
            int8_t expected = fillValue;
            if (i >= totalNumFilledBytes)
                expected = fillValue + 1;

            int8_t actual = tMem_h[i];

            if (expected != actual)
                printf("numElementsToSet %ld i %ld fillValue %d, value %d dt %d\n",
                       numElementToSet,
                       i,
                       (int32_t)fillValue,
                       (int32_t)actual,
                       dt);
            ASSERT_EQ((uint32_t)expected, (uint32_t)actual);
        }
    }
}

TEST(Tensor, ClearCpu) {
    srand(time(nullptr));

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);

    for (uint32_t test = 0; test < 5; ++test) {
        uint32_t numDimensions = 1 + (rand() % 5);
        vector<uint64_t> dimensions;
        uint32_t maxDimensionSize = pow(100000.0, 1.0 / numDimensions);
        uint32_t totalNumElements = 1;
        while (dimensions.size() < numDimensions) {
            dimensions.push_back(1 + (rand() % maxDimensionSize));
            totalNumElements *= dimensions.back();
        }

        DataType dataType;
        uint32_t dt = rand() % 8;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::UINT8;
        else if (dt == 3)
            dataType = DataType::UINT16;
        else if (dt == 4)
            dataType = DataType::UINT32;
        else if (dt == 5)
            dataType = DataType::INT8;
        else if (dt == 6)
            dataType = DataType::INT16;
        else
            dataType = DataType::INT32;

        TensorDescriptor descriptor(dataType, dimensions);

        int8_t fillValue;
        fillValue = rand() % 20;
        uint64_t numElementToSet = 1 + rand() % totalNumElements;

        Tensor t_h(cpuPlacement, descriptor);
        // First set all elements to a value representing their prior state
        t_h.memset(12);
        t_h.memset(0);

        int8_t *tMem_h = (int8_t *)t_h.getMemPtr();
        uint64_t totalNumFilledBytes = t_h.getArraySizeInBytes();
        for (uint64_t i = 0; i < totalNumFilledBytes; ++i) {
            int8_t expected = 0;
            int8_t actual = tMem_h[i];
            if (expected != actual)
                printf("numElementsToSet %ld i %ld fillValue %d, value %d dt %d\n",
                       numElementToSet,
                       i,
                       (int32_t)fillValue,
                       (int32_t)actual,
                       dt);
            ASSERT_EQ((uint32_t)expected, (uint32_t)actual);
        }
    }
}
TEST(Tensor, ClearAsyncCpu) {
    srand(time(nullptr));

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Stream stream(0);

    for (uint32_t test = 0; test < 5; ++test) {
        uint32_t numDimensions = 1 + (rand() % 5);
        vector<uint64_t> dimensions;
        uint32_t maxDimensionSize = pow(100000.0, 1.0 / numDimensions);
        uint32_t totalNumElements = 1;
        while (dimensions.size() < numDimensions) {
            dimensions.push_back(1 + (rand() % maxDimensionSize));
            totalNumElements *= dimensions.back();
        }

        DataType dataType;
        uint32_t dt = rand() % 8;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::UINT8;
        else if (dt == 3)
            dataType = DataType::UINT16;
        else if (dt == 4)
            dataType = DataType::UINT32;
        else if (dt == 5)
            dataType = DataType::INT8;
        else if (dt == 6)
            dataType = DataType::INT16;
        else
            dataType = DataType::INT32;

        TensorDescriptor descriptor(dataType, dimensions);

        int8_t fillValue;
        fillValue = rand() % 20;
        uint64_t numElementToSet = 1 + rand() % totalNumElements;

        Tensor t_h(cpuPlacement, descriptor);
        // First set all elements to a value representing their prior state
        t_h.memset(12);
        t_h.memsetAsync(stream, 0);
        stream.synchronize();

        int8_t *tMem_h = (int8_t *)t_h.getMemPtr();
        uint64_t totalNumFilledBytes = t_h.getArraySizeInBytes();
        for (uint64_t i = 0; i < totalNumFilledBytes; ++i) {
            int8_t expected = 0;
            int8_t actual = tMem_h[i];
            if (expected != actual)
                printf("numElementsToSet %ld i %ld fillValue %d, value %d dt %d\n",
                       numElementToSet,
                       i,
                       (int32_t)fillValue,
                       (int32_t)actual,
                       dt);
            ASSERT_EQ((uint32_t)expected, (uint32_t)actual);
        }
    }
}

TEST(Tensor, MemsetAsyncGpu) {
    srand(time(nullptr));

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);

    for (uint32_t test = 0; test < 5; ++test) {
        uint32_t numDimensions = 1 + (rand() % 5);
        vector<uint64_t> dimensions;
        uint32_t maxDimensionSize = pow(100000.0, 1.0 / numDimensions);
        uint32_t totalNumElements = 1;
        while (dimensions.size() < numDimensions) {
            dimensions.push_back(1 + (rand() % maxDimensionSize));
            totalNumElements *= dimensions.back();
        }

        DataType dataType;
        uint32_t dt = rand() % 8;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::UINT8;
        else if (dt == 3)
            dataType = DataType::UINT16;
        else if (dt == 4)
            dataType = DataType::UINT32;
        else if (dt == 5)
            dataType = DataType::INT8;
        else if (dt == 6)
            dataType = DataType::INT16;
        else
            dataType = DataType::INT32;

        TensorDescriptor descriptor(dataType, dimensions);

        int8_t fillValue;
        fillValue = rand() % 20;
        uint64_t numElementToSet = 1 + rand() % totalNumElements;

        Tensor t_h(cpuPlacement, descriptor);
        Tensor t_d = t_h.clone(gpuPlacement);
        // First set all elements to a value representing their prior state
        // Then set the desired number of elements, then need to check all elements
        t_d.memsetAsync(stream, fillValue + 1);
        t_d.memsetAsync(stream, fillValue, numElementToSet);
        t_h.copyFromAsync(t_d, stream);
        stream.synchronize();

        int8_t *tMem_h = (int8_t *)t_h.getMemPtr();
        uint64_t totalNumFilledBytes = numElementToSet * (t_h.getArraySizeInBytes() / t_h.getTotalNumElements());
        for (uint64_t i = 0; i < totalNumFilledBytes; ++i) {
            int8_t expected = fillValue;
            if (i >= totalNumFilledBytes)
                expected = fillValue + 1;

            int8_t actual = tMem_h[i];

            if (expected != actual)
                printf("numElementsToSet %ld i %ld fillValue %d, value %d dt %d\n",
                       numElementToSet,
                       i,
                       (int32_t)fillValue,
                       (int32_t)actual,
                       dt);
            ASSERT_EQ((uint32_t)expected, (uint32_t)actual);
        }
    }
}

TEST(Tensor, ClearAsyncGpu) {
    srand(time(nullptr));

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU);
    Stream stream(0);

    for (uint32_t test = 0; test < 5; ++test) {
        uint32_t numDimensions = 1 + (rand() % 5);
        vector<uint64_t> dimensions;
        uint32_t maxDimensionSize = pow(100000.0, 1.0 / numDimensions);
        uint32_t totalNumElements = 1;
        while (dimensions.size() < numDimensions) {
            dimensions.push_back(1 + (rand() % maxDimensionSize));
            totalNumElements *= dimensions.back();
        }

        DataType dataType;
        uint32_t dt = rand() % 8;
        if (dt == 0)
            dataType = DataType::FP16;
        else if (dt == 1)
            dataType = DataType::FP32;
        else if (dt == 2)
            dataType = DataType::UINT8;
        else if (dt == 3)
            dataType = DataType::UINT16;
        else if (dt == 4)
            dataType = DataType::UINT32;
        else if (dt == 5)
            dataType = DataType::INT8;
        else if (dt == 6)
            dataType = DataType::INT16;
        else
            dataType = DataType::INT32;

        TensorDescriptor descriptor(dataType, dimensions);

        Tensor t_h(cpuPlacement, descriptor);
        Tensor t_d = t_h.clone(gpuPlacement);
        // First set all elements to a value representing their prior state
        // Then set the desired number of elements, then need to check all elements
        t_d.memsetAsync(stream, 9);
        t_d.memsetAsync(stream, 0);
        t_h.copyFromAsync(t_d, stream);
        stream.synchronize();

        int8_t *tMem_h = (int8_t *)t_h.getMemPtr();
        uint64_t totalNumFilledBytes = t_h.getArraySizeInBytes();
        for (uint64_t i = 0; i < totalNumFilledBytes; ++i) {
            int8_t expected = 0;
            int8_t actual = tMem_h[i];
            ASSERT_EQ((uint32_t)expected, (uint32_t)actual);
        }
    }
}

// memsetElementsAsync sets exactly the requested element range, in storage order, and nothing either side of it.
static void expectMemsetElementsRange(TensorPlacement placement) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Stream stream(0);
    const uint64_t rows = 7;
    const uint64_t cols = 5;
    const uint64_t first = 2 * cols;  // rows 2..4
    const uint64_t count = 3 * cols;
    for (DataType dataType : {DataType::FP16, DataType::FP32, DataType::UINT8, DataType::FP64}) {
        Tensor t(placement, TensorDescriptor(dataType, {rows, cols}));
        t.memsetAsync(stream, 9);
        t.memsetElementsAsync(stream, 0, first, count);
        t.memsetElementsAsync(stream, 3, first, 0);  // an empty range changes nothing
        Tensor t_h = placement.getMemDevice() == TensorPlacement::MemDevices::CPU ? t : t.clone(cpuPlacement);
        if (placement.getMemDevice() != TensorPlacement::MemDevices::CPU)
            t_h.copyFromAsync(t, stream);
        stream.synchronize();

        const uint64_t elementBytes = t.getArraySizeInBytes() / t.getTotalNumElements();
        const int8_t *bytes = static_cast<const int8_t *>(t_h.getMemPtr());
        for (uint64_t i = 0; i < t.getArraySizeInBytes(); ++i) {
            const uint64_t element = i / elementBytes;
            const int8_t expected = element >= first && element < first + count ? 0 : 9;
            ASSERT_EQ(bytes[i], expected) << "byte " << i << " element " << element;
        }

        EXPECT_THROW(t.memsetElementsAsync(stream, 0, rows * cols - 2, 3), std::invalid_argument);
        EXPECT_THROW(t.memsetElementsAsync(stream, 0, rows * cols + 1, 0), std::invalid_argument);
    }
}

TEST(Tensor, MemsetElementsAsyncCpu) { expectMemsetElementsRange(TensorPlacement(TensorPlacement::MemDevices::CPU)); }

TEST(Tensor, MemsetElementsAsyncGpu) { expectMemsetElementsRange(TensorPlacement(TensorPlacement::MemDevices::GPU, 0)); }

// copyElementsFromAsync copies exactly the first numElements, between any two placements, and nothing after them.
TEST(Tensor, CopyElementsFromAsyncCopiesOnlyThePrefix) {
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    const uint64_t elements = 37;
    const uint64_t prefix = 23;

    Tensor source_h(cpu, TensorDescriptor(DataType::FP32, {elements}));
    for (uint64_t i = 0; i < elements; ++i)
        source_h.getMemPtr<float>()[i] = static_cast<float>(i) + 0.5f;
    Tensor source_d = source_h.clone(gpu);
    source_d.copyFromAsync(source_h, stream);

    for (const TensorPlacement& from : {cpu, gpu}) {
        for (const TensorPlacement& to : {cpu, gpu}) {
            const Tensor& source = from == cpu ? source_h : source_d;
            Tensor destination(to, TensorDescriptor(DataType::FP32, {elements}));
            destination.memsetAsync(stream, 0);
            destination.copyElementsFromAsync(source, prefix, stream);
            Tensor result = destination.clone(cpu);
            result.copyFromAsync(destination, stream);
            stream.synchronize();
            for (uint64_t i = 0; i < elements; ++i) {
                const float expected = i < prefix ? static_cast<float>(i) + 0.5f : 0.0f;
                ASSERT_EQ(result.getMemPtr<float>()[i], expected) << "element " << i;
            }
        }
    }

    Tensor shorter(gpu, TensorDescriptor(DataType::FP32, {prefix - 1}));
    EXPECT_THROW(shorter.copyElementsFromAsync(source_d, prefix, stream), std::invalid_argument);
    Tensor halves(gpu, TensorDescriptor(DataType::FP16, {elements}));
    EXPECT_THROW(halves.copyElementsFromAsync(source_d, prefix, stream), std::invalid_argument);
    stream.synchronize();
}


namespace {

// Fills a tensor of each placement with value and expects every element to be Thor's float -> integer rule applied to
// the double (ThorLowPrecision::toIntegerSaturating, the rule TypeConverter follows): truncate toward zero, saturate,
// and NaN as PTX documents for an FP64 source (the minimum when signed, 2^(N-1) when unsigned, clamped to 8 / 16 bits).
template <typename T>
void expectIntegerFillFollowsTheRule(DataType dataType, double value) {
    Stream stream(0);
    const uint64_t elements = 37;
    const T expected = ThorLowPrecision::toIntegerSaturating<T>(value);
    for (const TensorPlacement placement :
         {TensorPlacement(TensorPlacement::MemDevices::CPU), TensorPlacement(TensorPlacement::MemDevices::GPU, 0)}) {
        Tensor tensor(placement, TensorDescriptor(dataType, {elements}));
        tensor.fill(value, stream);
        Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), TensorDescriptor(dataType, {elements}));
        host.copyFromAsync(tensor, stream);
        stream.synchronize();
        const auto *mem = static_cast<const uint8_t *>(host.getMemPtr<void>());
        for (uint64_t i = 0; i < elements; ++i) {
            T got;
            memcpy(&got, mem + i * sizeof(T), sizeof(T));
            EXPECT_EQ(got, expected) << TensorDescriptor::getElementTypeName(dataType)
                                     << (placement.getMemDevice() == TensorPlacement::MemDevices::CPU ? " cpu" : " gpu") << " fill of "
                                     << value << ", element " << i;
        }
    }
}

}  // namespace

TEST(Tensor, FillIntegerTypesTruncatesAndSaturatesOnCpuAndGpu) {
    const double values[] = {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(),
                             1e30,
                             -1e30,
                             300.75,
                             -300.75,
                             70000.5,
                             -70000.5,
                             3e9,
                             -3e9,
                             1e19,
                             -1.5,
                             2.9,
                             -0.0,
                             0.0};
    for (const double value : values) {
        expectIntegerFillFollowsTheRule<int8_t>(DataType::INT8, value);
        expectIntegerFillFollowsTheRule<int16_t>(DataType::INT16, value);
        expectIntegerFillFollowsTheRule<int32_t>(DataType::INT32, value);
        expectIntegerFillFollowsTheRule<int64_t>(DataType::INT64, value);
        expectIntegerFillFollowsTheRule<uint8_t>(DataType::UINT8, value);
        expectIntegerFillFollowsTheRule<uint16_t>(DataType::UINT16, value);
        expectIntegerFillFollowsTheRule<uint32_t>(DataType::UINT32, value);
        expectIntegerFillFollowsTheRule<uint64_t>(DataType::UINT64, value);
    }
}

// fillRandom refuses a range its element type cannot hold, or a NaN bound, on either placement; the edges of each type
// are accepted (integer bounds by the value they truncate to).
TEST(Tensor, FillRandomRefusesARangeOutsideTheElementType) {
    Stream stream(0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    struct Case {
        DataType dataType;
        double minValue;
        double maxValue;
        bool accepted;
    };
    const Case cases[] = {
        {DataType::INT8, -128.0, 127.0, true},
        {DataType::INT8, -128.9, 127.9, true},
        {DataType::INT8, -129.0, 0.0, false},
        {DataType::INT8, 0.0, 128.0, false},
        {DataType::INT16, -32768.0, 32767.0, true},
        {DataType::INT16, 0.0, 32768.0, false},
        {DataType::INT32, -2147483648.0, 2147483647.0, true},
        {DataType::INT32, -2147483649.0, 0.0, false},
        {DataType::INT64, -9223372036854775808.0, 9223372036854774784.0, true},
        {DataType::INT64, 0.0, 9223372036854775808.0, false},
        {DataType::UINT8, -0.5, 255.9, true},
        {DataType::UINT8, -1.0, 10.0, false},
        {DataType::UINT16, 0.0, 65536.0, false},
        {DataType::UINT32, 0.0, 4294967295.0, true},
        {DataType::UINT32, 0.0, 4294967296.0, false},
        {DataType::UINT64, 0.0, 18446744073709549568.0, true},
        {DataType::UINT64, 0.0, 18446744073709551616.0, false},
        {DataType::FP8_E4M3, -448.0, 448.0, true},
        {DataType::FP8_E4M3, -449.0, 0.0, false},
        {DataType::FP8_E5M2, 0.0, 60000.0, false},
        {DataType::FP16, -65504.0, 65504.0, true},
        {DataType::FP16, 0.0, 65520.0, false},
        {DataType::BF16, -1e38, 1e38, true},
        {DataType::BF16, 0.0, 1e39, false},
        {DataType::FP32, 0.0, inf, false},
        {DataType::FP64, -1e300, 1e300, true},
        {DataType::FP64, -inf, 0.0, false},
        {DataType::FP32, nan, 1.0, false},
        {DataType::INT32, 0.0, nan, false},
        {DataType::BOOLEAN, -5.0, 5.0, true},
    };
    for (const TensorPlacement placement :
         {TensorPlacement(TensorPlacement::MemDevices::CPU), TensorPlacement(TensorPlacement::MemDevices::GPU, 0)}) {
        for (const Case &c : cases) {
            Tensor tensor(placement, TensorDescriptor(c.dataType, {33}));
            const std::string what = TensorDescriptor::getElementTypeName(c.dataType) + " [" + std::to_string(c.minValue) + ", " +
                                     std::to_string(c.maxValue) +
                                     (placement.getMemDevice() == TensorPlacement::MemDevices::CPU ? "] cpu" : "] gpu");
            SCOPED_TRACE(what);
            if (c.accepted)
                EXPECT_NO_THROW(tensor.fillRandom(c.minValue, c.maxValue, stream));
            else
                EXPECT_THROW(tensor.fillRandom(c.minValue, c.maxValue, stream), std::invalid_argument);
            stream.synchronize();
        }
    }
}

// Block-scaled FP8 state travels inside the tensor: a copy carries its scales, a matrix carries its copies and the
// requests for them, and every handle of the tensor has them (they belong to the allocation); a clone, a new
// allocation, has none.
TEST(TensorFp8Blocks, ScalesCopiesAndRequestsBelongToTheAllocation) {
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Tensor matrix(cpuPlacement, TensorDescriptor(DataType::BF16, {64, 96}));
    const Tensor otherHandle = matrix;
    const Fp8BlockCopyKey rows{true, DataType::FP8_E4M3};
    const Fp8BlockCopyKey columns{false, DataType::FP8_E4M3};

    EXPECT_TRUE(otherHandle.getFp8BlockCopyRequests().empty());
    matrix.requestFp8BlockCopies({rows});
    matrix.requestFp8BlockCopies({columns});
    EXPECT_EQ(otherHandle.getFp8BlockCopyRequests(), (std::set<Fp8BlockCopyKey>{rows, columns}));

    Tensor copy(cpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {64, 96}));
    EXPECT_FALSE(copy.hasFp8BlockScales());
    EXPECT_THROW((void)copy.getFp8BlockScales(), std::runtime_error);
    EXPECT_THROW(matrix.setFp8BlockCopy(copy), std::invalid_argument) << "a copy carries its scales";
    const Tensor scales(cpuPlacement, TensorDescriptor(DataType::UINT8, {384}));
    copy.setFp8BlockScales(true, scales);
    EXPECT_TRUE(copy.hasFp8BlockScales());
    EXPECT_TRUE(copy.fp8BlocksRunAlongRows());
    EXPECT_TRUE(copy.getFp8BlockScales() == scales);

    matrix.setFp8BlockCopy(copy);
    ASSERT_TRUE(otherHandle.getFp8BlockCopy(rows).has_value());
    EXPECT_TRUE(otherHandle.getFp8BlockCopy(rows).value() == copy);
    EXPECT_TRUE(otherHandle.getFp8BlockCopy(rows)->getFp8BlockScales() == scales);
    EXPECT_FALSE(otherHandle.getFp8BlockCopy(columns).has_value());
    EXPECT_FALSE(matrix.clone().getFp8BlockCopy(rows).has_value());

    // A tensor whose values are released keeps its identity, its descriptor and its copies on every handle.
    EXPECT_FALSE(otherHandle.valuesReleased());
    matrix.releaseValues();
    EXPECT_TRUE(otherHandle.valuesReleased());
    EXPECT_TRUE(otherHandle == matrix);
    EXPECT_EQ(otherHandle.getDimensions(), (std::vector<uint64_t>{64, 96}));
    ASSERT_TRUE(otherHandle.getFp8BlockCopy(rows).has_value());
    EXPECT_FALSE(otherHandle.getFp8BlockCopy(rows)->valuesReleased());
    EXPECT_ANY_THROW((void)otherHandle.getMemPtr<void>());
    matrix.releaseValues();  // again: nothing to do

    // Scales are of an FP8 matrix and are UINT8; a copy has its matrix's dimensions.
    EXPECT_THROW(matrix.setFp8BlockScales(true, scales), std::invalid_argument);
    EXPECT_THROW(copy.setFp8BlockScales(true, Tensor(cpuPlacement, TensorDescriptor(DataType::FP32, {384}))), std::invalid_argument);
    Tensor wrongShape(cpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {64, 32}));
    wrongShape.setFp8BlockScales(false, scales);
    EXPECT_THROW(matrix.setFp8BlockCopy(wrongShape), std::invalid_argument);
    EXPECT_THROW(Tensor(cpuPlacement, TensorDescriptor(DataType::BF16, {64})).requestFp8BlockCopies({rows}), std::invalid_argument);

    // A [batch, tokens, features] tensor's copies are of its matrix, its leading dimensions together:
    // [batch * tokens, features].
    Tensor tokens(cpuPlacement, TensorDescriptor(DataType::BF16, {4, 16, 96}));
    EXPECT_EQ(fp8BlockMatrixDimensions(tokens.getDimensions()), (std::vector<uint64_t>{64, 96}));
    tokens.requestFp8BlockCopies({rows});
    EXPECT_EQ(tokens.getFp8BlockCopyRequests(), (std::set<Fp8BlockCopyKey>{rows}));
    Tensor sameShape(cpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {4, 16, 96}));
    EXPECT_THROW(sameShape.setFp8BlockScales(true, scales), std::invalid_argument) << "a copy is a matrix";
    EXPECT_THROW(tokens.setFp8BlockCopy(wrongShape), std::invalid_argument);
    tokens.setFp8BlockCopy(copy);
    EXPECT_TRUE(tokens.getFp8BlockCopy(rows).has_value());
}

// A tensor-scaled FP16 copy (Fp16TensorScale.h) travels on its matrix's tensor as an FP8 copy does, under the key
// {along rows, FP16}: an FP16 matrix carrying its scale, 4 UINT32, in place of block scales.
TEST(TensorFp8Blocks, ATensorScaledFp16CopyCarriesItsScale) {
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    Tensor matrix(cpuPlacement, TensorDescriptor(DataType::FP32, {4, 8, 16}));
    const Fp8BlockCopyKey key{true, DataType::FP16};
    Tensor copy(cpuPlacement, TensorDescriptor(DataType::FP16, {32, 16}));
    EXPECT_THROW(copy.setFp8BlockScales(true, Tensor(cpuPlacement, TensorDescriptor(DataType::UINT8, {4}))), std::invalid_argument);
    EXPECT_THROW(copy.setFp8BlockScales(true, Tensor(cpuPlacement, TensorDescriptor(DataType::UINT32, {8}))), std::invalid_argument);
    EXPECT_THROW(copy.setFp8BlockScales(false, Tensor(cpuPlacement, TensorDescriptor(DataType::UINT32, {4}))), std::invalid_argument)
        << "it has no direction: it is kept as the copy along rows";
    EXPECT_FALSE(copy.hasFp8BlockScales());
    const Tensor scale(cpuPlacement, TensorDescriptor(DataType::UINT32, {4}));
    copy.setFp8BlockScales(true, scale);
    EXPECT_TRUE(copy.fp8BlocksRunAlongRows());
    matrix.requestFp8BlockCopies({key});
    EXPECT_EQ(matrix.getFp8BlockCopyRequests(), (std::set<Fp8BlockCopyKey>{key}));
    matrix.setFp8BlockCopy(copy);
    ASSERT_TRUE(matrix.getFp8BlockCopy(key).has_value());
    EXPECT_TRUE(matrix.getFp8BlockCopy(key).value() == copy);
    EXPECT_TRUE(matrix.getFp8BlockCopy(key)->getFp8BlockScales() == scale);
    EXPECT_FALSE(matrix.getFp8BlockCopy(Fp8BlockCopyKey{true, DataType::FP8_E4M3}).has_value());
    // A rank-3 FP16 tensor is no copy: a copy is its matrix.
    Tensor sameShape(cpuPlacement, TensorDescriptor(DataType::FP16, {4, 8, 16}));
    EXPECT_THROW(sameShape.setFp8BlockScales(true, scale), std::invalid_argument);
}
