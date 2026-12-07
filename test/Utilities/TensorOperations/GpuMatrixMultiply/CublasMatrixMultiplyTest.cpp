#include <optional>
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include "test/Utilities/TensorOperations/GpuMatrixMultiply/MatrixMultiplyTestHelper.h"

#include "gtest/gtest.h"
#include "omp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "Utilities/Expression/CudaHelpers.h"

using std::string;

using namespace ThorImplementation;

static inline void checkCudaErrors(cudaError_t cudaStatus) {
    if (cudaStatus != cudaSuccess) {
        printf("cudaStatus == %d; %s\n", cudaStatus, cudaGetErrorString(cudaStatus));
        fflush(stdout);
    }
    assert(cudaStatus == cudaSuccess);
}

TEST(CublasMatrixMultiply, ChooseOptimalMatrixMultiplyKernelWorksFP32) {
    srand(time(nullptr));

    ScopedGpu scopedGpu(0);
    Stream stream(0);

    for (uint64_t i = 0; i < 1; ++i) {
        bool transposeA = rand() % 2;
        bool transposeB = rand() % 2;

        uint64_t rowsA = 128 + (rand() % 1500);
        uint64_t colsA = 128 + (rand() % 1500);
        uint64_t rowsB = 128 + (rand() % 1500);
        uint64_t colsB = 128 + (rand() % 1500);

        // Now make the operation legal
        if (!transposeA && !transposeB)
            rowsB = colsA;
        if (!transposeA && transposeB)
            colsB = colsA;
        if (transposeA && !transposeB)
            rowsB = rowsA;
        if (transposeA && transposeB)
            colsB = rowsA;

        uint64_t ldA = colsA;
        uint64_t ldB = colsB;
        uint64_t ldC = transposeB == false ? colsB : rowsB;
        bool useLdVersion = false;
        if (rand() % 2) {
            useLdVersion = true;
            ldA += rand() % 10;
            ldB += rand() % 10;
            ldC += rand() % 10;
        }

        uint64_t rowsC = transposeA == false ? rowsA : colsA;
        uint64_t colsC = transposeB == false ? colsB : rowsB;

        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

        TensorDescriptor ADescriptor(DataType::FP32, {rowsA, ldA});
        TensorDescriptor BDescriptor(DataType::FP32, {rowsB, ldB});
        TensorDescriptor CDescriptor(DataType::FP32, {rowsC, ldC});

        Tensor A(cpuPlacement, ADescriptor);
        Tensor B(cpuPlacement, BDescriptor);
        Tensor C(cpuPlacement, CDescriptor);
        Tensor A_d(gpuPlacement, ADescriptor);
        Tensor B_d(gpuPlacement, BDescriptor);
        Tensor C_d(gpuPlacement, CDescriptor);
        Tensor C_gpu_h(cpuPlacement, CDescriptor);

        float *AMem = (float *)A.getMemPtr();
        for (uint64_t row = 0; row < rowsA; ++row) {
            for (uint64_t col = 0; col < colsA; ++col) {
                AMem[row * ldA + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *BMem = (float *)B.getMemPtr();
        for (uint64_t row = 0; row < rowsB; ++row) {
            for (uint64_t col = 0; col < colsB; ++col) {
                BMem[row * ldB + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *CMem = (float *)C.getMemPtr();
        for (uint64_t row = 0; row < rowsC; ++row) {
            for (uint64_t col = 0; col < colsC; ++col) {
                CMem[row * ldC + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }

        // printf("\n\nA:\n");
        // printMatrix(AMem, rowsA, colsA, ldA);
        // printf("\n\nB:\n");
        // printMatrix(BMem, colsA, colsB, ldB);
        // printf("\n\nC before:\n");
        // printMatrix(CMem, colsA, colsB, ldC);

        // CublasLt currently takes D = Alpha*(AB) + Beta*(AB+C), I believe this is a bug, will try to get it fixed. Until then no
        // accumulate.
        bool accumulate = rand() % 2 ? true : false;
        bool negate = rand() % 2 ? true : false;

        verifyOperationIsLegal(rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB);

        if (useLdVersion)
            CublasMatrixMultiply::instance().chooseOptimalMatrixMultiplyKernel(
                0, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB, DataType::FP32, false);
        else
            CublasMatrixMultiply::instance().chooseOptimalMatrixMultiplyKernel(
                0, rowsA, colsA, rowsB, colsB, transposeA, transposeB, DataType::FP32, false);

        bool useWorkspace = rand() % 2;

        std::optional<Tensor> workspace_d;

        if (useWorkspace) {
            bool kernelWillRunOnGpu;
            uint64_t workspaceSizeInBytes;
            if (useLdVersion) {
                workspaceSizeInBytes =
                    CublasMatrixMultiply::instance().getMatrixMultiplyWorkspaceSizeInBytes(0,
                                                                                           rowsA,
                                                                                           colsA,
                                                                                           rowsB,
                                                                                           colsB,
                                                                                           ldA,
                                                                                           ldB,
                                                                                           ldC,
                                                                                           transposeA,
                                                                                           transposeB,
                                                                                           DataType::FP32,
                                                                                           kernelWillRunOnGpu);
            } else {
                workspaceSizeInBytes = CublasMatrixMultiply::instance().getMatrixMultiplyWorkspaceSizeInBytes(
                    0, rowsA, colsA, rowsB, colsB, transposeA, transposeB, DataType::FP32, kernelWillRunOnGpu);
            }
            assert(kernelWillRunOnGpu);

            if (workspaceSizeInBytes > 0) {
                TensorDescriptor workspaceDescriptor(DataType::UINT8, {workspaceSizeInBytes});
                workspace_d = Tensor(gpuPlacement, workspaceDescriptor);
            }
        }

        A_d.copyFromAsync(A, stream);
        B_d.copyFromAsync(B, stream);
        C_d.copyFromAsync(C, stream);
        stream.synchronize();

        std::jthread cpuWorker(matrixMultiplyCpu,
                              (float *)A.getMemPtr(),
                              (float *)B.getMemPtr(),
                              (float *)C.getMemPtr(),
                              rowsA,
                              colsA,
                              rowsB,
                              colsB,
                              ldA,
                              ldB,
                              ldC,
                              transposeA,
                              transposeB,
                              accumulate,
                              negate);

        CublasMatrixMultiply::instance().multiply(A_d,
                                                  B_d,
                                                  C_d,
                                                  workspace_d,
                                                  rowsA,
                                                  colsA,
                                                  rowsB,
                                                  colsB,
                                                  transposeA,
                                                  transposeB,
                                                  accumulate,
                                                  negate,
                                                  DataType::FP32,
                                                  stream);

        C_gpu_h.copyFromAsync(C_d, stream);
        stream.synchronize();

        cpuWorker.join();

        float maxDiff = transposeA == false ? colsA * 0.0001 : rowsA * 0.0001;

        float *CMemGpu = (float *)C_gpu_h.getMemPtr();

        // printf("\n\nCPU C:\n");
        // printMatrix(CMem, rowsA, colsB, ldC);
        // printf("\n\nGPU C:\n");
        // printMatrix(CMemGpu, rowsA, colsB, ldC);

        for (uint64_t i = 0; i < rowsC; ++i) {
            for (uint64_t j = 0; j < colsC; ++j) {
                float diff = abs(CMem[i * ldC + j] - CMemGpu[i * ldC + j]);

                if (diff >= maxDiff) {
                    printf("arows %ld acols %ld brows %ld bcols %ld transposeA %i transposeB %i\n",
                           rowsA,
                           colsA,
                           rowsB,
                           colsB,
                           transposeA,
                           transposeB);
                    printf("row %ld col %ld : CPU %f vs %f GPU\n", i, j, CMem[i * ldC + j], CMemGpu[i * ldC + j]);
                    fflush(stdout);
                }
                ASSERT_LT(diff, maxDiff);
            }
        }
    }
}

TEST(CublasMatrixMultiply, ChooseOptimalMatrixMultiplyKernelWorksFP16) {
    srand(time(nullptr));

    ScopedGpu scopedGpu(0);
    Stream stream(0);

    for (uint64_t i = 0; i < 1; ++i) {
        bool transposeA = rand() % 2;
        bool transposeB = rand() % 2;

        uint64_t rowsA = 128 + (rand() % 1500);
        uint64_t colsA = 128 + (rand() % 1500);
        uint64_t rowsB = 128 + (rand() % 1500);
        uint64_t colsB = 128 + (rand() % 1500);

        // Now make the operation legal
        if (!transposeA && !transposeB)
            rowsB = colsA;
        if (!transposeA && transposeB)
            colsB = colsA;
        if (transposeA && !transposeB)
            rowsB = rowsA;
        if (transposeA && transposeB)
            colsB = rowsA;

        uint64_t ldA = colsA;
        uint64_t ldB = colsB;
        uint64_t ldC = transposeB == false ? colsB : rowsB;
        bool useLdVersion = false;
        if (rand() % 2) {
            useLdVersion = true;
            ldA += rand() % 10;
            ldB += rand() % 10;
            ldC += rand() % 10;
        }

        uint64_t rowsC = transposeA == false ? rowsA : colsA;
        uint64_t colsC = transposeB == false ? colsB : rowsB;

        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

        TensorDescriptor ADescriptor(DataType::FP16, {rowsA, ldA});
        TensorDescriptor BDescriptor(DataType::FP16, {rowsB, ldB});
        TensorDescriptor CDescriptor(DataType::FP16, {rowsC, ldC});

        Tensor A(cpuPlacement, ADescriptor);
        Tensor B(cpuPlacement, BDescriptor);
        Tensor C(cpuPlacement, CDescriptor);
        Tensor A_d(gpuPlacement, ADescriptor);
        Tensor B_d(gpuPlacement, BDescriptor);
        Tensor C_d(gpuPlacement, CDescriptor);
        Tensor C_gpu_h(cpuPlacement, CDescriptor);

        half *AMem = (half *)A.getMemPtr();
        for (uint64_t row = 0; row < rowsA; ++row) {
            for (uint64_t col = 0; col < colsA; ++col) {
                AMem[row * ldA + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *BMem = (half *)B.getMemPtr();
        for (uint64_t row = 0; row < rowsB; ++row) {
            for (uint64_t col = 0; col < colsB; ++col) {
                BMem[row * ldB + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *CMem = (half *)C.getMemPtr();
        for (uint64_t row = 0; row < rowsC; ++row) {
            for (uint64_t col = 0; col < colsC; ++col) {
                CMem[row * ldC + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }

        // printf("\n\nA:\n");
        // printMatrix(AMem, rowsA, colsA, ldA);
        // printf("\n\nB:\n");
        // printMatrix(BMem, colsA, colsB, ldB);
        // printf("\n\nC before:\n");
        // printMatrix(CMem, colsA, colsB, ldC);

        // CublasLt currently takes D = Alpha*(AB) + Beta*(AB+C), I believe this is a bug, will try to get it fixed. Until then no
        // accumulate.
        bool accumulate = rand() % 2 ? true : false;
        bool negate = rand() % 2 ? true : false;

        verifyOperationIsLegal(rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB);

        if (useLdVersion)
            CublasMatrixMultiply::instance().chooseOptimalMatrixMultiplyKernel(
                0, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB, DataType::FP16, false);
        else
            CublasMatrixMultiply::instance().chooseOptimalMatrixMultiplyKernel(
                0, rowsA, colsA, rowsB, colsB, transposeA, transposeB, DataType::FP16, false);

        bool useWorkspace = rand() % 2;

        std::optional<Tensor> workspace_d;

        if (useWorkspace) {
            bool kernelWillRunOnGpu;
            uint64_t workspaceSizeInBytes;
            if (useLdVersion) {
                workspaceSizeInBytes =
                    CublasMatrixMultiply::instance().getMatrixMultiplyWorkspaceSizeInBytes(0,
                                                                                           rowsA,
                                                                                           colsA,
                                                                                           rowsB,
                                                                                           colsB,
                                                                                           ldA,
                                                                                           ldB,
                                                                                           ldC,
                                                                                           transposeA,
                                                                                           transposeB,
                                                                                           DataType::FP16,
                                                                                           kernelWillRunOnGpu);
            } else {
                workspaceSizeInBytes = CublasMatrixMultiply::instance().getMatrixMultiplyWorkspaceSizeInBytes(
                    0, rowsA, colsA, rowsB, colsB, transposeA, transposeB, DataType::FP16, kernelWillRunOnGpu);
            }
            assert(kernelWillRunOnGpu);

            if (workspaceSizeInBytes > 0) {
                TensorDescriptor workspaceDescriptor(DataType::UINT8, {workspaceSizeInBytes});
                workspace_d = Tensor(gpuPlacement, workspaceDescriptor);
            }
        }

        A_d.copyFromAsync(A, stream);
        B_d.copyFromAsync(B, stream);
        C_d.copyFromAsync(C, stream);
        stream.synchronize();

        std::jthread cpuWorker(matrixMultiplyCpuHalf,
                              (half *)A.getMemPtr(),
                              (half *)B.getMemPtr(),
                              (half *)C.getMemPtr(),
                              rowsA,
                              colsA,
                              rowsB,
                              colsB,
                              ldA,
                              ldB,
                              ldC,
                              transposeA,
                              transposeB,
                              accumulate,
                              negate);

        CublasMatrixMultiply::instance().multiply(A_d,
                                                  B_d,
                                                  C_d,
                                                  workspace_d,
                                                  rowsA,
                                                  colsA,
                                                  rowsB,
                                                  colsB,
                                                  transposeA,
                                                  transposeB,
                                                  accumulate,
                                                  negate,
                                                  DataType::FP16,
                                                  stream);

        C_gpu_h.copyFromAsync(C_d, stream);
        stream.synchronize();

        cpuWorker.join();

        float maxDiff = transposeA == false ? colsA * 0.005 : rowsA * 0.005;

        half *CMemGpu = (half *)C_gpu_h.getMemPtr();

        // printf("\n\nCPU C:\n");
        // printMatrix(CMem, rowsA, colsB, ldC);
        // printf("\n\nGPU C:\n");
        // printMatrix(CMemGpu, rowsA, colsB, ldC);

        for (uint64_t i = 0; i < rowsC; ++i) {
            for (uint64_t j = 0; j < colsC; ++j) {
                float diff = abs((float)CMem[i * ldC + j] - (float)CMemGpu[i * ldC + j]);

                if (diff >= maxDiff) {
                    printf("arows %ld acols %ld brows %ld bcols %ld transposeA %i transposeB %i\n",
                           rowsA,
                           colsA,
                           rowsB,
                           colsB,
                           transposeA,
                           transposeB);
                    printf("row %ld col %ld : CPU %f vs %f GPU\n", i, j, (float)CMem[i * ldC + j], (float)CMemGpu[i * ldC + j]);
                    fflush(stdout);
                }
                ASSERT_LT(diff, maxDiff);
            }
        }
    }
}

TEST(CublasMatrixMultiply, HeuristicMatrixMultiplyKernelWorksFP32) {
    srand(time(nullptr));

    ScopedGpu scopedGpu(0);
    Stream stream(0);

    for (uint64_t i = 0; i < 1; ++i) {
        bool transposeA = rand() % 2;
        bool transposeB = rand() % 2;

        uint64_t rowsA = 128 + (rand() % 1500);
        uint64_t colsA = 128 + (rand() % 1500);
        uint64_t rowsB = 128 + (rand() % 1500);
        uint64_t colsB = 128 + (rand() % 1500);

        // Now make the operation legal
        if (!transposeA && !transposeB)
            rowsB = colsA;
        if (!transposeA && transposeB)
            colsB = colsA;
        if (transposeA && !transposeB)
            rowsB = rowsA;
        if (transposeA && transposeB)
            colsB = rowsA;

        uint64_t ldA = colsA;
        uint64_t ldB = colsB;
        uint64_t ldC = transposeB == false ? colsB : rowsB;
        if (rand() % 2) {
            ldA += rand() % 10;
            ldB += rand() % 10;
            ldC += rand() % 10;
        }

        uint64_t rowsC = transposeA == false ? rowsA : colsA;
        uint64_t colsC = transposeB == false ? colsB : rowsB;

        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

        TensorDescriptor ADescriptor(DataType::FP32, {rowsA, ldA});
        TensorDescriptor BDescriptor(DataType::FP32, {rowsB, ldB});
        TensorDescriptor CDescriptor(DataType::FP32, {rowsC, ldC});

        Tensor A(cpuPlacement, ADescriptor);
        Tensor B(cpuPlacement, BDescriptor);
        Tensor C(cpuPlacement, CDescriptor);
        Tensor A_d(gpuPlacement, ADescriptor);
        Tensor B_d(gpuPlacement, BDescriptor);
        Tensor C_d(gpuPlacement, CDescriptor);
        Tensor C_gpu_h(cpuPlacement, CDescriptor);

        float *AMem = (float *)A.getMemPtr();
        for (uint64_t row = 0; row < rowsA; ++row) {
            for (uint64_t col = 0; col < colsA; ++col) {
                AMem[row * ldA + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *BMem = (float *)B.getMemPtr();
        for (uint64_t row = 0; row < rowsB; ++row) {
            for (uint64_t col = 0; col < colsB; ++col) {
                BMem[row * ldB + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *CMem = (float *)C.getMemPtr();
        for (uint64_t row = 0; row < rowsC; ++row) {
            for (uint64_t col = 0; col < colsC; ++col) {
                CMem[row * ldC + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }

        // printf("\n\nA:\n");
        // printMatrix(AMem, rowsA, colsA, ldA);
        // printf("\n\nB:\n");
        // printMatrix(BMem, colsA, colsB, ldB);
        // printf("\n\nC before:\n");
        // printMatrix(CMem, colsA, colsB, ldC);

        // CublasLt currently takes D = Alpha*(AB) + Beta*(AB+C), I believe this is a bug, will try to get it fixed. Until then no
        // accumulate.
        bool accumulate = rand() % 2 ? true : false;
        bool negate = rand() % 2 ? true : false;

        verifyOperationIsLegal(rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB);

        A_d.copyFromAsync(A, stream);
        B_d.copyFromAsync(B, stream);
        C_d.copyFromAsync(C, stream);
        stream.synchronize();

        std::jthread cpuWorker(matrixMultiplyCpu,
                              (float *)A.getMemPtr(),
                              (float *)B.getMemPtr(),
                              (float *)C.getMemPtr(),
                              rowsA,
                              colsA,
                              rowsB,
                              colsB,
                              ldA,
                              ldB,
                              ldC,
                              transposeA,
                              transposeB,
                              accumulate,
                              negate);

        CublasMatrixMultiply::instance().multiplyUsingHeuristicKernelChoice(A_d,
                                                                            B_d,
                                                                            C_d,
                                                                            rowsA,
                                                                            colsA,
                                                                            rowsB,
                                                                            colsB,
                                                                            transposeA,
                                                                            transposeB,
                                                                            accumulate,
                                                                            negate,
                                                                            DataType::FP32,
                                                                            stream);

        C_gpu_h.copyFromAsync(C_d, stream);
        stream.synchronize();

        cpuWorker.join();

        float maxDiff = transposeA == false ? colsA * 0.0001 : rowsA * 0.0001;

        float *CMemGpu = (float *)C_gpu_h.getMemPtr();

        // printf("\n\nCPU C:\n");
        // printMatrix(CMem, rowsA, colsB, ldC);
        // printf("\n\nGPU C:\n");
        // printMatrix(CMemGpu, rowsA, colsB, ldC);

        for (uint64_t i = 0; i < rowsC; ++i) {
            for (uint64_t j = 0; j < colsC; ++j) {
                float diff = abs(CMem[i * ldC + j] - CMemGpu[i * ldC + j]);

                if (diff >= maxDiff) {
                    printf("arows %ld acols %ld brows %ld bcols %ld transposeA %i transposeB %i\n",
                           rowsA,
                           colsA,
                           rowsB,
                           colsB,
                           transposeA,
                           transposeB);
                    printf("row %ld col %ld : CPU %f vs %f GPU\n", i, j, CMem[i * ldC + j], CMemGpu[i * ldC + j]);
                    fflush(stdout);
                }
                ASSERT_LT(diff, maxDiff);
            }
        }
    }
}

TEST(CublasMatrixMultiply, HeuristicMatrixMultiplyKernelWorksFP16) {
    srand(time(nullptr));

    ScopedGpu scopedGpu(0);
    Stream stream(0);

    for (uint64_t i = 0; i < 1; ++i) {
        bool transposeA = rand() % 2;
        bool transposeB = rand() % 2;

        uint64_t rowsA = 128 + (rand() % 1500);
        uint64_t colsA = 128 + (rand() % 1500);
        uint64_t rowsB = 128 + (rand() % 1500);
        uint64_t colsB = 128 + (rand() % 1500);

        // Now make the operation legal
        if (!transposeA && !transposeB)
            rowsB = colsA;
        if (!transposeA && transposeB)
            colsB = colsA;
        if (transposeA && !transposeB)
            rowsB = rowsA;
        if (transposeA && transposeB)
            colsB = rowsA;

        uint64_t ldA = colsA;
        uint64_t ldB = colsB;
        uint64_t ldC = transposeB == false ? colsB : rowsB;
        bool useLdVersion = false;
        if (rand() % 2) {
            useLdVersion = true;
            ldA += rand() % 10;
            ldB += rand() % 10;
            ldC += rand() % 10;
        }

        uint64_t rowsC = transposeA == false ? rowsA : colsA;
        uint64_t colsC = transposeB == false ? colsB : rowsB;

        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

        TensorDescriptor ADescriptor(DataType::FP16, {rowsA, ldA});
        TensorDescriptor BDescriptor(DataType::FP16, {rowsB, ldB});
        TensorDescriptor CDescriptor(DataType::FP16, {rowsC, ldC});

        Tensor A(cpuPlacement, ADescriptor);
        Tensor B(cpuPlacement, BDescriptor);
        Tensor C(cpuPlacement, CDescriptor);
        Tensor A_d(gpuPlacement, ADescriptor);
        Tensor B_d(gpuPlacement, BDescriptor);
        Tensor C_d(gpuPlacement, CDescriptor);
        Tensor C_gpu_h(cpuPlacement, CDescriptor);

        half *AMem = (half *)A.getMemPtr();
        for (uint64_t row = 0; row < rowsA; ++row) {
            for (uint64_t col = 0; col < colsA; ++col) {
                AMem[row * ldA + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *BMem = (half *)B.getMemPtr();
        for (uint64_t row = 0; row < rowsB; ++row) {
            for (uint64_t col = 0; col < colsB; ++col) {
                BMem[row * ldB + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *CMem = (half *)C.getMemPtr();
        for (uint64_t row = 0; row < rowsC; ++row) {
            for (uint64_t col = 0; col < colsC; ++col) {
                CMem[row * ldC + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }

        // printf("\n\nA:\n");
        // printMatrix(AMem, rowsA, colsA, ldA);
        // printf("\n\nB:\n");
        // printMatrix(BMem, colsA, colsB, ldB);
        // printf("\n\nC before:\n");
        // printMatrix(CMem, colsA, colsB, ldC);

        // CublasLt currently takes D = Alpha*(AB) + Beta*(AB+C), I believe this is a bug, will try to get it fixed. Until then no
        // accumulate.
        bool accumulate = rand() % 2 ? true : false;
        bool negate = rand() % 2 ? true : false;

        verifyOperationIsLegal(rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB);

        if (useLdVersion)
            CublasMatrixMultiply::instance().chooseOptimalMatrixMultiplyKernel(
                0, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB, DataType::FP16, false);
        else
            CublasMatrixMultiply::instance().chooseOptimalMatrixMultiplyKernel(
                0, rowsA, colsA, rowsB, colsB, transposeA, transposeB, DataType::FP16, false);

        A_d.copyFromAsync(A, stream);
        B_d.copyFromAsync(B, stream);
        C_d.copyFromAsync(C, stream);
        stream.synchronize();

        std::jthread cpuWorker(matrixMultiplyCpuHalf,
                              (half *)A.getMemPtr(),
                              (half *)B.getMemPtr(),
                              (half *)C.getMemPtr(),
                              rowsA,
                              colsA,
                              rowsB,
                              colsB,
                              ldA,
                              ldB,
                              ldC,
                              transposeA,
                              transposeB,
                              accumulate,
                              negate);

        CublasMatrixMultiply::instance().multiplyUsingHeuristicKernelChoice(A_d,
                                                                            B_d,
                                                                            C_d,
                                                                            rowsA,
                                                                            colsA,
                                                                            rowsB,
                                                                            colsB,
                                                                            transposeA,
                                                                            transposeB,
                                                                            accumulate,
                                                                            negate,
                                                                            DataType::FP16,
                                                                            stream);

        C_gpu_h.copyFromAsync(C_d, stream);
        stream.synchronize();

        cpuWorker.join();

        float maxDiff = transposeA == false ? colsA * 0.005 : rowsA * 0.005;

        half *CMemGpu = (half *)C_gpu_h.getMemPtr();

        // printf("\n\nCPU C:\n");
        // printMatrix(CMem, rowsA, colsB, ldC);
        // printf("\n\nGPU C:\n");
        // printMatrix(CMemGpu, rowsA, colsB, ldC);

        for (uint64_t i = 0; i < rowsC; ++i) {
            for (uint64_t j = 0; j < colsC; ++j) {
                float diff = abs((float)CMem[i * ldC + j] - (float)CMemGpu[i * ldC + j]);

                if (diff >= maxDiff) {
                    printf("arows %ld acols %ld brows %ld bcols %ld transposeA %i transposeB %i\n",
                           rowsA,
                           colsA,
                           rowsB,
                           colsB,
                           transposeA,
                           transposeB);
                    printf("row %ld col %ld : CPU %f vs %f GPU\n", i, j, (float)CMem[i * ldC + j], (float)CMemGpu[i * ldC + j]);
                    fflush(stdout);
                }
                ASSERT_LT(diff, maxDiff);
            }
        }
    }
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmKernelWorksFP32) {
    srand(time(nullptr));

    ScopedGpu scopedGpu(0);
    Stream stream(0);

    for (uint64_t i = 0; i < 1; ++i) {
        bool transposeA = rand() % 2;
        bool transposeB = rand() % 2;
        bool transposeC = rand() % 2;
        // FIXME: TEMP
        transposeC = false;
        bool CDInPlace = rand() % 2;
        if (CDInPlace)
            transposeC = false;

        uint64_t rowsA = 128 + (rand() % 1500);
        uint64_t colsA = 128 + (rand() % 1500);
        uint64_t rowsB = 128 + (rand() % 1500);
        uint64_t colsB = 128 + (rand() % 1500);
        uint64_t rowsC;
        uint64_t colsC;

        // Now make the operation legal
        if (!transposeA && !transposeB)
            rowsB = colsA;
        if (!transposeA && transposeB)
            colsB = colsA;
        if (transposeA && !transposeB)
            rowsB = rowsA;
        if (transposeA && transposeB)
            colsB = rowsA;
        if (transposeC) {
            rowsC = transposeB ? rowsB : colsB;
            colsC = transposeA ? colsA : rowsA;
        } else {
            rowsC = transposeA ? colsA : rowsA;
            colsC = transposeB ? rowsB : colsB;
        }
        uint64_t rowsD = transposeA ? colsA : rowsA;
        uint64_t colsD = transposeB ? rowsB : colsB;

        uint64_t ldA = colsA;
        uint64_t ldB = colsB;
        uint64_t ldC = colsC;
        uint64_t ldD = colsD;
        if (rand() % 2) {
            ldA += rand() % 10;
            ldB += rand() % 10;
            ldC += rand() % 10;
            ldD = ldC;
        }

        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

        TensorDescriptor ADescriptor(DataType::FP32, {rowsA, ldA});
        TensorDescriptor BDescriptor(DataType::FP32, {rowsB, ldB});
        TensorDescriptor CDescriptor(DataType::FP32, {rowsC, ldC});
        TensorDescriptor DDescriptor(DataType::FP32, {rowsD, ldD});

        Tensor A(cpuPlacement, ADescriptor);
        Tensor B(cpuPlacement, BDescriptor);
        Tensor C(cpuPlacement, CDescriptor);
        Tensor D;
        if (CDInPlace)
            D = C;
        else
            D = Tensor(cpuPlacement, DDescriptor);
        Tensor A_d(gpuPlacement, ADescriptor);
        Tensor B_d(gpuPlacement, BDescriptor);
        Tensor C_d(gpuPlacement, CDescriptor);
        Tensor D_d;
        if (CDInPlace)
            D_d = C_d;
        else
            D_d = Tensor(gpuPlacement, DDescriptor);
        Tensor D_gpu_h(cpuPlacement, DDescriptor);

        float *AMem = (float *)A.getMemPtr();
        for (uint64_t row = 0; row < rowsA; ++row) {
            for (uint64_t col = 0; col < colsA; ++col) {
                AMem[row * ldA + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *BMem = (float *)B.getMemPtr();
        for (uint64_t row = 0; row < rowsB; ++row) {
            for (uint64_t col = 0; col < colsB; ++col) {
                BMem[row * ldB + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *CMem = (float *)C.getMemPtr();
        for (uint64_t row = 0; row < rowsC; ++row) {
            for (uint64_t col = 0; col < colsC; ++col) {
                CMem[row * ldC + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *DMem;
        if (CDInPlace) {
            DMem = CMem;
        } else {
            DMem = (float *)D.getMemPtr();
            for (uint64_t row = 0; row < rowsD; ++row) {
                for (uint64_t col = 0; col < colsD; ++col) {
                    DMem[row * ldD + col] = ((rand() % 100) - 50) / 10.0f;
                }
            }
        }

        // printf("\n\nA:\n");
        // printMatrix(AMem, rowsA, colsA, ldA);
        // printf("\n\nB:\n");
        // printMatrix(BMem, colsA, colsB, ldB);
        // printf("\n\nC before:\n");
        // printMatrix(CMem, colsA, colsB, ldC);

        // CublasLt currently takes D = Alpha*(AB) + Beta*(AB+C), I believe this is a bug, will try to get it fixed. Until then no
        // accumulate.
        float alpha = (rand() % 1000) / 10.0f;
        float beta = (rand() % 1000) / 10.0f;

        verifyOperationIsLegal(rowsA,
                               colsA,
                               rowsB,
                               colsB,
                               rowsC,
                               colsC,
                               ldA,
                               ldB,
                               ldC,
                               ldD,
                               transposeA,
                               transposeB,
                               transposeC,
                               CDInPlace,
                               C.getMemPtr(),
                               D.getMemPtr(),
                               C_d.getMemPtr(),
                               D_d.getMemPtr());

        CublasMatrixMultiply::instance().chooseOptimalGemmKernel(
            0, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, ldD, transposeA, transposeB, transposeC, DataType::FP32, false);

        bool useWorkspace = rand() % 2;

        std::optional<Tensor> workspace_d;

        if (useWorkspace) {
            bool kernelWillRunOnGpu;
            uint64_t workspaceSizeInBytes = CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(0,
                                                                                                         rowsA,
                                                                                                         colsA,
                                                                                                         rowsB,
                                                                                                         colsB,
                                                                                                         ldA,
                                                                                                         ldB,
                                                                                                         ldC,
                                                                                                         ldD,
                                                                                                         transposeA,
                                                                                                         transposeB,
                                                                                                         transposeC,
                                                                                                         DataType::FP32,
                                                                                                         kernelWillRunOnGpu);
            assert(kernelWillRunOnGpu);

            if (workspaceSizeInBytes > 0) {
                TensorDescriptor workspaceDescriptor(DataType::UINT8, {workspaceSizeInBytes});
                workspace_d = Tensor(gpuPlacement, workspaceDescriptor);
            }
        }

        A_d.copyFromAsync(A, stream);
        B_d.copyFromAsync(B, stream);
        C_d.copyFromAsync(C, stream);
        if (!CDInPlace)
            D_d.copyFromAsync(D, stream);
        stream.synchronize();

        std::jthread cpuWorker(gemmCpuFp32,
                              (float *)A.getMemPtr(),
                              (float *)B.getMemPtr(),
                              (float *)C.getMemPtr(),
                              (float *)D.getMemPtr(),
                              rowsA,
                              colsA,
                              rowsB,
                              colsB,
                              ldA,
                              ldB,
                              ldC,
                              ldD,
                              transposeA,
                              transposeB,
                              transposeC,
                              alpha,
                              beta);

        CublasMatrixMultiply::instance().gemm(A_d,
                                              B_d,
                                              C_d,
                                              D_d,
                                              workspace_d,
                                              rowsA,
                                              colsA,
                                              rowsB,
                                              colsB,
                                              transposeA,
                                              transposeB,
                                              transposeC,
                                              &alpha,
                                              &beta,
                                              DataType::FP32,
                                              stream);

        D_gpu_h.copyFromAsync(D_d, stream);
        stream.synchronize();

        cpuWorker.join();

        float maxDiff = transposeA == false ? colsA * 0.0005 : rowsA * 0.0005;

        float *DMemGpu = (float *)D_gpu_h.getMemPtr();

        // printf("\n\nCPU C:\n");
        // printMatrix(CMem, rowsA, colsB, ldC);
        // printf("\n\nGPU C:\n");
        // printMatrix(CMemGpu, rowsA, colsB, ldC);

        for (uint64_t i = 0; i < rowsC; ++i) {
            for (uint64_t j = 0; j < colsC; ++j) {
                float diff = abs(DMem[i * ldD + j] - DMemGpu[i * ldD + j]);

                if (diff >= maxDiff) {
                    printf("arows %ld acols %ld brows %ld bcols %ld transposeA %i transposeB %i\n",
                           rowsA,
                           colsA,
                           rowsB,
                           colsB,
                           transposeA,
                           transposeB);
                    printf("row %ld col %ld : CPU %f vs %f GPU\n", i, j, DMem[i * ldD + j], DMemGpu[i * ldD + j]);
                    fflush(stdout);
                }
                ASSERT_LT(diff, maxDiff);
            }
        }
    }
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmKernelWorksFP16) {
    srand(time(nullptr));

    ScopedGpu scopedGpu(0);
    Stream stream(0);

    for (uint64_t i = 0; i < 1; ++i) {
        bool transposeA = rand() % 2;
        bool transposeB = rand() % 2;
        bool transposeC = rand() % 2;
        // FIXME: TEMP
        transposeC = false;
        bool CDInPlace = rand() % 2;
        if (CDInPlace)
            transposeC = false;

        uint64_t rowsA = 128 + (rand() % 1500);
        uint64_t colsA = 128 + (rand() % 1500);
        uint64_t rowsB = 128 + (rand() % 1500);
        uint64_t colsB = 128 + (rand() % 1500);
        uint64_t rowsC;
        uint64_t colsC;

        // Now make the operation legal
        if (!transposeA && !transposeB)
            rowsB = colsA;
        if (!transposeA && transposeB)
            colsB = colsA;
        if (transposeA && !transposeB)
            rowsB = rowsA;
        if (transposeA && transposeB)
            colsB = rowsA;
        if (transposeC) {
            rowsC = transposeB ? rowsB : colsB;
            colsC = transposeA ? colsA : rowsA;
        } else {
            rowsC = transposeA ? colsA : rowsA;
            colsC = transposeB ? rowsB : colsB;
        }
        uint64_t rowsD = transposeA ? colsA : rowsA;
        uint64_t colsD = transposeB ? rowsB : colsB;

        uint64_t ldA = colsA;
        uint64_t ldB = colsB;
        uint64_t ldC = colsC;
        uint64_t ldD = colsD;
        if (rand() % 2) {
            ldA += rand() % 10;
            ldB += rand() % 10;
            ldC += rand() % 10;
            // It seems that cublas does not support this for FP16, but does for FP32:
            // if (CDInPlace)
            //    ldD = ldC;
            // else
            //    ldD += rand() % 10;
            ldD = ldC;
        }

        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

        TensorDescriptor ADescriptor(DataType::FP16, {rowsA, ldA});
        TensorDescriptor BDescriptor(DataType::FP16, {rowsB, ldB});
        TensorDescriptor CDescriptor(DataType::FP16, {rowsC, ldC});
        TensorDescriptor DDescriptor(DataType::FP16, {rowsD, ldD});

        Tensor A(cpuPlacement, ADescriptor);
        Tensor B(cpuPlacement, BDescriptor);
        Tensor C(cpuPlacement, CDescriptor);
        Tensor D;
        if (CDInPlace)
            D = C;
        else
            D = Tensor(cpuPlacement, DDescriptor);
        Tensor A_d(gpuPlacement, ADescriptor);
        Tensor B_d(gpuPlacement, BDescriptor);
        Tensor C_d(gpuPlacement, CDescriptor);
        Tensor D_d;
        if (CDInPlace)
            D_d = C_d;
        else
            D_d = Tensor(gpuPlacement, DDescriptor);
        Tensor D_gpu_h(cpuPlacement, DDescriptor);

        half *AMem = (half *)A.getMemPtr();
        for (uint64_t row = 0; row < rowsA; ++row) {
            for (uint64_t col = 0; col < colsA; ++col) {
                AMem[row * ldA + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *BMem = (half *)B.getMemPtr();
        for (uint64_t row = 0; row < rowsB; ++row) {
            for (uint64_t col = 0; col < colsB; ++col) {
                BMem[row * ldB + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *CMem = (half *)C.getMemPtr();
        for (uint64_t row = 0; row < rowsC; ++row) {
            for (uint64_t col = 0; col < colsC; ++col) {
                CMem[row * ldC + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *DMem;
        if (CDInPlace) {
            DMem = CMem;
        } else {
            DMem = (half *)D.getMemPtr();
            for (uint64_t row = 0; row < rowsD; ++row) {
                for (uint64_t col = 0; col < colsD; ++col) {
                    DMem[row * ldD + col] = ((rand() % 100) - 50) / 10.0f;
                }
            }
        }

        // printf("\n\nA:\n");
        // printMatrix(AMem, rowsA, colsA, ldA);
        // printf("\n\nB:\n");
        // printMatrix(BMem, colsA, colsB, ldB);
        // printf("\n\nC before:\n");
        // printMatrix(CMem, colsA, colsB, ldC);

        // CublasLt currently takes D = Alpha*(AB) + Beta*(AB+C), I believe this is a bug, will try to get it fixed. Until then no
        // accumulate.
        float alpha = (rand() % 100) / 10.0f;
        float beta = (rand() % 100) / 10.0f;

        verifyOperationIsLegal(rowsA,
                               colsA,
                               rowsB,
                               colsB,
                               rowsC,
                               colsC,
                               ldA,
                               ldB,
                               ldC,
                               ldD,
                               transposeA,
                               transposeB,
                               transposeC,
                               CDInPlace,
                               C.getMemPtr(),
                               D.getMemPtr(),
                               C_d.getMemPtr(),
                               D_d.getMemPtr());

        CublasMatrixMultiply::instance().chooseOptimalGemmKernel(
            0, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, ldD, transposeA, transposeB, transposeC, DataType::FP16, false);

        bool useWorkspace = rand() % 2;

        std::optional<Tensor> workspace_d;

        if (useWorkspace) {
            bool kernelWillRunOnGpu;
            uint64_t workspaceSizeInBytes = CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(0,
                                                                                                         rowsA,
                                                                                                         colsA,
                                                                                                         rowsB,
                                                                                                         colsB,
                                                                                                         ldA,
                                                                                                         ldB,
                                                                                                         ldC,
                                                                                                         ldD,
                                                                                                         transposeA,
                                                                                                         transposeB,
                                                                                                         transposeC,
                                                                                                         DataType::FP16,
                                                                                                         kernelWillRunOnGpu);
            assert(kernelWillRunOnGpu);

            if (workspaceSizeInBytes > 0) {
                TensorDescriptor workspaceDescriptor(DataType::UINT8, {workspaceSizeInBytes});
                workspace_d = Tensor(gpuPlacement, workspaceDescriptor);
            }
        }

        A_d.copyFromAsync(A, stream);
        B_d.copyFromAsync(B, stream);
        C_d.copyFromAsync(C, stream);
        if (!CDInPlace)
            D_d.copyFromAsync(D, stream);
        stream.synchronize();

        std::jthread cpuWorker(gemmCpuFp16,
                              (half *)A.getMemPtr(),
                              (half *)B.getMemPtr(),
                              (half *)C.getMemPtr(),
                              (half *)D.getMemPtr(),
                              rowsA,
                              colsA,
                              rowsB,
                              colsB,
                              ldA,
                              ldB,
                              ldC,
                              ldD,
                              transposeA,
                              transposeB,
                              transposeC,
                              alpha,
                              beta);

        CublasMatrixMultiply::instance().gemm(A_d,
                                              B_d,
                                              C_d,
                                              D_d,
                                              workspace_d,
                                              rowsA,
                                              colsA,
                                              rowsB,
                                              colsB,
                                              transposeA,
                                              transposeB,
                                              transposeC,
                                              &alpha,
                                              &beta,
                                              DataType::FP16,
                                              stream);

        D_gpu_h.copyFromAsync(D_d, stream);
        stream.synchronize();

        cpuWorker.join();

        float maxDiff = transposeA == false ? colsA * 0.05f : rowsA * 0.05f;

        half *DMemGpu = (half *)D_gpu_h.getMemPtr();

        // printf("\n\nCPU C:\n");
        // printMatrix(CMem, rowsA, colsB, ldC);
        // printf("\n\nGPU C:\n");
        // printMatrix(CMemGpu, rowsA, colsB, ldC);

        for (uint64_t i = 0; i < rowsC; ++i) {
            for (uint64_t j = 0; j < colsC; ++j) {
                float diff = abs((float)(DMem[i * ldD + j] - DMemGpu[i * ldD + j]));

                if (!(diff < maxDiff)) {
                    printf("arows %ld acols %ld brows %ld bcols %ld transposeA %i transposeB %i\n",
                           rowsA,
                           colsA,
                           rowsB,
                           colsB,
                           transposeA,
                           transposeB);
                    printf("row %ld col %ld : CPU %f vs %f GPU\n", i, j, (float)DMem[i * ldD + j], (float)DMemGpu[i * ldD + j]);
                    fflush(stdout);
                }
                ASSERT_LT(diff, maxDiff);
            }
        }
    }
}

TEST(CublasMatrixMultiply, HeuristicGemmKernelWorksFP32) {
    srand(time(nullptr));

    ScopedGpu scopedGpu(0);
    Stream stream(0);

    for (uint64_t i = 0; i < 1; ++i) {
        bool transposeA = rand() % 2;
        bool transposeB = rand() % 2;
        bool transposeC = rand() % 2;
        // FIXME: TEMP
        transposeC = false;
        bool CDInPlace = rand() % 2;
        if (CDInPlace)
            transposeC = false;

        uint64_t rowsA = 128 + (rand() % 1500);
        uint64_t colsA = 128 + (rand() % 1500);
        uint64_t rowsB = 128 + (rand() % 1500);
        uint64_t colsB = 128 + (rand() % 1500);
        uint64_t rowsC;
        uint64_t colsC;

        // Now make the operation legal
        if (!transposeA && !transposeB)
            rowsB = colsA;
        if (!transposeA && transposeB)
            colsB = colsA;
        if (transposeA && !transposeB)
            rowsB = rowsA;
        if (transposeA && transposeB)
            colsB = rowsA;
        if (transposeC) {
            rowsC = transposeB ? rowsB : colsB;
            colsC = transposeA ? colsA : rowsA;
        } else {
            rowsC = transposeA ? colsA : rowsA;
            colsC = transposeB ? rowsB : colsB;
        }
        uint64_t rowsD = transposeA ? colsA : rowsA;
        uint64_t colsD = transposeB ? rowsB : colsB;

        uint64_t ldA = colsA;
        uint64_t ldB = colsB;
        uint64_t ldC = colsC;
        uint64_t ldD = colsD;
        if (rand() % 2) {
            ldA += rand() % 10;
            ldB += rand() % 10;
            ldC += rand() % 10;
            if (CDInPlace)
                ldD = ldC;
            else
                ldD += rand() % 10;
        }

        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

        TensorDescriptor ADescriptor(DataType::FP32, {rowsA, ldA});
        TensorDescriptor BDescriptor(DataType::FP32, {rowsB, ldB});
        TensorDescriptor CDescriptor(DataType::FP32, {rowsC, ldC});
        TensorDescriptor DDescriptor(DataType::FP32, {rowsD, ldD});

        Tensor A(cpuPlacement, ADescriptor);
        Tensor B(cpuPlacement, BDescriptor);
        Tensor C(cpuPlacement, CDescriptor);
        Tensor D;
        if (CDInPlace)
            D = C;
        else
            D = Tensor(cpuPlacement, DDescriptor);
        Tensor A_d(gpuPlacement, ADescriptor);
        Tensor B_d(gpuPlacement, BDescriptor);
        Tensor C_d(gpuPlacement, CDescriptor);
        Tensor D_d;
        if (CDInPlace)
            D_d = C_d;
        else
            D_d = Tensor(gpuPlacement, DDescriptor);
        Tensor D_gpu_h(cpuPlacement, DDescriptor);

        float *AMem = (float *)A.getMemPtr();
        for (uint64_t row = 0; row < rowsA; ++row) {
            for (uint64_t col = 0; col < colsA; ++col) {
                AMem[row * ldA + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *BMem = (float *)B.getMemPtr();
        for (uint64_t row = 0; row < rowsB; ++row) {
            for (uint64_t col = 0; col < colsB; ++col) {
                BMem[row * ldB + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *CMem = (float *)C.getMemPtr();
        for (uint64_t row = 0; row < rowsC; ++row) {
            for (uint64_t col = 0; col < colsC; ++col) {
                CMem[row * ldC + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        float *DMem;
        if (CDInPlace) {
            DMem = CMem;
        } else {
            DMem = (float *)D.getMemPtr();
            for (uint64_t row = 0; row < rowsD; ++row) {
                for (uint64_t col = 0; col < colsD; ++col) {
                    DMem[row * ldD + col] = ((rand() % 100) - 50) / 10.0f;
                }
            }
        }

        // printf("\n\nA:\n");
        // printMatrix(AMem, rowsA, colsA, ldA);
        // printf("\n\nB:\n");
        // printMatrix(BMem, colsA, colsB, ldB);
        // printf("\n\nC before:\n");
        // printMatrix(CMem, colsA, colsB, ldC);

        // CublasLt currently takes D = Alpha*(AB) + Beta*(AB+C), I believe this is a bug, will try to get it fixed. Until then no
        // accumulate.
        float alpha = (rand() % 1000) / 10.0f;
        float beta = (rand() % 1000) / 10.0f;

        verifyOperationIsLegal(rowsA,
                               colsA,
                               rowsB,
                               colsB,
                               rowsC,
                               colsC,
                               ldA,
                               ldB,
                               ldC,
                               ldD,
                               transposeA,
                               transposeB,
                               transposeC,
                               CDInPlace,
                               C.getMemPtr(),
                               D.getMemPtr(),
                               C_d.getMemPtr(),
                               D_d.getMemPtr());

        A_d.copyFromAsync(A, stream);
        B_d.copyFromAsync(B, stream);
        C_d.copyFromAsync(C, stream);
        if (!CDInPlace)
            D_d.copyFromAsync(D, stream);
        stream.synchronize();

        std::jthread cpuWorker(gemmCpuFp32,
                              (float *)A.getMemPtr(),
                              (float *)B.getMemPtr(),
                              (float *)C.getMemPtr(),
                              (float *)D.getMemPtr(),
                              rowsA,
                              colsA,
                              rowsB,
                              colsB,
                              ldA,
                              ldB,
                              ldC,
                              ldD,
                              transposeA,
                              transposeB,
                              transposeC,
                              alpha,
                              beta);

        CublasMatrixMultiply::instance().gemmUsingHeuristicKernelChoice(A_d,
                                                                        B_d,
                                                                        C_d,
                                                                        D_d,
                                                                        rowsA,
                                                                        colsA,
                                                                        rowsB,
                                                                        colsB,
                                                                        transposeA,
                                                                        transposeB,
                                                                        transposeC,
                                                                        &alpha,
                                                                        &beta,
                                                                        DataType::FP32,
                                                                        stream);

        D_gpu_h.copyFromAsync(D_d, stream);
        stream.synchronize();

        cpuWorker.join();

        float maxDiff = transposeA == false ? colsA * 0.0005 : rowsA * 0.0005;

        float *DMemGpu = (float *)D_gpu_h.getMemPtr();

        // printf("\n\nCPU C:\n");
        // printMatrix(CMem, rowsA, colsB, ldC);
        // printf("\n\nGPU C:\n");
        // printMatrix(CMemGpu, rowsA, colsB, ldC);

        for (uint64_t i = 0; i < rowsC; ++i) {
            for (uint64_t j = 0; j < colsC; ++j) {
                float diff = abs(DMem[i * ldD + j] - DMemGpu[i * ldD + j]);

                if (diff >= maxDiff) {
                    printf("arows %ld acols %ld brows %ld bcols %ld transposeA %i transposeB %i\n",
                           rowsA,
                           colsA,
                           rowsB,
                           colsB,
                           transposeA,
                           transposeB);
                    printf("row %ld col %ld : CPU %f vs %f GPU\n", i, j, DMem[i * ldD + j], DMemGpu[i * ldD + j]);
                    fflush(stdout);
                }
                ASSERT_LT(diff, maxDiff);
            }
        }
    }
}

TEST(CublasMatrixMultiply, HeuristicGemmCandidatesSupportOutOfPlaceResultsFP16) {
    ScopedGpu scopedGpu(0);

    auto kernels = CublasMatrixMultiply::instance().getHeuristicGemmKernels(
        64,
        0,
        256,
        256,
        256,
        256,
        false,
        false,
        false,
        256,
        256,
        256,
        256,
        0,
        0.0f,
        CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP16),
        CublasMatrixMultiply::Fp8MatmulScales::none());

    ASSERT_FALSE(kernels.empty());
    for (CublasKernel &kernel : kernels) {
        cublasLtMatmulAlgo_t algorithm = kernel.getAlgorithm(0);
        int32_t supportsOutOfPlace = 0;
        size_t sizeWritten = 0;
        ASSERT_EQ(cublasLtMatmulAlgoCapGetAttribute(&algorithm,
                                                    CUBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT,
                                                    &supportsOutOfPlace,
                                                    sizeof(supportsOutOfPlace),
                                                    &sizeWritten),
                  CUBLAS_STATUS_SUCCESS);
        EXPECT_EQ(sizeWritten, sizeof(supportsOutOfPlace));
        EXPECT_NE(supportsOutOfPlace, 0);
    }
}

TEST(CublasMatrixMultiply, HeuristicGemmKernelWorksFP16) {
    srand(time(nullptr));

    ScopedGpu scopedGpu(0);
    Stream stream(0);

    for (uint64_t i = 0; i < 1; ++i) {
        bool transposeA = rand() % 2;
        bool transposeB = rand() % 2;
        bool transposeC = rand() % 2;
        // FIXME: TEMP
        transposeC = false;
        bool CDInPlace = rand() % 2;
        if (CDInPlace)
            transposeC = false;

        uint64_t rowsA = 128 + (rand() % 1500);
        uint64_t colsA = 128 + (rand() % 1500);
        uint64_t rowsB = 128 + (rand() % 1500);
        uint64_t colsB = 128 + (rand() % 1500);
        uint64_t rowsC;
        uint64_t colsC;

        // Now make the operation legal
        if (!transposeA && !transposeB)
            rowsB = colsA;
        if (!transposeA && transposeB)
            colsB = colsA;
        if (transposeA && !transposeB)
            rowsB = rowsA;
        if (transposeA && transposeB)
            colsB = rowsA;
        if (transposeC) {
            rowsC = transposeB ? rowsB : colsB;
            colsC = transposeA ? colsA : rowsA;
        } else {
            rowsC = transposeA ? colsA : rowsA;
            colsC = transposeB ? rowsB : colsB;
        }
        uint64_t rowsD = transposeA ? colsA : rowsA;
        uint64_t colsD = transposeB ? rowsB : colsB;

        uint64_t ldA = colsA;
        uint64_t ldB = colsB;
        uint64_t ldC = colsC;
        uint64_t ldD = colsD;
        if (rand() % 2) {
            ldA += rand() % 10;
            ldB += rand() % 10;
            ldC += rand() % 10;
            // Keep C and D on the same padded row stride for FP16.  The
            // chooseOptimal FP16 coverage above already enforces this because
            // cuBLASLt can otherwise accept a heuristic/algorithm and later
            // fault asynchronously for some C/D leading-dimension pairs.
            // Different C/D leading dimensions remain covered by FP32.
            ldD = ldC;
        }

        TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
        TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

        TensorDescriptor ADescriptor(DataType::FP16, {rowsA, ldA});
        TensorDescriptor BDescriptor(DataType::FP16, {rowsB, ldB});
        TensorDescriptor CDescriptor(DataType::FP16, {rowsC, ldC});
        TensorDescriptor DDescriptor(DataType::FP16, {rowsD, ldD});

        Tensor A(cpuPlacement, ADescriptor);
        Tensor B(cpuPlacement, BDescriptor);
        Tensor C(cpuPlacement, CDescriptor);
        Tensor D;
        if (CDInPlace)
            D = C;
        else
            D = Tensor(cpuPlacement, DDescriptor);
        Tensor A_d(gpuPlacement, ADescriptor);
        Tensor B_d(gpuPlacement, BDescriptor);
        Tensor C_d(gpuPlacement, CDescriptor);
        Tensor D_d;
        if (CDInPlace)
            D_d = C_d;
        else
            D_d = Tensor(gpuPlacement, DDescriptor);
        Tensor D_gpu_h(cpuPlacement, DDescriptor);

        half *AMem = (half *)A.getMemPtr();
        for (uint64_t row = 0; row < rowsA; ++row) {
            for (uint64_t col = 0; col < colsA; ++col) {
                AMem[row * ldA + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *BMem = (half *)B.getMemPtr();
        for (uint64_t row = 0; row < rowsB; ++row) {
            for (uint64_t col = 0; col < colsB; ++col) {
                BMem[row * ldB + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *CMem = (half *)C.getMemPtr();
        for (uint64_t row = 0; row < rowsC; ++row) {
            for (uint64_t col = 0; col < colsC; ++col) {
                CMem[row * ldC + col] = ((rand() % 100) - 50) / 10.0f;
            }
        }
        half *DMem;
        if (CDInPlace) {
            DMem = CMem;
        } else {
            DMem = (half *)D.getMemPtr();
            for (uint64_t row = 0; row < rowsD; ++row) {
                for (uint64_t col = 0; col < colsD; ++col) {
                    DMem[row * ldD + col] = ((rand() % 100) - 50) / 10.0f;
                }
            }
        }

        // printf("\n\nA:\n");
        // printMatrix(AMem, rowsA, colsA, ldA);
        // printf("\n\nB:\n");
        // printMatrix(BMem, colsA, colsB, ldB);
        // printf("\n\nC before:\n");
        // printMatrix(CMem, colsA, colsB, ldC);

        // CublasLt currently takes D = Alpha*(AB) + Beta*(AB+C), I believe this is a bug, will try to get it fixed. Until then no
        // accumulate.
        float alpha = (rand() % 100) / 10.0f;
        float beta = (rand() % 100) / 10.0f;

        verifyOperationIsLegal(rowsA,
                               colsA,
                               rowsB,
                               colsB,
                               rowsC,
                               colsC,
                               ldA,
                               ldB,
                               ldC,
                               ldD,
                               transposeA,
                               transposeB,
                               transposeC,
                               CDInPlace,
                               C.getMemPtr(),
                               D.getMemPtr(),
                               C_d.getMemPtr(),
                               D_d.getMemPtr());

        A_d.copyFromAsync(A, stream);
        B_d.copyFromAsync(B, stream);
        C_d.copyFromAsync(C, stream);
        if (!CDInPlace)
            D_d.copyFromAsync(D, stream);
        stream.synchronize();

        std::jthread cpuWorker(gemmCpuFp16,
                              (half *)A.getMemPtr(),
                              (half *)B.getMemPtr(),
                              (half *)C.getMemPtr(),
                              (half *)D.getMemPtr(),
                              rowsA,
                              colsA,
                              rowsB,
                              colsB,
                              ldA,
                              ldB,
                              ldC,
                              ldD,
                              transposeA,
                              transposeB,
                              transposeC,
                              alpha,
                              beta);

        SCOPED_TRACE(::testing::Message() << "rowsA=" << rowsA << " colsA=" << colsA << " rowsB=" << rowsB
                                          << " colsB=" << colsB << " ldA=" << ldA << " ldB=" << ldB << " ldC=" << ldC
                                          << " ldD=" << ldD << " transposeA=" << transposeA << " transposeB=" << transposeB
                                          << " CDInPlace=" << CDInPlace);
        if (std::getenv("THOR_TEST_LOG_CUBLAS_CASES") != nullptr) {
            fprintf(stderr,
                    "HeuristicGemmKernelWorksFP16 rowsA=%lu colsA=%lu rowsB=%lu colsB=%lu ldA=%lu ldB=%lu ldC=%lu "
                    "ldD=%lu transposeA=%d transposeB=%d CDInPlace=%d\n",
                    rowsA,
                    colsA,
                    rowsB,
                    colsB,
                    ldA,
                    ldB,
                    ldC,
                    ldD,
                    static_cast<int>(transposeA),
                    static_cast<int>(transposeB),
                    static_cast<int>(CDInPlace));
            fflush(stderr);
        }

        CublasMatrixMultiply::instance().gemmUsingHeuristicKernelChoice(A_d,
                                                                        B_d,
                                                                        C_d,
                                                                        D_d,
                                                                        rowsA,
                                                                        colsA,
                                                                        rowsB,
                                                                        colsB,
                                                                        transposeA,
                                                                        transposeB,
                                                                        transposeC,
                                                                        &alpha,
                                                                        &beta,
                                                                        DataType::FP16,
                                                                        stream);

        D_gpu_h.copyFromAsync(D_d, stream);
        stream.synchronize();

        cpuWorker.join();

        float maxDiff = transposeA == false ? colsA * 0.05f : rowsA * 0.05f;

        half *DMemGpu = (half *)D_gpu_h.getMemPtr();

        // printf("\n\nCPU C:\n");
        // printMatrix(CMem, rowsA, colsB, ldC);
        // printf("\n\nGPU C:\n");
        // printMatrix(CMemGpu, rowsA, colsB, ldC);

        for (uint64_t i = 0; i < rowsC; ++i) {
            for (uint64_t j = 0; j < colsC; ++j) {
                float diff = abs((float)(DMem[i * ldD + j] - DMemGpu[i * ldD + j]));

                if (!(diff < maxDiff)) {
                    printf("arows %ld acols %ld brows %ld bcols %ld transposeA %i transposeB %i\n",
                           rowsA,
                           colsA,
                           rowsB,
                           colsB,
                           transposeA,
                           transposeB);
                    printf("row %ld col %ld : CPU %f vs %f GPU\n", i, j, (float)DMem[i * ldD + j], (float)DMemGpu[i * ldD + j]);
                    fflush(stdout);
                }
                ASSERT_LT(diff, maxDiff);
            }
        }
    }
}

namespace {

using CublasMatmulDTypes = CublasMatrixMultiply::MatmulDataTypes;

bool gpuComputeCapabilityAtLeast(int gpuNum, int requiredMajor, int requiredMinor) {
    cudaDeviceProp prop;
    cudaError_t status = cudaGetDeviceProperties(&prop, gpuNum);
    if (status != cudaSuccess) {
        return false;
    }
    if (prop.major != requiredMajor) {
        return prop.major > requiredMajor;
    }
    return prop.minor >= requiredMinor;
}

bool gpuSupportsBf16TensorCores(int gpuNum) {
    // BF16 tensor core GEMM kernels are Ampere+.
    return gpuComputeCapabilityAtLeast(gpuNum, 8, 0);
}

bool gpuSupportsFp8TensorCores(int gpuNum) {
    // FP8 tensor core GEMM kernels are Hopper/Ada+ in practice. This keeps the
    // runtime tests from failing on older CI GPUs that still compile the FP8 types.
    cudaDeviceProp prop;
    cudaError_t status = cudaGetDeviceProperties(&prop, gpuNum);
    if (status != cudaSuccess) {
        return false;
    }
    return prop.major >= 9 || (prop.major == 8 && prop.minor >= 9);
}

template <typename T>
T testValueFromFloat(float value);

template <>
float testValueFromFloat<float>(float value) {
    return value;
}

template <>
half testValueFromFloat<half>(float value) {
    return __float2half(value);
}

template <>
__nv_bfloat16 testValueFromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template <>
__nv_fp8_e4m3 testValueFromFloat<__nv_fp8_e4m3>(float value) {
    return __nv_fp8_e4m3(value);
}

template <>
__nv_fp8_e5m2 testValueFromFloat<__nv_fp8_e5m2>(float value) {
    return __nv_fp8_e5m2(value);
}

template <typename T>
float testValueToFloat(T value) {
    return static_cast<float>(value);
}

template <>
float testValueToFloat<float>(float value) {
    return value;
}

template <>
float testValueToFloat<half>(half value) {
    return __half2float(value);
}

template <>
float testValueToFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
void fillPaddedMatrix(Tensor &tensor, int rows, int cols, int ld, float rowScale, float colScale, float offset) {
    T *mem = reinterpret_cast<T *>(tensor.getMemPtr());
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < ld; ++col) {
            float value = 0.0f;
            if (col < cols) {
                value = offset + rowScale * static_cast<float>((row % 7) - 3) + colScale * static_cast<float>((col % 5) - 2);
            }
            mem[row * ld + col] = testValueFromFloat<T>(value);
        }
    }
}

template <typename TA, typename TB, typename TC>
std::vector<float> referenceGemm(const Tensor &A,
                                 const Tensor &B,
                                 const Tensor &C,
                                 int rowsA,
                                 int colsA,
                                 int rowsB,
                                 int colsB,
                                 int ldA,
                                 int ldB,
                                 int ldC,
                                 bool transposeA,
                                 bool transposeB,
                                 float alpha,
                                 float beta,
                                 float aScale = 1.0f,
                                 float bScale = 1.0f,
                                 float cScale = 1.0f) {
    const TA *a = reinterpret_cast<const TA *>(A.getMemPtr());
    const TB *b = reinterpret_cast<const TB *>(B.getMemPtr());
    const TC *c = reinterpret_cast<const TC *>(C.getMemPtr());

    const int rowsD = transposeA ? colsA : rowsA;
    const int colsD = transposeB ? rowsB : colsB;
    const int inner = transposeA ? rowsA : colsA;

    std::vector<float> expected(static_cast<size_t>(rowsD) * static_cast<size_t>(colsD), 0.0f);

    for (int row = 0; row < rowsD; ++row) {
        for (int col = 0; col < colsD; ++col) {
            float accum = 0.0f;
            for (int k = 0; k < inner; ++k) {
                const float av = transposeA ? testValueToFloat(a[k * ldA + row]) : testValueToFloat(a[row * ldA + k]);
                const float bv = transposeB ? testValueToFloat(b[col * ldB + k]) : testValueToFloat(b[k * ldB + col]);
                accum += av * bv;
            }
            expected[static_cast<size_t>(row) * static_cast<size_t>(colsD) + static_cast<size_t>(col)] =
                alpha * aScale * bScale * accum + beta * cScale * testValueToFloat(c[row * ldC + col]);
        }
    }

    return expected;
}

void assertFp32MatrixClose(const Tensor &D, const std::vector<float> &expected, int rows, int cols, int ld, float tolerance) {
    const float *d = reinterpret_cast<const float *>(D.getMemPtr());
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const float got = d[row * ld + col];
            const float want = expected[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col)];
            ASSERT_NEAR(got, want, tolerance) << "row=" << row << " col=" << col;
        }
    }
}

bool isCublasLtHeuristicAvailabilityError(const std::exception &e) {
    const std::string message(e.what());
    return message.find("CUBLAS_STATUS_NOT_SUPPORTED") != std::string::npos ||
           message.find("CUBLAS_STATUS_ARCH_MISMATCH") != std::string::npos ||
           message.find("CUBLAS_STATUS_NOT_INITIALIZED") != std::string::npos;
}

struct ScopedDeviceFp8MatmulScales {
    float *aScale = nullptr;
    float *bScale = nullptr;
    float *cScale = nullptr;
    float *dScale = nullptr;
    float *dAmax = nullptr;

    ScopedDeviceFp8MatmulScales(Stream stream,
                                 float aScaleValue,
                                 float bScaleValue,
                                 float cScaleValue = 1.0f,
                                 float dScaleValue = 1.0f) {
        allocateAndCopy(aScale, aScaleValue, stream);
        allocateAndCopy(bScale, bScaleValue, stream);
        allocateAndCopy(cScale, cScaleValue, stream);
        allocateAndCopy(dScale, dScaleValue, stream);
        checkCudaErrors(cudaMalloc(&dAmax, sizeof(float)));
        checkCudaErrors(cudaMemsetAsync(dAmax, 0, sizeof(float), stream.getStream()));
        stream.synchronize();
    }

    ~ScopedDeviceFp8MatmulScales() {
        if (aScale != nullptr) {
            cudaFree(aScale);
        }
        if (bScale != nullptr) {
            cudaFree(bScale);
        }
        if (cScale != nullptr) {
            cudaFree(cScale);
        }
        if (dScale != nullptr) {
            cudaFree(dScale);
        }
        if (dAmax != nullptr) {
            cudaFree(dAmax);
        }
    }

    CublasMatrixMultiply::Fp8MatmulScales inputScales() const { return CublasMatrixMultiply::Fp8MatmulScales::tensorwide(aScale, bScale); }

    CublasMatrixMultiply::Fp8MatmulScales inputAndCScales() const {
        return CublasMatrixMultiply::Fp8MatmulScales::tensorwide(aScale, bScale, cScale);
    }

    CublasMatrixMultiply::Fp8MatmulScales allScales() const {
        return CublasMatrixMultiply::Fp8MatmulScales::tensorwide(aScale, bScale, cScale, dScale, dAmax);
    }

   private:
    static void allocateAndCopy(float *&devicePointer, float value, Stream stream) {
        checkCudaErrors(cudaMalloc(&devicePointer, sizeof(float)));
        checkCudaErrors(cudaMemcpyAsync(devicePointer, &value, sizeof(float), cudaMemcpyHostToDevice, stream.getStream()));
    }
};

}  // namespace

TEST(CublasMatrixMultiply, OperationTypeTableIncludesExpandedFloatAndFp8Combinations) {
    EXPECT_TRUE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F));
    EXPECT_TRUE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F));

    EXPECT_TRUE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F));
    EXPECT_TRUE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUDA_R_32F));
    EXPECT_TRUE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF));
    EXPECT_TRUE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F));

    EXPECT_TRUE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_32F, CUDA_R_32F));
    EXPECT_TRUE(
        isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2, CUDA_R_16BF, CUDA_R_8F_E4M3));
    EXPECT_TRUE(
        isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_8F_E5M2, CUDA_R_8F_E4M3, CUDA_R_16F, CUDA_R_8F_E5M2));
    EXPECT_FALSE(
        isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F_FAST_16F, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16F, CUDA_R_16F));
    EXPECT_FALSE(
        isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F_FAST_16BF, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2, CUDA_R_16BF, CUDA_R_16BF));
    EXPECT_FALSE(
        isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16F, CUDA_R_16F));

    EXPECT_FALSE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_64F, CUDA_R_64F, CUDA_R_64F, CUDA_R_64F, CUDA_R_64F, CUDA_R_64F));
    EXPECT_FALSE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_8F_E5M2, CUDA_R_8F_E5M2, CUDA_R_16F, CUDA_R_16F));
    EXPECT_FALSE(isSupportedCublasLtOperationType(CUBLAS_COMPUTE_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F));
}

TEST(CublasMatrixMultiply, HeuristicGemmSupportsBf16InputsAndFp32Output) {
    constexpr int gpuNum = 0;
    if (!gpuSupportsBf16TensorCores(gpuNum)) {
        GTEST_SKIP() << "BF16 GEMM kernels require an Ampere-or-newer GPU.";
    }

    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    constexpr int m = 32;
    constexpr int n = 24;
    constexpr int k = 40;
    constexpr int rowsA = m;
    constexpr int colsA = k;
    constexpr int rowsB = k;
    constexpr int colsB = n;
    constexpr int ldA = colsA;
    constexpr int ldB = colsB;
    constexpr int ldC = colsB;
    constexpr int ldD = colsB;
    constexpr bool transposeA = false;
    constexpr bool transposeB = false;
    constexpr bool transposeC = false;

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, gpuNum);

    TensorDescriptor ADescriptor(DataType::BF16, {static_cast<uint64_t>(rowsA), static_cast<uint64_t>(ldA)});
    TensorDescriptor BDescriptor(DataType::BF16, {static_cast<uint64_t>(rowsB), static_cast<uint64_t>(ldB)});
    TensorDescriptor CDescriptor(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(ldC)});
    TensorDescriptor DDescriptor(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(ldD)});

    Tensor A(cpuPlacement, ADescriptor);
    Tensor B(cpuPlacement, BDescriptor);
    Tensor C(cpuPlacement, CDescriptor);
    Tensor D(cpuPlacement, DDescriptor);
    Tensor A_d(gpuPlacement, ADescriptor);
    Tensor B_d(gpuPlacement, BDescriptor);
    Tensor C_d(gpuPlacement, CDescriptor);
    Tensor D_d(gpuPlacement, DDescriptor);
    Tensor D_h(cpuPlacement, DDescriptor);

    fillPaddedMatrix<__nv_bfloat16>(A, rowsA, colsA, ldA, 0.125f, -0.0625f, 0.25f);
    fillPaddedMatrix<__nv_bfloat16>(B, rowsB, colsB, ldB, -0.09375f, 0.15625f, -0.125f);
    fillPaddedMatrix<float>(C, m, n, ldC, 0.03125f, -0.046875f, 0.5f);
    fillPaddedMatrix<float>(D, m, n, ldD, 0.0f, 0.0f, -999.0f);

    constexpr float alpha = 0.75f;
    constexpr float beta = -1.25f;
    std::vector<float> expected = referenceGemm<__nv_bfloat16, __nv_bfloat16, float>(
        A, B, C, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB, alpha, beta);

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    C_d.copyFromAsync(C, stream);
    D_d.copyFromAsync(D, stream);
    stream.synchronize();

    CublasMatrixMultiply::instance().gemmUsingHeuristicKernelChoice(
        A_d,
        B_d,
        C_d,
        D_d,
        rowsA,
        colsA,
        rowsB,
        colsB,
        transposeA,
        transposeB,
        transposeC,
        &alpha,
        &beta,
        CublasMatmulDTypes{DataType::BF16, DataType::BF16, DataType::FP32, DataType::FP32},
        stream);

    D_h.copyFromAsync(D_d, stream);
    stream.synchronize();

    assertFp32MatrixClose(D_h, expected, m, n, ldD, 0.20f);
}

TEST(CublasMatrixMultiply, HeuristicGemmRejectsFp8InputsAndFp32OutputInTNLayoutWithoutExplicitScales) {
    constexpr int gpuNum = 0;
    if (!gpuSupportsFp8TensorCores(gpuNum)) {
        GTEST_SKIP() << "FP8 tensors require an FP8-capable GPU for this runtime validation test.";
    }

    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    constexpr int m = 16;
    constexpr int n = 16;
    constexpr int k = 16;
    constexpr int rowsA = k;
    constexpr int colsA = m;
    constexpr int rowsB = k;
    constexpr int colsB = n;
    constexpr int ldA = colsA;
    constexpr int ldB = colsB;
    constexpr int ldC = colsB;
    constexpr int ldD = colsB;
    constexpr bool transposeA = true;
    constexpr bool transposeB = false;
    constexpr bool transposeC = false;

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, gpuNum);

    TensorDescriptor ADescriptor(DataType::FP8_E4M3, {static_cast<uint64_t>(rowsA), static_cast<uint64_t>(ldA)});
    TensorDescriptor BDescriptor(DataType::FP8_E5M2, {static_cast<uint64_t>(rowsB), static_cast<uint64_t>(ldB)});
    TensorDescriptor CDescriptor(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(ldC)});
    TensorDescriptor DDescriptor(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(ldD)});

    Tensor A(cpuPlacement, ADescriptor);
    Tensor B(cpuPlacement, BDescriptor);
    Tensor C(cpuPlacement, CDescriptor);
    Tensor D(cpuPlacement, DDescriptor);
    Tensor A_d(gpuPlacement, ADescriptor);
    Tensor B_d(gpuPlacement, BDescriptor);
    Tensor C_d(gpuPlacement, CDescriptor);
    Tensor D_d(gpuPlacement, DDescriptor);

    fillPaddedMatrix<__nv_fp8_e4m3>(A, rowsA, colsA, ldA, 0.125f, -0.125f, 0.0f);
    fillPaddedMatrix<__nv_fp8_e5m2>(B, rowsB, colsB, ldB, -0.125f, 0.0625f, 0.25f);
    fillPaddedMatrix<float>(C, m, n, ldC, 0.015625f, -0.03125f, 0.25f);
    fillPaddedMatrix<float>(D, m, n, ldD, 0.0f, 0.0f, -999.0f);

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    C_d.copyFromAsync(C, stream);
    D_d.copyFromAsync(D, stream);
    stream.synchronize();

    constexpr float alpha = 1.0f;
    constexpr float beta = 0.5f;

    try {
        CublasMatrixMultiply::instance().gemmUsingHeuristicKernelChoice(
            A_d,
            B_d,
            C_d,
            D_d,
            rowsA,
            colsA,
            rowsB,
            colsB,
            transposeA,
            transposeB,
            transposeC,
            &alpha,
            &beta,
            CublasMatmulDTypes{DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP32, DataType::FP32},
            stream);
        FAIL() << "Expected FP8-input / FP32-output GEMM to require explicit FP8 scale pointers.";
    } catch (const std::invalid_argument &e) {
        const std::string message(e.what());
        EXPECT_NE(message.find("FP8 GEMM scale configuration is incomplete"), std::string::npos) << message;
        EXPECT_NE(message.find("{A=FP8_E4M3, B=FP8_E5M2, C=FP32, D=FP32, compute=FP32}"), std::string::npos) << message;
        EXPECT_NE(message.find("A_SCALE_POINTER"), std::string::npos) << message;
        EXPECT_NE(message.find("B_SCALE_POINTER"), std::string::npos) << message;
    }
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8InputsAndFp32OutputInTNLayoutWithExplicitTensorwideScalesAndWorkspace) {
    constexpr int gpuNum = 0;
    if (!gpuSupportsFp8TensorCores(gpuNum)) {
        GTEST_SKIP() << "FP8 GEMM kernels require an FP8-capable GPU.";
    }

    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    constexpr int m = 128;
    constexpr int n = 128;
    constexpr int k = 128;
    constexpr int rowsA = k;
    constexpr int colsA = m;
    constexpr int rowsB = k;
    constexpr int colsB = n;
    constexpr int ldA = colsA;
    constexpr int ldB = colsB;
    constexpr int ldC = colsB;
    constexpr int ldD = colsB;
    constexpr bool transposeA = true;
    constexpr bool transposeB = false;
    constexpr bool transposeC = false;

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, gpuNum);

    TensorDescriptor ADescriptor(DataType::FP8_E4M3, {static_cast<uint64_t>(rowsA), static_cast<uint64_t>(ldA)});
    TensorDescriptor BDescriptor(DataType::FP8_E5M2, {static_cast<uint64_t>(rowsB), static_cast<uint64_t>(ldB)});
    TensorDescriptor CDescriptor(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(ldC)});
    TensorDescriptor DDescriptor(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(ldD)});

    Tensor A(cpuPlacement, ADescriptor);
    Tensor B(cpuPlacement, BDescriptor);
    Tensor C(cpuPlacement, CDescriptor);
    Tensor D(cpuPlacement, DDescriptor);
    Tensor A_d(gpuPlacement, ADescriptor);
    Tensor B_d(gpuPlacement, BDescriptor);
    Tensor C_d(gpuPlacement, CDescriptor);
    Tensor D_d(gpuPlacement, DDescriptor);
    Tensor D_h(cpuPlacement, DDescriptor);

    fillPaddedMatrix<__nv_fp8_e4m3>(A, rowsA, colsA, ldA, 0.0625f, -0.03125f, 0.125f);
    fillPaddedMatrix<__nv_fp8_e5m2>(B, rowsB, colsB, ldB, -0.03125f, 0.0625f, -0.0625f);
    fillPaddedMatrix<float>(C, m, n, ldC, 0.015625f, -0.03125f, 0.25f);
    fillPaddedMatrix<float>(D, m, n, ldD, 0.0f, 0.0f, -999.0f);

    constexpr float alpha = 0.75f;
    constexpr float beta = -0.5f;
    constexpr float aScale = 0.5f;
    constexpr float bScale = 0.25f;
    constexpr float cScale = 2.0f;

    std::vector<float> expected = referenceGemm<__nv_fp8_e4m3, __nv_fp8_e5m2, float>(
        A, B, C, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB, alpha, beta, aScale, bScale, cScale);

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    C_d.copyFromAsync(C, stream);
    D_d.copyFromAsync(D, stream);
    stream.synchronize();

    ScopedDeviceFp8MatmulScales scales(stream, aScale, bScale, cScale);
    const CublasMatmulDTypes dataTypes{DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP32, DataType::FP32};

    try {
        CublasMatrixMultiply::instance().chooseOptimalGemmKernel(gpuNum,
                                                                 rowsA,
                                                                 colsA,
                                                                 rowsB,
                                                                 colsB,
                                                                 ldA,
                                                                 ldB,
                                                                 ldC,
                                                                 ldD,
                                                                 transposeA,
                                                                 transposeB,
                                                                 transposeC,
                                                                 dataTypes,
                                                                 scales.inputAndCScales(),
                                                                 false);
    } catch (const std::runtime_error &e) {
        if (isCublasLtHeuristicAvailabilityError(e) ||
            std::string(e.what()).find("could not find any cuBLASLt kernel candidates") != std::string::npos) {
            GTEST_SKIP() << "cuBLASLt did not expose a usable workspace-backed FP8 scaled kernel for this descriptor: " << e.what();
        }
        throw;
    }

    bool kernelWillRunOnGpu = false;
    const uint64_t workspaceSizeInBytes = CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(gpuNum,
                                                                                                       rowsA,
                                                                                                       colsA,
                                                                                                       rowsB,
                                                                                                       colsB,
                                                                                                       ldA,
                                                                                                       ldB,
                                                                                                       ldC,
                                                                                                       ldD,
                                                                                                       transposeA,
                                                                                                       transposeB,
                                                                                                       transposeC,
                                                                                                       dataTypes,
                                                                                                       scales.inputAndCScales(),
                                                                                                       kernelWillRunOnGpu);
    ASSERT_TRUE(kernelWillRunOnGpu);

    std::optional<Tensor> workspace_d;
    if (workspaceSizeInBytes > 0) {
        workspace_d = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {workspaceSizeInBytes}));
    }

    CublasMatrixMultiply::instance().gemm(A_d,
                                          B_d,
                                          C_d,
                                          D_d,
                                          workspace_d,
                                          rowsA,
                                          colsA,
                                          rowsB,
                                          colsB,
                                          transposeA,
                                          transposeB,
                                          transposeC,
                                          &alpha,
                                          &beta,
                                          dataTypes,
                                          scales.inputAndCScales(),
                                          stream);

    D_h.copyFromAsync(D_d, stream);
    stream.synchronize();

    assertFp32MatrixClose(D_h, expected, m, n, ldD, 1.0f);
}

namespace {

template <typename T>
DataType surfaceThorDataType();

template <>
DataType surfaceThorDataType<float>() {
    return DataType::FP32;
}

template <>
DataType surfaceThorDataType<half>() {
    return DataType::FP16;
}

template <>
DataType surfaceThorDataType<__nv_bfloat16>() {
    return DataType::BF16;
}

template <>
DataType surfaceThorDataType<int8_t>() {
    return DataType::INT8;
}

template <typename T>
T surfaceValueFromFloat(float value);

template <>
float surfaceValueFromFloat<float>(float value) {
    return value;
}

template <>
half surfaceValueFromFloat<half>(float value) {
    return __float2half(value);
}

template <>
__nv_bfloat16 surfaceValueFromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template <>
int8_t surfaceValueFromFloat<int8_t>(float value) {
    value = std::round(value);
    value = std::max(-127.0f, std::min(127.0f, value));
    return static_cast<int8_t>(value);
}

template <typename T>
float surfaceValueToFloat(T value) {
    return static_cast<float>(value);
}

template <>
float surfaceValueToFloat<float>(float value) {
    return value;
}

template <>
float surfaceValueToFloat<half>(half value) {
    return __half2float(value);
}

template <>
float surfaceValueToFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <>
float surfaceValueToFloat<int8_t>(int8_t value) {
    return static_cast<float>(value);
}

template <typename T>
void fillSurfacePaddedMatrix(Tensor &tensor, int rows, int cols, int ld, float rowScale, float colScale, float offset) {
    T *mem = reinterpret_cast<T *>(tensor.getMemPtr());
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < ld; ++col) {
            float value = 0.0f;
            if (col < cols) {
                value = offset + rowScale * static_cast<float>((row % 7) - 3) + colScale * static_cast<float>((col % 5) - 2);
            }
            mem[row * ld + col] = surfaceValueFromFloat<T>(value);
        }
    }
}

template <typename TA, typename TB, typename TC>
std::vector<float> referenceSurfaceGemm(const Tensor &A,
                                        const Tensor &B,
                                        const Tensor &C,
                                        int rowsA,
                                        int colsA,
                                        int rowsB,
                                        int colsB,
                                        int ldA,
                                        int ldB,
                                        int ldC,
                                        bool transposeA,
                                        bool transposeB,
                                        float alpha,
                                        float beta) {
    const TA *a = reinterpret_cast<const TA *>(A.getMemPtr());
    const TB *b = reinterpret_cast<const TB *>(B.getMemPtr());
    const TC *c = reinterpret_cast<const TC *>(C.getMemPtr());

    const int rowsD = transposeA ? colsA : rowsA;
    const int colsD = transposeB ? rowsB : colsB;
    const int inner = transposeA ? rowsA : colsA;

    std::vector<float> expected(static_cast<size_t>(rowsD) * static_cast<size_t>(colsD), 0.0f);

    for (int row = 0; row < rowsD; ++row) {
        for (int col = 0; col < colsD; ++col) {
            float accum = 0.0f;
            for (int k = 0; k < inner; ++k) {
                const float av = transposeA ? surfaceValueToFloat(a[k * ldA + row]) : surfaceValueToFloat(a[row * ldA + k]);
                const float bv = transposeB ? surfaceValueToFloat(b[col * ldB + k]) : surfaceValueToFloat(b[k * ldB + col]);
                accum += av * bv;
            }

            expected[static_cast<size_t>(row) * static_cast<size_t>(colsD) + static_cast<size_t>(col)] =
                alpha * accum + beta * surfaceValueToFloat(c[row * ldC + col]);
        }
    }

    return expected;
}

template <typename TD>
void assertSurfaceMatrixClose(const Tensor &D, const std::vector<float> &expected, int rows, int cols, int ld, float tolerance) {
    const TD *d = reinterpret_cast<const TD *>(D.getMemPtr());

    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const float got = surfaceValueToFloat(d[row * ld + col]);
            const float want = expected[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col)];
            ASSERT_NEAR(got, want, tolerance) << "row=" << row << " col=" << col;
        }
    }
}

bool isCublasLtSurfaceAvailabilityError(const std::exception &e) {
    const std::string message(e.what());
    return message.find("CUBLAS_STATUS_NOT_SUPPORTED") != std::string::npos ||
           message.find("CUBLAS_STATUS_ARCH_MISMATCH") != std::string::npos ||
           message.find("CUBLAS_STATUS_NOT_INITIALIZED") != std::string::npos;
}

template <typename TA, typename TB, typename TD>
void runHeuristicMatmulSurfaceCase(
    int gpuNum, int rowsA, int colsA, int rowsB, int colsB, bool transposeA, bool transposeB, float tolerance) {
    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    const int rowsD = transposeA ? colsA : rowsA;
    const int colsD = transposeB ? rowsB : colsB;
    const int ldA = colsA;
    const int ldB = colsB;
    const int ldD = colsD;

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, gpuNum);

    TensorDescriptor ADescriptor(surfaceThorDataType<TA>(), {static_cast<uint64_t>(rowsA), static_cast<uint64_t>(ldA)});
    TensorDescriptor BDescriptor(surfaceThorDataType<TB>(), {static_cast<uint64_t>(rowsB), static_cast<uint64_t>(ldB)});
    TensorDescriptor DDescriptor(surfaceThorDataType<TD>(), {static_cast<uint64_t>(rowsD), static_cast<uint64_t>(ldD)});

    Tensor A(cpuPlacement, ADescriptor);
    Tensor B(cpuPlacement, BDescriptor);
    Tensor D(cpuPlacement, DDescriptor);
    Tensor A_d(gpuPlacement, ADescriptor);
    Tensor B_d(gpuPlacement, BDescriptor);
    Tensor D_d(gpuPlacement, DDescriptor);
    Tensor D_h(cpuPlacement, DDescriptor);

    fillSurfacePaddedMatrix<TA>(A, rowsA, colsA, ldA, 0.125f, -0.0625f, 0.25f);
    fillSurfacePaddedMatrix<TB>(B, rowsB, colsB, ldB, -0.09375f, 0.15625f, -0.125f);
    fillSurfacePaddedMatrix<TD>(D, rowsD, colsD, ldD, 0.0f, 0.0f, -7.0f);

    const std::vector<float> expected =
        referenceSurfaceGemm<TA, TB, TD>(A, B, D, rowsA, colsA, rowsB, colsB, ldA, ldB, ldD, transposeA, transposeB, 1.0f, 0.0f);

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    D_d.copyFromAsync(D, stream);
    stream.synchronize();

    CublasMatrixMultiply::instance().multiplyUsingHeuristicKernelChoice(
        A_d,
        B_d,
        D_d,
        rowsA,
        colsA,
        rowsB,
        colsB,
        transposeA,
        transposeB,
        false,
        false,
        CublasMatrixMultiply::MatmulDataTypes{
            surfaceThorDataType<TA>(), surfaceThorDataType<TB>(), surfaceThorDataType<TD>(), surfaceThorDataType<TD>()},
        stream);

    D_h.copyFromAsync(D_d, stream);
    stream.synchronize();

    assertSurfaceMatrixClose<TD>(D_h, expected, rowsD, colsD, ldD, tolerance);
}

template <typename TA, typename TB, typename TC, typename TD>
void runHeuristicGemmSurfaceCase(
    int gpuNum, int rowsA, int colsA, int rowsB, int colsB, bool transposeA, bool transposeB, float alpha, float beta, float tolerance) {
    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    constexpr bool transposeC = false;

    const int rowsD = transposeA ? colsA : rowsA;
    const int colsD = transposeB ? rowsB : colsB;
    const int ldA = colsA;
    const int ldB = colsB;
    const int ldC = colsD;
    const int ldD = colsD;

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, gpuNum);

    TensorDescriptor ADescriptor(surfaceThorDataType<TA>(), {static_cast<uint64_t>(rowsA), static_cast<uint64_t>(ldA)});
    TensorDescriptor BDescriptor(surfaceThorDataType<TB>(), {static_cast<uint64_t>(rowsB), static_cast<uint64_t>(ldB)});
    TensorDescriptor CDescriptor(surfaceThorDataType<TC>(), {static_cast<uint64_t>(rowsD), static_cast<uint64_t>(ldC)});
    TensorDescriptor DDescriptor(surfaceThorDataType<TD>(), {static_cast<uint64_t>(rowsD), static_cast<uint64_t>(ldD)});

    Tensor A(cpuPlacement, ADescriptor);
    Tensor B(cpuPlacement, BDescriptor);
    Tensor C(cpuPlacement, CDescriptor);
    Tensor D(cpuPlacement, DDescriptor);
    Tensor A_d(gpuPlacement, ADescriptor);
    Tensor B_d(gpuPlacement, BDescriptor);
    Tensor C_d(gpuPlacement, CDescriptor);
    Tensor D_d(gpuPlacement, DDescriptor);
    Tensor D_h(cpuPlacement, DDescriptor);

    fillSurfacePaddedMatrix<TA>(A, rowsA, colsA, ldA, 0.125f, -0.0625f, 0.25f);
    fillSurfacePaddedMatrix<TB>(B, rowsB, colsB, ldB, -0.09375f, 0.15625f, -0.125f);
    fillSurfacePaddedMatrix<TC>(C, rowsD, colsD, ldC, 0.03125f, -0.046875f, 0.5f);
    fillSurfacePaddedMatrix<TD>(D, rowsD, colsD, ldD, 0.0f, 0.0f, -7.0f);

    const std::vector<float> expected =
        referenceSurfaceGemm<TA, TB, TC>(A, B, C, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB, alpha, beta);

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    C_d.copyFromAsync(C, stream);
    D_d.copyFromAsync(D, stream);
    stream.synchronize();

    CublasMatrixMultiply::instance().gemmUsingHeuristicKernelChoice(
        A_d,
        B_d,
        C_d,
        D_d,
        rowsA,
        colsA,
        rowsB,
        colsB,
        transposeA,
        transposeB,
        transposeC,
        &alpha,
        &beta,
        CublasMatrixMultiply::MatmulDataTypes{
            surfaceThorDataType<TA>(), surfaceThorDataType<TB>(), surfaceThorDataType<TC>(), surfaceThorDataType<TD>()},
        stream);

    D_h.copyFromAsync(D_d, stream);
    stream.synchronize();

    assertSurfaceMatrixClose<TD>(D_h, expected, rowsD, colsD, ldD, tolerance);
}

}  // namespace

TEST(CublasMatrixMultiply, HeuristicMatmulSupportsFp16InputsAndFp32Output) {
    runHeuristicMatmulSurfaceCase<half, half, float>(0, 24, 32, 32, 20, false, false, 0.08f);
}

TEST(CublasMatrixMultiply, HeuristicMatmulSupportsBf16InputsAndFp32Output) {
    constexpr int gpuNum = 0;
    if (!gpuSupportsBf16TensorCores(gpuNum)) {
        GTEST_SKIP() << "BF16 GEMM kernels require an Ampere-or-newer GPU.";
    }

    runHeuristicMatmulSurfaceCase<__nv_bfloat16, __nv_bfloat16, float>(gpuNum, 24, 32, 32, 20, false, false, 0.25f);
}

TEST(CublasMatrixMultiply, HeuristicGemmSupportsFp16InputsAndFp32Output) {
    runHeuristicGemmSurfaceCase<half, half, float, float>(0, 24, 32, 32, 20, false, false, 0.75f, -1.25f, 0.10f);
}

TEST(CublasMatrixMultiply, HeuristicGemmSupportsBf16SameTypeCAndD) {
    constexpr int gpuNum = 0;
    if (!gpuSupportsBf16TensorCores(gpuNum)) {
        GTEST_SKIP() << "BF16 GEMM kernels require an Ampere-or-newer GPU.";
    }

    runHeuristicGemmSurfaceCase<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(
        gpuNum, 24, 32, 32, 20, false, false, 0.75f, -0.5f, 0.75f);
}

TEST(CublasMatrixMultiply, HeuristicGemmSupportsInt8InputsAndFp32OutputInTNLayout) {
    constexpr int gpuNum = 0;
    if (!gpuComputeCapabilityAtLeast(gpuNum, 7, 5)) {
        GTEST_SKIP() << "INT8 tensor core GEMM kernels require a Turing-or-newer GPU.";
    }

    // Regular-layout IMMA has stricter requirements than the floating-point path:
    // pointers aligned, leading dimensions multiples of 4, m/k multiples of 4, and TN layout.
    // Use square-ish multiples to avoid accidentally testing an unsupported descriptor shape.
    try {
        runHeuristicGemmSurfaceCase<int8_t, int8_t, float, float>(gpuNum,
                                                                  64,  // rowsA = k because transposeA=true
                                                                  32,  // colsA = m
                                                                  64,  // rowsB = k
                                                                  48,  // colsB = n
                                                                  true,
                                                                  false,
                                                                  1.0f,
                                                                  0.5f,
                                                                  1.0e-3f);
    } catch (const std::runtime_error &e) {
        if (isCublasLtSurfaceAvailabilityError(e)) {
            GTEST_SKIP() << "cuBLASLt did not expose a usable INT8->FP32 heuristic for this descriptor: " << e.what();
        }
        throw;
    }
}

TEST(CublasMatrixMultiply, HeuristicMatmulSupportsInt8InputsAndFp32OutputInTNLayout) {
    constexpr int gpuNum = 0;
    if (!gpuComputeCapabilityAtLeast(gpuNum, 7, 5)) {
        GTEST_SKIP() << "INT8 tensor core GEMM kernels require a Turing-or-newer GPU.";
    }

    try {
        runHeuristicMatmulSurfaceCase<int8_t, int8_t, float>(gpuNum,
                                                             64,  // rowsA = k because transposeA=true
                                                             32,  // colsA = m
                                                             64,  // rowsB = k
                                                             48,  // colsB = n
                                                             true,
                                                             false,
                                                             1.0e-3f);
    } catch (const std::runtime_error &e) {
        if (isCublasLtSurfaceAvailabilityError(e)) {
            GTEST_SKIP() << "cuBLASLt did not expose a usable INT8->FP32 heuristic for this descriptor: " << e.what();
        }
        throw;
    }
}

namespace {

template <typename T>
DataType supportedFp8ThorDataType();

template <>
DataType supportedFp8ThorDataType<float>() {
    return DataType::FP32;
}

template <>
DataType supportedFp8ThorDataType<half>() {
    return DataType::FP16;
}

template <>
DataType supportedFp8ThorDataType<__nv_bfloat16>() {
    return DataType::BF16;
}

template <>
DataType supportedFp8ThorDataType<__nv_fp8_e4m3>() {
    return DataType::FP8_E4M3;
}

template <>
DataType supportedFp8ThorDataType<__nv_fp8_e5m2>() {
    return DataType::FP8_E5M2;
}

template <typename T>
T supportedFp8ValueFromFloat(float value);

template <>
float supportedFp8ValueFromFloat<float>(float value) {
    return value;
}

template <>
half supportedFp8ValueFromFloat<half>(float value) {
    return __float2half(value);
}

template <>
__nv_bfloat16 supportedFp8ValueFromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template <>
__nv_fp8_e4m3 supportedFp8ValueFromFloat<__nv_fp8_e4m3>(float value) {
    return __nv_fp8_e4m3(value);
}

template <>
__nv_fp8_e5m2 supportedFp8ValueFromFloat<__nv_fp8_e5m2>(float value) {
    return __nv_fp8_e5m2(value);
}

template <typename T>
float supportedFp8ValueToFloat(T value) {
    return static_cast<float>(value);
}

template <>
float supportedFp8ValueToFloat<float>(float value) {
    return value;
}

template <>
float supportedFp8ValueToFloat<half>(half value) {
    return __half2float(value);
}

template <>
float supportedFp8ValueToFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <>
float supportedFp8ValueToFloat<__nv_fp8_e4m3>(__nv_fp8_e4m3 value) {
    return static_cast<float>(value);
}

template <>
float supportedFp8ValueToFloat<__nv_fp8_e5m2>(__nv_fp8_e5m2 value) {
    return static_cast<float>(value);
}

template <typename T>
void fillSupportedFp8PaddedMatrix(Tensor &tensor, int rows, int cols, int ld, float rowScale, float colScale, float offset) {
    T *mem = reinterpret_cast<T *>(tensor.getMemPtr());
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < ld; ++col) {
            float value = 0.0f;
            if (col < cols) {
                value = offset + rowScale * static_cast<float>((row % 7) - 3) + colScale * static_cast<float>((col % 5) - 2);
            }
            mem[row * ld + col] = supportedFp8ValueFromFloat<T>(value);
        }
    }
}

template <typename TA, typename TB, typename TC>
std::vector<float> referenceSupportedFp8Gemm(const Tensor &A,
                                             const Tensor &B,
                                             const Tensor &C,
                                             int rowsA,
                                             int colsA,
                                             int rowsB,
                                             int colsB,
                                             int ldA,
                                             int ldB,
                                             int ldC,
                                             bool transposeA,
                                             bool transposeB,
                                             float alpha,
                                             float beta) {
    const TA *a = reinterpret_cast<const TA *>(A.getMemPtr());
    const TB *b = reinterpret_cast<const TB *>(B.getMemPtr());
    const TC *c = reinterpret_cast<const TC *>(C.getMemPtr());

    const int rowsD = transposeA ? colsA : rowsA;
    const int colsD = transposeB ? rowsB : colsB;
    const int inner = transposeA ? rowsA : colsA;

    std::vector<float> expected(static_cast<size_t>(rowsD) * static_cast<size_t>(colsD), 0.0f);

    for (int row = 0; row < rowsD; ++row) {
        for (int col = 0; col < colsD; ++col) {
            float accum = 0.0f;
            for (int k = 0; k < inner; ++k) {
                const float av = transposeA ? supportedFp8ValueToFloat(a[k * ldA + row]) : supportedFp8ValueToFloat(a[row * ldA + k]);
                const float bv = transposeB ? supportedFp8ValueToFloat(b[col * ldB + k]) : supportedFp8ValueToFloat(b[k * ldB + col]);
                accum += av * bv;
            }

            expected[static_cast<size_t>(row) * static_cast<size_t>(colsD) + static_cast<size_t>(col)] =
                alpha * accum + beta * supportedFp8ValueToFloat(c[row * ldC + col]);
        }
    }

    return expected;
}

template <typename TD>
void assertSupportedFp8MatrixClose(const Tensor &D, const std::vector<float> &expected, int rows, int cols, int ld, float tolerance) {
    const TD *d = reinterpret_cast<const TD *>(D.getMemPtr());

    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const float got = supportedFp8ValueToFloat(d[row * ld + col]);
            const float want = expected[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col)];
            ASSERT_NEAR(got, want, tolerance) << "row=" << row << " col=" << col;
        }
    }
}

bool isSupportedFp8CublasLtAvailabilityError(const std::exception &e) {
    const std::string message(e.what());
    return message.find("CUBLAS_STATUS_NOT_SUPPORTED") != std::string::npos ||
           message.find("CUBLAS_STATUS_ARCH_MISMATCH") != std::string::npos ||
           message.find("CUBLAS_STATUS_NOT_INITIALIZED") != std::string::npos;
}

template <typename TA, typename TB, typename TD>
void runSupportedFp8OptimalMatmulCase(int gpuNum, float tolerance) {
    if (!gpuSupportsFp8TensorCores(gpuNum)) {
        GTEST_SKIP() << "FP8 GEMM kernels require an FP8-capable GPU.";
    }

    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    constexpr int m = 256;
    constexpr int n = 256;
    constexpr int k = 256;

    // FP8 cuBLASLt path: TN.
    constexpr int rowsA = k;
    constexpr int colsA = m;
    constexpr int rowsB = k;
    constexpr int colsB = n;
    constexpr int ldA = colsA;
    constexpr int ldB = colsB;
    constexpr int ldD = colsB;
    constexpr bool transposeA = true;
    constexpr bool transposeB = false;

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, gpuNum);

    TensorDescriptor ADescriptor(supportedFp8ThorDataType<TA>(), {static_cast<uint64_t>(rowsA), static_cast<uint64_t>(ldA)});
    TensorDescriptor BDescriptor(supportedFp8ThorDataType<TB>(), {static_cast<uint64_t>(rowsB), static_cast<uint64_t>(ldB)});
    TensorDescriptor DDescriptor(supportedFp8ThorDataType<TD>(), {static_cast<uint64_t>(m), static_cast<uint64_t>(ldD)});

    Tensor A(cpuPlacement, ADescriptor);
    Tensor B(cpuPlacement, BDescriptor);
    Tensor D(cpuPlacement, DDescriptor);
    Tensor A_d(gpuPlacement, ADescriptor);
    Tensor B_d(gpuPlacement, BDescriptor);
    Tensor D_d(gpuPlacement, DDescriptor);
    Tensor D_h(cpuPlacement, DDescriptor);

    fillSupportedFp8PaddedMatrix<TA>(A, rowsA, colsA, ldA, 0.03125f, -0.015625f, 0.0625f);
    fillSupportedFp8PaddedMatrix<TB>(B, rowsB, colsB, ldB, -0.015625f, 0.03125f, -0.03125f);
    fillSupportedFp8PaddedMatrix<TD>(D, m, n, ldD, 0.0f, 0.0f, -7.0f);

    const std::vector<float> expected =
        referenceSupportedFp8Gemm<TA, TB, TD>(A, B, D, rowsA, colsA, rowsB, colsB, ldA, ldB, ldD, transposeA, transposeB, 1.0f, 0.0f);

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    D_d.copyFromAsync(D, stream);
    stream.synchronize();

    ScopedDeviceFp8MatmulScales scales(stream, 1.0f, 1.0f);

    const auto dataTypes = CublasMatrixMultiply::MatmulDataTypes{
        supportedFp8ThorDataType<TA>(), supportedFp8ThorDataType<TB>(), supportedFp8ThorDataType<TD>(), supportedFp8ThorDataType<TD>()};
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;

    try {
        CublasMatrixMultiply::instance().chooseOptimalGemmKernel(
            gpuNum, rowsA, colsA, rowsB, colsB, ldA, ldB, ldD, ldD, transposeA, transposeB, false, dataTypes, scales.inputScales(), false);

        bool kernelWillRunOnGpu = false;
        const uint64_t workspaceSizeInBytes = CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(gpuNum,
                                                                                                           rowsA,
                                                                                                           colsA,
                                                                                                           rowsB,
                                                                                                           colsB,
                                                                                                           ldA,
                                                                                                           ldB,
                                                                                                           ldD,
                                                                                                           ldD,
                                                                                                           transposeA,
                                                                                                           transposeB,
                                                                                                           false,
                                                                                                           dataTypes,
                                                                                                           scales.inputScales(),
                                                                                                           kernelWillRunOnGpu);
        ASSERT_TRUE(kernelWillRunOnGpu);

        std::optional<Tensor> workspace_d;
        if (workspaceSizeInBytes > 0) {
            workspace_d = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {workspaceSizeInBytes}));
        }

        CublasMatrixMultiply::instance().gemm(A_d,
                                              B_d,
                                              D_d,
                                              D_d,
                                              workspace_d,
                                              rowsA,
                                              colsA,
                                              rowsB,
                                              colsB,
                                              transposeA,
                                              transposeB,
                                              false,
                                              &alpha,
                                              &beta,
                                              dataTypes,
                                              scales.inputScales(),
                                              stream);
    } catch (const std::runtime_error &e) {
        if (isSupportedFp8CublasLtAvailabilityError(e) ||
            std::string(e.what()).find("could not find any cuBLASLt kernel candidates") != std::string::npos) {
            GTEST_SKIP() << "cuBLASLt did not expose a usable workspace-backed kernel for this supported FP8 descriptor: " << e.what();
        }
        throw;
    }

    D_h.copyFromAsync(D_d, stream);
    stream.synchronize();

    assertSupportedFp8MatrixClose<TD>(D_h, expected, m, n, ldD, tolerance);
}

template <typename TA, typename TB, typename TC, typename TD>
void runSupportedFp8OptimalGemmCase(int gpuNum, float alpha, float beta, float tolerance) {
    if (!gpuSupportsFp8TensorCores(gpuNum)) {
        GTEST_SKIP() << "FP8 GEMM kernels require an FP8-capable GPU.";
    }

    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    constexpr int m = 129;
    constexpr int n = 128;
    constexpr int k = 128;

    // FP8 cuBLASLt path: TN.
    constexpr int rowsA = k;
    constexpr int colsA = m;
    constexpr int rowsB = k;
    constexpr int colsB = n;
    constexpr int ldA = colsA;
    constexpr int ldB = colsB;
    constexpr int ldC = colsB;
    constexpr int ldD = colsB;
    constexpr bool transposeA = true;
    constexpr bool transposeB = false;
    constexpr bool transposeC = false;

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, gpuNum);

    TensorDescriptor ADescriptor(supportedFp8ThorDataType<TA>(), {static_cast<uint64_t>(rowsA), static_cast<uint64_t>(ldA)});
    TensorDescriptor BDescriptor(supportedFp8ThorDataType<TB>(), {static_cast<uint64_t>(rowsB), static_cast<uint64_t>(ldB)});
    TensorDescriptor CDescriptor(supportedFp8ThorDataType<TC>(), {static_cast<uint64_t>(m), static_cast<uint64_t>(ldC)});
    TensorDescriptor DDescriptor(supportedFp8ThorDataType<TD>(), {static_cast<uint64_t>(m), static_cast<uint64_t>(ldD)});

    Tensor A(cpuPlacement, ADescriptor);
    Tensor B(cpuPlacement, BDescriptor);
    Tensor C(cpuPlacement, CDescriptor);
    Tensor D(cpuPlacement, DDescriptor);
    Tensor A_d(gpuPlacement, ADescriptor);
    Tensor B_d(gpuPlacement, BDescriptor);
    Tensor C_d(gpuPlacement, CDescriptor);
    Tensor D_d(gpuPlacement, DDescriptor);
    Tensor D_h(cpuPlacement, DDescriptor);

    fillSupportedFp8PaddedMatrix<TA>(A, rowsA, colsA, ldA, 0.03125f, -0.015625f, 0.0625f);
    fillSupportedFp8PaddedMatrix<TB>(B, rowsB, colsB, ldB, -0.015625f, 0.03125f, -0.03125f);
    fillSupportedFp8PaddedMatrix<TC>(C, m, n, ldC, 0.0078125f, -0.015625f, 0.125f);
    fillSupportedFp8PaddedMatrix<TD>(D, m, n, ldD, 0.0f, 0.0f, -7.0f);

    const std::vector<float> expected =
        referenceSupportedFp8Gemm<TA, TB, TC>(A, B, C, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, transposeA, transposeB, alpha, beta);

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    C_d.copyFromAsync(C, stream);
    D_d.copyFromAsync(D, stream);
    stream.synchronize();

    ScopedDeviceFp8MatmulScales scales(stream, 1.0f, 1.0f);
    const CublasMatrixMultiply::Fp8MatmulScales fp8Scales = (supportedFp8ThorDataType<TD>() == DataType::FP8_E4M3 ||
                                                             supportedFp8ThorDataType<TD>() == DataType::FP8_E5M2)
                                                                ? scales.allScales()
                                                                : scales.inputScales();

    const auto dataTypes = CublasMatrixMultiply::MatmulDataTypes{
        supportedFp8ThorDataType<TA>(), supportedFp8ThorDataType<TB>(), supportedFp8ThorDataType<TC>(), supportedFp8ThorDataType<TD>()};

    try {
        CublasMatrixMultiply::instance().chooseOptimalGemmKernel(
            gpuNum, rowsA, colsA, rowsB, colsB, ldA, ldB, ldC, ldD, transposeA, transposeB, transposeC, dataTypes, fp8Scales, false);

        bool kernelWillRunOnGpu = false;
        const uint64_t workspaceSizeInBytes = CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(gpuNum,
                                                                                                           rowsA,
                                                                                                           colsA,
                                                                                                           rowsB,
                                                                                                           colsB,
                                                                                                           ldA,
                                                                                                           ldB,
                                                                                                           ldC,
                                                                                                           ldD,
                                                                                                           transposeA,
                                                                                                           transposeB,
                                                                                                           transposeC,
                                                                                                           dataTypes,
                                                                                                           fp8Scales,
                                                                                                           kernelWillRunOnGpu);
        ASSERT_TRUE(kernelWillRunOnGpu);

        std::optional<Tensor> workspace_d;
        if (workspaceSizeInBytes > 0) {
            workspace_d = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {workspaceSizeInBytes}));
        }

        CublasMatrixMultiply::instance().gemm(A_d,
                                              B_d,
                                              C_d,
                                              D_d,
                                              workspace_d,
                                              rowsA,
                                              colsA,
                                              rowsB,
                                              colsB,
                                              transposeA,
                                              transposeB,
                                              transposeC,
                                              &alpha,
                                              &beta,
                                              dataTypes,
                                              fp8Scales,
                                              stream);
    } catch (const std::runtime_error &e) {
        if (isSupportedFp8CublasLtAvailabilityError(e) ||
            std::string(e.what()).find("could not find any cuBLASLt kernel candidates") != std::string::npos) {
            GTEST_SKIP() << "cuBLASLt did not expose a usable workspace-backed kernel for this supported FP8 descriptor: " << e.what();
        }
        throw;
    }

    D_h.copyFromAsync(D_d, stream);
    stream.synchronize();

    assertSupportedFp8MatrixClose<TD>(D_h, expected, m, n, ldD, tolerance);
}

struct PackedFp8GemmShape {
    int m;
    int n;
    int k;
    int rowsA;
    int colsA;
    int rowsB;
    int colsB;
    int ldA;
    int ldB;
    int ldC;
    int ldD;
    bool transposeA;
    bool transposeB;
    bool transposeC;
};

PackedFp8GemmShape makePackedFp8GemmShape(int m, int n, int k, bool transposeA, bool transposeB) {
    PackedFp8GemmShape shape{};
    shape.m = m;
    shape.n = n;
    shape.k = k;
    shape.transposeA = transposeA;
    shape.transposeB = transposeB;
    shape.transposeC = false;
    shape.rowsA = transposeA ? k : m;
    shape.colsA = transposeA ? m : k;
    shape.rowsB = transposeB ? n : k;
    shape.colsB = transposeB ? k : n;
    shape.ldA = shape.colsA;
    shape.ldB = shape.colsB;
    shape.ldC = n;
    shape.ldD = n;
    return shape;
}

const char *fp8LayoutName(bool transposeA, bool transposeB) {
    if (!transposeA && !transposeB) {
        return "NN";
    }
    if (!transposeA && transposeB) {
        return "NT";
    }
    if (transposeA && !transposeB) {
        return "TN";
    }
    return "TT";
}

PackedFp8GemmShape padLeadingDimensions(PackedFp8GemmShape shape, int padding) {
    shape.ldA += padding;
    shape.ldB += padding;
    shape.ldC += padding;
    shape.ldD += padding;
    return shape;
}

void expectRuntimeErrorContains(const std::function<void()> &fn, const std::string &expectedText) {
    try {
        fn();
        FAIL() << "Expected std::runtime_error containing: " << expectedText;
    } catch (const std::runtime_error &e) {
        const std::string message(e.what());
        EXPECT_NE(message.find(expectedText), std::string::npos) << message;
        EXPECT_EQ(message.find("CUBLAS_STATUS"), std::string::npos) << message;
    }
}

void expectFp8GemmSetupRejectsShape(const PackedFp8GemmShape &shape, const std::string &expectedText) {
    Stream stream(0);
    ScopedDeviceFp8MatmulScales scales(stream, 1.0f, 1.0f);
    const CublasMatrixMultiply::MatmulDataTypes dataTypes{
        DataType::FP8_E4M3,
        DataType::FP8_E5M2,
        DataType::FP32,
        DataType::FP32,
    };

    expectRuntimeErrorContains(
        [&]() {
            CublasMatrixMultiply::instance().chooseOptimalGemmKernel(0,
                                                                     shape.rowsA,
                                                                     shape.colsA,
                                                                     shape.rowsB,
                                                                     shape.colsB,
                                                                     shape.ldA,
                                                                     shape.ldB,
                                                                     shape.ldC,
                                                                     shape.ldD,
                                                                     shape.transposeA,
                                                                     shape.transposeB,
                                                                     shape.transposeC,
                                                                     dataTypes,
                                                                     scales.inputScales(),
                                                                     false);
        },
        expectedText);

    expectRuntimeErrorContains(
        [&]() {
            bool kernelWillRunOnGpu = false;
            (void)CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(0,
                                                                               shape.rowsA,
                                                                               shape.colsA,
                                                                               shape.rowsB,
                                                                               shape.colsB,
                                                                               shape.ldA,
                                                                               shape.ldB,
                                                                               shape.ldC,
                                                                               shape.ldD,
                                                                               shape.transposeA,
                                                                               shape.transposeB,
                                                                               shape.transposeC,
                                                                               dataTypes,
                                                                               scales.inputScales(),
                                                                               kernelWillRunOnGpu);
        },
        expectedText);
}

// FP8 inputs into FP32 C and D, in the shape's layout and leading dimensions, through chooseOptimalGemmKernel + gemm or
// through gemmUsingHeuristicKernelChoice; checked against the CPU.
void runFp8ToFp32GemmCase(int gpuNum, const PackedFp8GemmShape &shape, bool heuristic) {
    if (!gpuSupportsFp8TensorCores(gpuNum)) {
        GTEST_SKIP() << "FP8 GEMM kernels require an FP8-capable GPU.";
    }

    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    const bool transposeA = shape.transposeA;
    const bool transposeB = shape.transposeB;
    constexpr float alpha = 0.75f;
    constexpr float beta = -0.25f;

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, gpuNum);

    TensorDescriptor ADescriptor(DataType::FP8_E4M3,
                                 {static_cast<uint64_t>(shape.rowsA), static_cast<uint64_t>(shape.ldA)});
    TensorDescriptor BDescriptor(DataType::FP8_E5M2,
                                 {static_cast<uint64_t>(shape.rowsB), static_cast<uint64_t>(shape.ldB)});
    TensorDescriptor CDescriptor(DataType::FP32, {static_cast<uint64_t>(shape.m), static_cast<uint64_t>(shape.ldC)});
    TensorDescriptor DDescriptor(DataType::FP32, {static_cast<uint64_t>(shape.m), static_cast<uint64_t>(shape.ldD)});

    Tensor A(cpuPlacement, ADescriptor);
    Tensor B(cpuPlacement, BDescriptor);
    Tensor C(cpuPlacement, CDescriptor);
    Tensor D(cpuPlacement, DDescriptor);
    Tensor A_d(gpuPlacement, ADescriptor);
    Tensor B_d(gpuPlacement, BDescriptor);
    Tensor C_d(gpuPlacement, CDescriptor);
    Tensor D_d(gpuPlacement, DDescriptor);
    Tensor D_h(cpuPlacement, DDescriptor);

    fillSupportedFp8PaddedMatrix<__nv_fp8_e4m3>(A, shape.rowsA, shape.colsA, shape.ldA, 0.03125f, -0.015625f, 0.0625f);
    fillSupportedFp8PaddedMatrix<__nv_fp8_e5m2>(B, shape.rowsB, shape.colsB, shape.ldB, -0.015625f, 0.03125f, -0.03125f);
    fillSupportedFp8PaddedMatrix<float>(C, shape.m, shape.n, shape.ldC, 0.0078125f, -0.015625f, 0.125f);
    fillSupportedFp8PaddedMatrix<float>(D, shape.m, shape.n, shape.ldD, 0.0f, 0.0f, -7.0f);

    const std::vector<float> expected = referenceSupportedFp8Gemm<__nv_fp8_e4m3, __nv_fp8_e5m2, float>(A,
                                                                                                       B,
                                                                                                       C,
                                                                                                       shape.rowsA,
                                                                                                       shape.colsA,
                                                                                                       shape.rowsB,
                                                                                                       shape.colsB,
                                                                                                       shape.ldA,
                                                                                                       shape.ldB,
                                                                                                       shape.ldC,
                                                                                                       shape.transposeA,
                                                                                                       shape.transposeB,
                                                                                                       alpha,
                                                                                                       beta);
    // The FP8 inputs are exact and the products accumulate in FP32: a tight tolerance, so a misread layout fails.
    float largest = 1.0f;
    for (const float value : expected) {
        largest = std::max(largest, std::fabs(value));
    }
    const float tolerance = 1.0e-3f * largest;

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    C_d.copyFromAsync(C, stream);
    D_d.copyFromAsync(D, stream);
    stream.synchronize();

    ScopedDeviceFp8MatmulScales scales(stream, 1.0f, 1.0f, 1.0f);
    const CublasMatrixMultiply::MatmulDataTypes dataTypes{
        DataType::FP8_E4M3,
        DataType::FP8_E5M2,
        DataType::FP32,
        DataType::FP32,
    };

    try {
        if (heuristic) {
            CublasMatrixMultiply::instance().gemmUsingHeuristicKernelChoice(A_d,
                                                                            B_d,
                                                                            C_d,
                                                                            D_d,
                                                                            shape.rowsA,
                                                                            shape.colsA,
                                                                            shape.rowsB,
                                                                            shape.colsB,
                                                                            shape.transposeA,
                                                                            shape.transposeB,
                                                                            shape.transposeC,
                                                                            &alpha,
                                                                            &beta,
                                                                            dataTypes,
                                                                            scales.inputAndCScales(),
                                                                            stream);
            D_h.copyFromAsync(D_d, stream);
            stream.synchronize();
            assertFp32MatrixClose(D_h, expected, shape.m, shape.n, shape.ldD, tolerance);
            return;
        }

        CublasMatrixMultiply::instance().chooseOptimalGemmKernel(gpuNum,
                                                                 shape.rowsA,
                                                                 shape.colsA,
                                                                 shape.rowsB,
                                                                 shape.colsB,
                                                                 shape.ldA,
                                                                 shape.ldB,
                                                                 shape.ldC,
                                                                 shape.ldD,
                                                                 shape.transposeA,
                                                                 shape.transposeB,
                                                                 shape.transposeC,
                                                                 dataTypes,
                                                                 scales.inputAndCScales(),
                                                                 false);

        bool kernelWillRunOnGpu = false;
        const uint64_t workspaceSizeInBytes = CublasMatrixMultiply::instance().getGemmWorkspaceSizeInBytes(gpuNum,
                                                                                                           shape.rowsA,
                                                                                                           shape.colsA,
                                                                                                           shape.rowsB,
                                                                                                           shape.colsB,
                                                                                                           shape.ldA,
                                                                                                           shape.ldB,
                                                                                                           shape.ldC,
                                                                                                           shape.ldD,
                                                                                                           shape.transposeA,
                                                                                                           shape.transposeB,
                                                                                                           shape.transposeC,
                                                                                                           dataTypes,
                                                                                                           scales.inputAndCScales(),
                                                                                                           kernelWillRunOnGpu);
        ASSERT_TRUE(kernelWillRunOnGpu);

        std::optional<Tensor> workspace_d;
        if (workspaceSizeInBytes > 0) {
            workspace_d = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {workspaceSizeInBytes}));
        }

        CublasMatrixMultiply::instance().gemm(A_d,
                                              B_d,
                                              C_d,
                                              D_d,
                                              workspace_d,
                                              shape.rowsA,
                                              shape.colsA,
                                              shape.rowsB,
                                              shape.colsB,
                                              shape.transposeA,
                                              shape.transposeB,
                                              shape.transposeC,
                                              &alpha,
                                              &beta,
                                              dataTypes,
                                              scales.inputAndCScales(),
                                              stream);
    } catch (const std::runtime_error &e) {
        if (isSupportedFp8CublasLtAvailabilityError(e) ||
            std::string(e.what()).find("could not find any cuBLASLt kernel candidates") != std::string::npos) {
            GTEST_SKIP() << "cuBLASLt did not expose a usable FP8 kernel for external " << fp8LayoutName(transposeA, transposeB)
                         << " layout: " << e.what();
        }
        throw;
    }

    D_h.copyFromAsync(D_d, stream);
    stream.synchronize();

    assertFp32MatrixClose(D_h, expected, shape.m, shape.n, shape.ldD, tolerance);
}

}  // namespace

TEST(CublasMatrixMultiply, ChooseOptimalMatmulSupportsFp8E4m3InputsAndFp16OutputInTNLayout) {
    runSupportedFp8OptimalMatmulCase<__nv_fp8_e4m3, __nv_fp8_e4m3, half>(0, 0.75f);
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8MixedInputsAndBf16OutputInTNLayout) {
    runSupportedFp8OptimalGemmCase<__nv_fp8_e4m3, __nv_fp8_e5m2, __nv_bfloat16, __nv_bfloat16>(0, 0.75f, -0.5f, 1.0f);
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8InputsAndFp8E4m3OutputInTNLayout) {
    runSupportedFp8OptimalGemmCase<__nv_fp8_e4m3, __nv_fp8_e5m2, half, __nv_fp8_e4m3>(0, 0.75f, 0.25f, 1.0f);
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8InputsAndFp8E5m2OutputWhenInputPairIsNotBothE4m3InTNLayout) {
    runSupportedFp8OptimalGemmCase<__nv_fp8_e5m2, __nv_fp8_e4m3, __nv_bfloat16, __nv_fp8_e5m2>(0, 0.75f, 0.25f, 1.5f);
}

// FP8 runs in every layout as stored: cuBLASLt reads B then A column-major, with no transpose into a temporary.
TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8InputsAndFp32OutputInNNLayout) {
    runFp8ToFp32GemmCase(0, makePackedFp8GemmShape(64, 64, 64, false, false), false);
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8InputsAndFp32OutputInNTLayout) {
    runFp8ToFp32GemmCase(0, makePackedFp8GemmShape(64, 64, 64, false, true), false);
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8InputsAndFp32OutputInTNLayout) {
    runFp8ToFp32GemmCase(0, makePackedFp8GemmShape(64, 64, 64, true, false), false);
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8InputsAndFp32OutputInTTLayout) {
    runFp8ToFp32GemmCase(0, makePackedFp8GemmShape(64, 64, 64, true, true), false);
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8NonSquareShapesInEveryLayout) {
    for (const bool transposeA : {false, true}) {
        for (const bool transposeB : {false, true}) {
            SCOPED_TRACE(fp8LayoutName(transposeA, transposeB));
            runFp8ToFp32GemmCase(0, makePackedFp8GemmShape(96, 32, 160, transposeA, transposeB), false);
            if (HasFatalFailure() || IsSkipped()) {
                return;
            }
        }
    }
}

TEST(CublasMatrixMultiply, Fp8GemmRejectsOddNAndOddKBeforeCublasLt) {
    constexpr int gpuNum = 0;
    if (!gpuSupportsFp8TensorCores(gpuNum)) {
        GTEST_SKIP() << "FP8 tensors require an FP8-capable GPU for this validation test.";
    }

    PackedFp8GemmShape oddN = makePackedFp8GemmShape(64, 63, 64, true, false);
    expectFp8GemmSetupRejectsShape(oddN, "requires even N");

    PackedFp8GemmShape oddK = makePackedFp8GemmShape(64, 64, 63, true, false);
    expectFp8GemmSetupRejectsShape(oddK, "requires even K");
}

TEST(CublasMatrixMultiply, ChooseOptimalGemmSupportsFp8PaddedLeadingDimensionsInEveryLayout) {
    for (const bool transposeA : {false, true}) {
        for (const bool transposeB : {false, true}) {
            SCOPED_TRACE(fp8LayoutName(transposeA, transposeB));
            runFp8ToFp32GemmCase(0, padLeadingDimensions(makePackedFp8GemmShape(64, 64, 64, transposeA, transposeB), 16), false);
            if (HasFatalFailure() || IsSkipped()) {
                return;
            }
        }
    }
}

TEST(CublasMatrixMultiply, HeuristicGemmSupportsFp8InEveryLayout) {
    for (const bool transposeA : {false, true}) {
        for (const bool transposeB : {false, true}) {
            SCOPED_TRACE(fp8LayoutName(transposeA, transposeB));
            runFp8ToFp32GemmCase(0, makePackedFp8GemmShape(64, 32, 96, transposeA, transposeB), true);
            if (HasFatalFailure() || IsSkipped()) {
                return;
            }
            runFp8ToFp32GemmCase(0, padLeadingDimensions(makePackedFp8GemmShape(64, 32, 96, transposeA, transposeB), 16), true);
            if (HasFatalFailure() || IsSkipped()) {
                return;
            }
        }
    }
}

static float geluApproxDerivativeForCublasLt(float x) {
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    constexpr float cubic_coeff = 0.044715f;
    const float x2 = x * x;
    const float u = sqrt_2_over_pi * (x + cubic_coeff * x * x2);
    const float t = std::tanh(u);
    const float sech2 = 1.0f - t * t;
    const float du_dx = sqrt_2_over_pi * (1.0f + 3.0f * cubic_coeff * x2);
    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * du_dx;
}

static void fillBackwardEpilogueInputs(float *a, float *b, float *aux, int m, int k, int n) {
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < k; ++col) {
            a[row * k + col] = static_cast<float>(((row * 7 + col * 3) % 17) - 8) / 7.0f;
        }
    }
    for (int row = 0; row < k; ++row) {
        for (int col = 0; col < n; ++col) {
            b[row * n + col] = static_cast<float>(((row * 5 + col * 11) % 19) - 9) / 8.0f;
        }
    }
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            aux[row * n + col] = static_cast<float>(((row * 13 + col * 2) % 23) - 11) / 5.0f;
        }
    }
}

static void computeDGeluBackwardReference(const float *a, const float *b, const float *aux, float *out, float *bgrad, int m, int k, int n) {
    for (int col = 0; col < n; ++col) {
        bgrad[col] = 0.0f;
    }
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float mm = 0.0f;
            for (int kk = 0; kk < k; ++kk) {
                mm += a[row * k + kk] * b[kk * n + col];
            }
            const float dz = mm * geluApproxDerivativeForCublasLt(aux[row * n + col]);
            out[row * n + col] = dz;
            bgrad[col] += dz;
        }
    }
}

TEST(CublasMatrixMultiply, GemmWithDGeluBackwardEpilogueMatchesCpuFP32) {
    ScopedGpu scopedGpu(0);
    Stream stream(0);

    constexpr int m = 8;
    constexpr int k = 16;
    constexpr int n = 16;  // cuBLASLt DGELU aux leading dimension must be divisible by 8.

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor aDesc(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(k)});
    TensorDescriptor bDesc(DataType::FP32, {static_cast<uint64_t>(k), static_cast<uint64_t>(n)});
    TensorDescriptor dDesc(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(n)});

    Tensor A(cpuPlacement, aDesc);
    Tensor B(cpuPlacement, bDesc);
    Tensor Aux(cpuPlacement, dDesc);
    Tensor D(cpuPlacement, dDesc);
    Tensor Expected(cpuPlacement, dDesc);
    Tensor A_d(gpuPlacement, aDesc);
    Tensor B_d(gpuPlacement, bDesc);
    Tensor Aux_d(gpuPlacement, dDesc);
    Tensor D_d(gpuPlacement, dDesc);

    fillBackwardEpilogueInputs(A.getMemPtr<float>(), B.getMemPtr<float>(), Aux.getMemPtr<float>(), m, k, n);
    std::vector<float> unusedBgrad(n);
    computeDGeluBackwardReference(
        A.getMemPtr<float>(), B.getMemPtr<float>(), Aux.getMemPtr<float>(), Expected.getMemPtr<float>(), unusedBgrad.data(), m, k, n);

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    Aux_d.copyFromAsync(Aux, stream);
    stream.synchronize();

    bool kernelWillRunOnGpu = false;
    const uint64_t workspaceSizeInBytes = CublasMatrixMultiply::instance().getGemmWithBackwardEpilogueWorkspaceSizeInBytes(
        0,
        m,
        k,
        k,
        n,
        k,
        n,
        n,
        n,
        false,
        false,
        CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32),
        CublasMatrixMultiply::BackwardEpilogueFusion::DGelu,
        false,
        false,
        n,
        kernelWillRunOnGpu);
    ASSERT_TRUE(kernelWillRunOnGpu);
    std::optional<Tensor> workspace_d;
    if (workspaceSizeInBytes > 0) {
        workspace_d = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {workspaceSizeInBytes}));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CublasMatrixMultiply::instance().gemmWithDGeluUsingHeuristicKernelChoice(
        A_d,
        B_d,
        std::nullopt,
        Aux_d,
        D_d,
        m,
        k,
        k,
        n,
        false,
        false,
        &alpha,
        &beta,
        CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32),
        stream,
        CublasScalarPointerMode::Host,
        workspace_d);

    D.copyFromAsync(D_d, stream);
    stream.synchronize();

    for (int i = 0; i < m * n; ++i) {
        ASSERT_NEAR(D.getMemPtr<float>()[i], Expected.getMemPtr<float>()[i], 2.0e-3f);
    }
}

TEST(CublasMatrixMultiply, GemmWithDGeluBgradBackwardEpilogueMatchesCpuFP32) {
    ScopedGpu scopedGpu(0);
    Stream stream(0);

    constexpr int m = 8;
    constexpr int k = 16;
    constexpr int n = 16;  // cuBLASLt DGELU aux leading dimension must be divisible by 8.

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor aDesc(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(k)});
    TensorDescriptor bDesc(DataType::FP32, {static_cast<uint64_t>(k), static_cast<uint64_t>(n)});
    TensorDescriptor dDesc(DataType::FP32, {static_cast<uint64_t>(m), static_cast<uint64_t>(n)});
    TensorDescriptor biasDesc(DataType::FP32, {static_cast<uint64_t>(n)});

    Tensor A(cpuPlacement, aDesc);
    Tensor B(cpuPlacement, bDesc);
    Tensor Aux(cpuPlacement, dDesc);
    Tensor D(cpuPlacement, dDesc);
    Tensor BiasGrad(cpuPlacement, biasDesc);
    Tensor Expected(cpuPlacement, dDesc);
    Tensor ExpectedBiasGrad(cpuPlacement, biasDesc);
    Tensor A_d(gpuPlacement, aDesc);
    Tensor B_d(gpuPlacement, bDesc);
    Tensor Aux_d(gpuPlacement, dDesc);
    Tensor D_d(gpuPlacement, dDesc);
    Tensor BiasGrad_d(gpuPlacement, biasDesc);

    fillBackwardEpilogueInputs(A.getMemPtr<float>(), B.getMemPtr<float>(), Aux.getMemPtr<float>(), m, k, n);
    for (int i = 0; i < n; ++i) {
        BiasGrad.getMemPtr<float>()[i] = 99.0f;
    }
    computeDGeluBackwardReference(A.getMemPtr<float>(),
                                  B.getMemPtr<float>(),
                                  Aux.getMemPtr<float>(),
                                  Expected.getMemPtr<float>(),
                                  ExpectedBiasGrad.getMemPtr<float>(),
                                  m,
                                  k,
                                  n);

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    Aux_d.copyFromAsync(Aux, stream);
    BiasGrad_d.copyFromAsync(BiasGrad, stream);
    stream.synchronize();

    bool kernelWillRunOnGpu = false;
    const uint64_t workspaceSizeInBytes = CublasMatrixMultiply::instance().getGemmWithBackwardEpilogueWorkspaceSizeInBytes(
        0,
        m,
        k,
        k,
        n,
        k,
        n,
        n,
        n,
        false,
        false,
        CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32),
        CublasMatrixMultiply::BackwardEpilogueFusion::DGelu,
        false,
        true,
        n,
        kernelWillRunOnGpu);
    ASSERT_TRUE(kernelWillRunOnGpu);
    std::optional<Tensor> workspace_d;
    if (workspaceSizeInBytes > 0) {
        workspace_d = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {workspaceSizeInBytes}));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CublasMatrixMultiply::instance().gemmWithDGeluBgradUsingHeuristicKernelChoice(
        A_d,
        B_d,
        std::nullopt,
        Aux_d,
        D_d,
        BiasGrad_d,
        m,
        k,
        k,
        n,
        false,
        false,
        &alpha,
        &beta,
        CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32),
        stream,
        CublasScalarPointerMode::Host,
        workspace_d);

    D.copyFromAsync(D_d, stream);
    BiasGrad.copyFromAsync(BiasGrad_d, stream);
    stream.synchronize();

    for (int i = 0; i < m * n; ++i) {
        ASSERT_NEAR(D.getMemPtr<float>()[i], Expected.getMemPtr<float>()[i], 2.0e-3f);
    }
    for (int i = 0; i < n; ++i) {
        ASSERT_NEAR(BiasGrad.getMemPtr<float>()[i], ExpectedBiasGrad.getMemPtr<float>()[i], 2.0e-3f * static_cast<float>(m));
    }
}


TEST(CublasMatrixMultiply, StridedBatchConfigParticipatesInKernelRequirementIdentity) {
    const CublasStridedBatchConfig batchA = CublasStridedBatchConfig::strided(4, 64, 0, 0, 96);
    const CublasStridedBatchConfig batchB = CublasStridedBatchConfig::strided(4, 80, 0, 0, 96);

    KernelRequirement requirementA("test-gpu", 8, 8, 8, 12, false, false, false, 8, 12, 12, 12, true, batchA);
    KernelRequirement requirementB("test-gpu", 8, 8, 8, 12, false, false, false, 8, 12, 12, 12, true, batchB);

    ASSERT_FALSE(requirementA == requirementB);

    ASSERT_THROW(CublasStridedBatchConfig::strided(0, 64, 64, 96, 96), std::logic_error);
    ASSERT_THROW(CublasStridedBatchConfig::strided(4, -1, 64, 96, 96), std::logic_error);
    ASSERT_THROW(CublasStridedBatchConfig::strided(4, 64, 64, 96, 0), std::logic_error);
}

TEST(CublasMatrixMultiply, StridedBatchedGemmSupportsTransposeAndZeroStrideBroadcastFP32) {
    ScopedGpu scopedGpu(0);
    Stream stream(0);

    constexpr int32_t batchCount = 3;
    constexpr int32_t m = 48;
    constexpr int32_t k = 32;
    constexpr int32_t n = 40;

    // A is stored KxM and transposed by GEMM. B and C are broadcast to every batch with stride 0.
    constexpr int32_t rowsA = k;
    constexpr int32_t colsA = m;
    constexpr int32_t rowsB = k;
    constexpr int32_t colsB = n;
    constexpr int32_t ldA = colsA + 3;
    constexpr int32_t ldB = colsB + 5;
    constexpr int32_t ldC = n + 2;
    constexpr int32_t ldD = n + 7;

    constexpr int64_t strideA = static_cast<int64_t>(rowsA) * ldA;
    constexpr int64_t strideB = 0;
    constexpr int64_t strideC = 0;
    constexpr int64_t strideD = static_cast<int64_t>(m) * ldD;

    const CublasStridedBatchConfig batchConfig =
        CublasStridedBatchConfig::strided(batchCount, strideA, strideB, strideC, strideD);

    const uint64_t aElements = static_cast<uint64_t>(strideA) * batchCount;
    const uint64_t bElements = static_cast<uint64_t>(rowsB) * ldB;
    const uint64_t cElements = static_cast<uint64_t>(m) * ldC;
    const uint64_t dElements = static_cast<uint64_t>(strideD) * batchCount;

    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU, 0);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    Tensor A(cpuPlacement, TensorDescriptor(DataType::FP32, {aElements}));
    Tensor B(cpuPlacement, TensorDescriptor(DataType::FP32, {bElements}));
    Tensor C(cpuPlacement, TensorDescriptor(DataType::FP32, {cElements}));
    Tensor Expected(cpuPlacement, TensorDescriptor(DataType::FP32, {dElements}));
    Tensor Actual(cpuPlacement, TensorDescriptor(DataType::FP32, {dElements}));
    Tensor A_d(gpuPlacement, TensorDescriptor(DataType::FP32, {aElements}));
    Tensor B_d(gpuPlacement, TensorDescriptor(DataType::FP32, {bElements}));
    Tensor C_d(gpuPlacement, TensorDescriptor(DataType::FP32, {cElements}));
    Tensor D_d(gpuPlacement, TensorDescriptor(DataType::FP32, {dElements}));

    float *a = A.getMemPtr<float>();
    float *b = B.getMemPtr<float>();
    float *c = C.getMemPtr<float>();
    float *expected = Expected.getMemPtr<float>();
    std::fill(a, a + aElements, 0.0f);
    std::fill(b, b + bElements, 0.0f);
    std::fill(c, c + cElements, 0.0f);
    std::fill(expected, expected + dElements, 0.0f);

    for (int32_t batch = 0; batch < batchCount; ++batch) {
        for (int32_t row = 0; row < rowsA; ++row) {
            for (int32_t col = 0; col < colsA; ++col) {
                a[batch * strideA + static_cast<int64_t>(row) * ldA + col] =
                    0.02f * static_cast<float>(1 + batch * 7 + row * 3 - col * 2);
            }
        }
    }
    for (int32_t row = 0; row < rowsB; ++row) {
        for (int32_t col = 0; col < colsB; ++col) {
            b[static_cast<int64_t>(row) * ldB + col] = 0.015f * static_cast<float>(1 + row * 2 + col);
        }
    }
    for (int32_t row = 0; row < m; ++row) {
        for (int32_t col = 0; col < n; ++col) {
            c[static_cast<int64_t>(row) * ldC + col] = 0.01f * static_cast<float>(row - col);
        }
    }

    constexpr float alpha = 1.25f;
    constexpr float beta = 0.5f;
    for (int32_t batch = 0; batch < batchCount; ++batch) {
        for (int32_t row = 0; row < m; ++row) {
            for (int32_t col = 0; col < n; ++col) {
                float sum = 0.0f;
                for (int32_t inner = 0; inner < k; ++inner) {
                    const float av = a[batch * strideA + static_cast<int64_t>(inner) * ldA + row];
                    const float bv = b[static_cast<int64_t>(inner) * ldB + col];
                    sum += av * bv;
                }
                expected[batch * strideD + static_cast<int64_t>(row) * ldD + col] =
                    alpha * sum + beta * c[static_cast<int64_t>(row) * ldC + col];
            }
        }
    }

    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    C_d.copyFromAsync(C, stream);
    stream.synchronize();

    const CublasMatrixMultiply::MatmulDataTypes dataTypes = CublasMatrixMultiply::MatmulDataTypes::same(DataType::FP32);
    CublasMatrixMultiply::instance().chooseOptimalStridedBatchedGemmKernel(0,
                                                                           rowsA,
                                                                           colsA,
                                                                           rowsB,
                                                                           colsB,
                                                                           ldA,
                                                                           ldB,
                                                                           ldC,
                                                                           ldD,
                                                                           true,
                                                                           false,
                                                                           false,
                                                                           dataTypes,
                                                                           batchConfig,
                                                                           false);

    bool kernelWillRunOnGpu = false;
    const uint64_t workspaceSize = CublasMatrixMultiply::instance().getStridedBatchedGemmWorkspaceSizeInBytes(0,
                                                                                                               rowsA,
                                                                                                               colsA,
                                                                                                               rowsB,
                                                                                                               colsB,
                                                                                                               ldA,
                                                                                                               ldB,
                                                                                                               ldC,
                                                                                                               ldD,
                                                                                                               true,
                                                                                                               false,
                                                                                                               false,
                                                                                                               dataTypes,
                                                                                                               batchConfig,
                                                                                                               kernelWillRunOnGpu);
    ASSERT_TRUE(kernelWillRunOnGpu);

    std::optional<Tensor> workspace;
    if (workspaceSize > 0) {
        workspace = Tensor(gpuPlacement, TensorDescriptor(DataType::UINT8, {workspaceSize}));
    }

    CublasKernel materializedKernel = CublasMatrixMultiply::instance().materializeSelectedGemmKernel(0,
                                                                                                      rowsA,
                                                                                                      colsA,
                                                                                                      rowsB,
                                                                                                      colsB,
                                                                                                      ldA,
                                                                                                      ldB,
                                                                                                      ldC,
                                                                                                      ldD,
                                                                                                      true,
                                                                                                      false,
                                                                                                      false,
                                                                                                      dataTypes,
                                                                                                      true,
                                                                                                      batchConfig);
    int32_t descriptorBatchCount = 0;
    int64_t descriptorStrideA = -1;
    int64_t descriptorStrideB = -1;
    size_t sizeWritten = 0;
    ASSERT_EQ(cublasLtMatrixLayoutGetAttribute(materializedKernel.getADesc(),
                                               CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                               &descriptorBatchCount,
                                               sizeof(descriptorBatchCount),
                                               &sizeWritten),
              CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(sizeWritten, sizeof(descriptorBatchCount));
    ASSERT_EQ(descriptorBatchCount, batchCount);
    ASSERT_EQ(cublasLtMatrixLayoutGetAttribute(materializedKernel.getADesc(),
                                               CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                               &descriptorStrideA,
                                               sizeof(descriptorStrideA),
                                               &sizeWritten),
              CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(descriptorStrideA, strideA);
    ASSERT_EQ(cublasLtMatrixLayoutGetAttribute(materializedKernel.getBDesc(),
                                               CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                               &descriptorStrideB,
                                               sizeof(descriptorStrideB),
                                               &sizeWritten),
              CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(descriptorStrideB, 0);

    CublasMatrixMultiply::instance().stridedBatchedGemm(A_d,
                                                         B_d,
                                                         C_d,
                                                         D_d,
                                                         workspace,
                                                         rowsA,
                                                         colsA,
                                                         rowsB,
                                                         colsB,
                                                         ldA,
                                                         ldB,
                                                         ldC,
                                                         ldD,
                                                         true,
                                                         false,
                                                         false,
                                                         &alpha,
                                                         &beta,
                                                         dataTypes,
                                                         batchConfig,
                                                         stream);

    Actual.copyFromAsync(D_d, stream);
    stream.synchronize();

    const float *actual = Actual.getMemPtr<float>();
    for (int32_t batch = 0; batch < batchCount; ++batch) {
        for (int32_t row = 0; row < m; ++row) {
            for (int32_t col = 0; col < n; ++col) {
                const int64_t index = batch * strideD + static_cast<int64_t>(row) * ldD + col;
                ASSERT_NEAR(actual[index], expected[index], 3.0e-3f);
            }
        }
    }
}

// FP8 GEMM epilogues (cuBLASLt 13.10, thor_library_support_probe): FP8 inputs into a BF16 D, through the same plans the
// expression compiler stamps for bias / ReLU / GELU / GELU aux forward and dGELU + bias gradient backward.
namespace {

const CublasMatrixMultiply::MatmulDataTypes fp8IntoBf16{DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::BF16, DataType::BF16};

float geluTanhForCublasLt(float x) {
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
}

void fillFp8E4m3(Tensor &tensor, int rows, int cols, int salt) {
    __nv_fp8_e4m3 *values = reinterpret_cast<__nv_fp8_e4m3 *>(tensor.getMemPtr());
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            values[row * cols + col] = __nv_fp8_e4m3(static_cast<float>(((row * 7 + col * 3 + salt) % 17) - 8) / 32.0f);
        }
    }
}

// A [m, k] * B [k, n], from the FP8 values as stored, in FP32.
std::vector<float> fp8E4m3Product(const Tensor &A, const Tensor &B, int m, int k, int n) {
    const __nv_fp8_e4m3 *a = reinterpret_cast<const __nv_fp8_e4m3 *>(A.getMemPtr());
    const __nv_fp8_e4m3 *b = reinterpret_cast<const __nv_fp8_e4m3 *>(B.getMemPtr());
    std::vector<float> product(static_cast<size_t>(m) * n, 0.0f);
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int kk = 0; kk < k; ++kk) {
                sum += static_cast<float>(a[row * k + kk]) * static_cast<float>(b[kk * n + col]);
            }
            product[static_cast<size_t>(row) * n + col] = sum;
        }
    }
    return product;
}

// Within 1% of the largest expected magnitude (at least 1): BF16 rounding plus the library's accumulation order.
void expectBf16Near(const Tensor &actual, const std::vector<float> &expected, const std::string &what) {
    float largest = 1.0f;
    for (const float value : expected) {
        largest = std::max(largest, std::fabs(value));
    }
    const __nv_bfloat16 *values = reinterpret_cast<const __nv_bfloat16 *>(actual.getMemPtr());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_NEAR(__bfloat162float(values[i]), expected[i], 1.0e-2f * largest) << what << " at " << i;
    }
}

struct Fp8ForwardEpilogueCase {
    CublasMatrixMultiply::EpilogueFusion epilogue;
    bool bias;
    bool aux;
    const char *name;
};

void runFp8ForwardEpilogueCase(const Fp8ForwardEpilogueCase &c) {
    constexpr int gpuNum = 0;
    if (!gpuSupportsFp8TensorCores(gpuNum)) {
        GTEST_SKIP() << "FP8 GEMM kernels require an FP8-capable GPU.";
    }
    SCOPED_TRACE(c.name);
    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    constexpr int m = 64;
    constexpr int k = 96;
    constexpr int n = 48;
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU, 0);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, gpuNum);
    const TensorDescriptor aDescriptor(DataType::FP8_E4M3, {m, k});
    const TensorDescriptor bDescriptor(DataType::FP8_E4M3, {k, n});
    const TensorDescriptor dDescriptor(DataType::BF16, {m, n});
    const TensorDescriptor biasDescriptor(DataType::BF16, {n});

    Tensor A(cpu, aDescriptor), B(cpu, bDescriptor), bias(cpu, biasDescriptor), D(cpu, dDescriptor), aux(cpu, dDescriptor);
    fillFp8E4m3(A, m, k, 0);
    fillFp8E4m3(B, k, n, 5);
    __nv_bfloat16 *biasValues = reinterpret_cast<__nv_bfloat16 *>(bias.getMemPtr());
    for (int col = 0; col < n; ++col) {
        biasValues[col] = __float2bfloat16(static_cast<float>((col % 9) - 4) * 0.125f);
    }

    const std::vector<float> product = fp8E4m3Product(A, B, m, k, n);
    std::vector<float> expectedPre(product.size());
    std::vector<float> expected(product.size());
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            const size_t i = static_cast<size_t>(row) * n + col;
            expectedPre[i] = product[i] + (c.bias ? __bfloat162float(biasValues[col]) : 0.0f);
            switch (c.epilogue) {
                case CublasMatrixMultiply::EpilogueFusion::Default:
                    expected[i] = expectedPre[i];
                    break;
                case CublasMatrixMultiply::EpilogueFusion::Relu:
                    expected[i] = std::max(expectedPre[i], 0.0f);
                    break;
                case CublasMatrixMultiply::EpilogueFusion::Gelu:
                    expected[i] = geluTanhForCublasLt(expectedPre[i]);
                    break;
            }
        }
    }

    Tensor A_d(gpu, aDescriptor), B_d(gpu, bDescriptor), bias_d(gpu, biasDescriptor), D_d(gpu, dDescriptor), aux_d(gpu, dDescriptor);
    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    bias_d.copyFromAsync(bias, stream);
    stream.synchronize();

    const std::optional<Tensor> addend = c.bias ? std::optional<Tensor>(bias_d) : std::nullopt;
    const std::optional<Tensor> auxOutput = c.aux ? std::optional<Tensor>(aux_d) : std::nullopt;
    std::unique_ptr<CublasMatrixMultiply::LtMatmulPlan> plan = CublasMatrixMultiply::instance().buildGemmWithEpiloguePlan(
        gpuNum, m, k, k, n, k, n, n, n, false, false, fp8IntoBf16, c.epilogue, addend, c.bias, std::nullopt, std::nullopt, auxOutput);
    ASSERT_TRUE(plan) << "no cuBLASLt algorithm for the FP8 epilogue";
    std::optional<Tensor> workspace;
    if (plan->algorithm.workspace_size_in_bytes > 0) {
        workspace = Tensor(gpu, TensorDescriptor(DataType::UINT8, {plan->algorithm.workspace_size_in_bytes}));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    plan->runGemmWithEpilogue(A_d, B_d, addend, D_d, &alpha, &beta, stream, CublasScalarPointerMode::Host, workspace, c.bias, auxOutput);
    D.copyFromAsync(D_d, stream);
    if (c.aux) {
        aux.copyFromAsync(aux_d, stream);
    }
    stream.synchronize();

    expectBf16Near(D, expected, "D");
    if (c.aux) {
        expectBf16Near(aux, expectedPre, "GELU aux");
    }
}

}  // namespace

TEST(CublasMatrixMultiply, Fp8GemmForwardEpiloguesIntoBf16MatchCpu) {
    using E = CublasMatrixMultiply::EpilogueFusion;
    for (const Fp8ForwardEpilogueCase &c : {Fp8ForwardEpilogueCase{E::Default, true, false, "bias"},
                                            Fp8ForwardEpilogueCase{E::Relu, false, false, "relu"},
                                            Fp8ForwardEpilogueCase{E::Relu, true, false, "relu+bias"},
                                            Fp8ForwardEpilogueCase{E::Gelu, true, false, "gelu+bias"},
                                            Fp8ForwardEpilogueCase{E::Gelu, true, true, "gelu aux+bias"}}) {
        runFp8ForwardEpilogueCase(c);
        if (HasFatalFailure() || IsSkipped()) {
            return;
        }
    }
}

TEST(CublasMatrixMultiply, Fp8GemmDGeluBgradBackwardEpilogueIntoBf16MatchesCpu) {
    constexpr int gpuNum = 0;
    if (!gpuSupportsFp8TensorCores(gpuNum)) {
        GTEST_SKIP() << "FP8 GEMM kernels require an FP8-capable GPU.";
    }
    ScopedGpu scopedGpu(gpuNum);
    Stream stream(gpuNum);

    constexpr int m = 64;
    constexpr int k = 96;
    constexpr int n = 48;
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU, 0);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, gpuNum);
    const TensorDescriptor aDescriptor(DataType::FP8_E4M3, {m, k});
    const TensorDescriptor bDescriptor(DataType::FP8_E4M3, {k, n});
    const TensorDescriptor dDescriptor(DataType::BF16, {m, n});
    const TensorDescriptor biasDescriptor(DataType::BF16, {n});

    Tensor A(cpu, aDescriptor), B(cpu, bDescriptor), geluInput(cpu, dDescriptor), D(cpu, dDescriptor), biasGradient(cpu, biasDescriptor);
    fillFp8E4m3(A, m, k, 2);
    fillFp8E4m3(B, k, n, 11);
    __nv_bfloat16 *geluInputValues = reinterpret_cast<__nv_bfloat16 *>(geluInput.getMemPtr());
    for (int i = 0; i < m * n; ++i) {
        geluInputValues[i] = __float2bfloat16(static_cast<float>((i * 13 % 23) - 11) / 5.0f);
    }

    const std::vector<float> product = fp8E4m3Product(A, B, m, k, n);
    std::vector<float> expected(product.size());
    std::vector<float> expectedBiasGradient(n, 0.0f);
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            const size_t i = static_cast<size_t>(row) * n + col;
            expected[i] = product[i] * geluApproxDerivativeForCublasLt(__bfloat162float(geluInputValues[i]));
            expectedBiasGradient[col] += expected[i];
        }
    }

    Tensor A_d(gpu, aDescriptor), B_d(gpu, bDescriptor), geluInput_d(gpu, dDescriptor), D_d(gpu, dDescriptor),
        biasGradient_d(gpu, biasDescriptor);
    A_d.copyFromAsync(A, stream);
    B_d.copyFromAsync(B, stream);
    geluInput_d.copyFromAsync(geluInput, stream);
    stream.synchronize();

    bool kernelWillRunOnGpu = false;
    const uint64_t workspaceBytes = CublasMatrixMultiply::instance().getGemmWithBackwardEpilogueWorkspaceSizeInBytes(
        gpuNum, m, k, k, n, k, n, n, n, false, false, fp8IntoBf16, CublasMatrixMultiply::BackwardEpilogueFusion::DGelu, false, true, n,
        kernelWillRunOnGpu);
    ASSERT_TRUE(kernelWillRunOnGpu) << "no cuBLASLt algorithm for the FP8 dGELU + bias gradient epilogue";
    std::optional<Tensor> workspace;
    if (workspaceBytes > 0) {
        workspace = Tensor(gpu, TensorDescriptor(DataType::UINT8, {workspaceBytes}));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CublasMatrixMultiply::instance().gemmWithDGeluBgradUsingHeuristicKernelChoice(A_d,
                                                                                   B_d,
                                                                                   std::nullopt,
                                                                                   geluInput_d,
                                                                                   D_d,
                                                                                   biasGradient_d,
                                                                                   m,
                                                                                   k,
                                                                                   k,
                                                                                   n,
                                                                                   false,
                                                                                   false,
                                                                                   &alpha,
                                                                                   &beta,
                                                                                   fp8IntoBf16,
                                                                                   stream,
                                                                                   CublasScalarPointerMode::Host,
                                                                                   workspace);
    D.copyFromAsync(D_d, stream);
    biasGradient.copyFromAsync(biasGradient_d, stream);
    stream.synchronize();

    expectBf16Near(D, expected, "dGELU");
    expectBf16Near(biasGradient, expectedBiasGradient, "bias gradient");
}

TEST(CublasMatrixMultiply, Fp8GemmEpilogueIntoFp8OutputIsRefused) {
    constexpr int gpuNum = 0;
    if (!gpuSupportsFp8TensorCores(gpuNum)) {
        GTEST_SKIP() << "FP8 GEMM kernels require an FP8-capable GPU.";
    }
    const CublasMatrixMultiply::MatmulDataTypes fp8IntoE4m3{DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::BF16, DataType::FP8_E4M3};

    EXPECT_FALSE(CublasMatrixMultiply::instance()
                     .selectGemmWithEpilogueAlgorithm(
                         gpuNum, 64, 96, 96, 48, 96, 48, 48, 48, false, false, fp8IntoE4m3, CublasMatrixMultiply::EpilogueFusion::Relu, false, false)
                     .has_value());
    try {
        (void)CublasMatrixMultiply::instance().buildGemmWithEpiloguePlan(
            gpuNum, 64, 96, 96, 48, 96, 48, 48, 48, false, false, fp8IntoE4m3, CublasMatrixMultiply::EpilogueFusion::Relu, std::nullopt, false);
        FAIL() << "An FP8 epilogue into an FP8 D should be refused.";
    } catch (const std::runtime_error &e) {
        EXPECT_NE(std::string(e.what()).find("runs only into a BF16 or FP16 D"), std::string::npos) << e.what();
    }
}
