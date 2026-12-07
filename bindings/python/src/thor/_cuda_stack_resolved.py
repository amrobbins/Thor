"""Resolved CUDA stack frozen into this Thor wheel.

This file is generated during wheel builds from ``thor._cuda_stack`` after the
build environment has installed the latest NVIDIA CUDA dependencies in the
source tree's supported CUDA range; CUDA_VERSION is the family it resolved.  Import-time code must use this exact manifest and
must not resolve newer package versions for an already-built wheel.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


CUDA_VERSION = "13.5"
CUDA_STACK_NAME = "CUDA 13.5"


@dataclass(frozen=True)
class CudaDistribution:
    name: str
    version: str


@dataclass(frozen=True)
class IncludeSpec:
    env_name: str
    distribution: str
    sentinel: Path


@dataclass(frozen=True)
class LibrarySpec:
    distribution: str
    patterns: tuple[str, ...]


@dataclass(frozen=True)
class CudaStack:
    cuda_version: str
    name: str
    distributions: tuple[CudaDistribution, ...]
    includes: tuple[IncludeSpec, ...]
    libraries: tuple[LibrarySpec, ...]


CUDA_STACK = CudaStack(
    cuda_version=CUDA_VERSION,
    name=CUDA_STACK_NAME,
    distributions=(
        CudaDistribution("nvidia-cuda-runtime", "13.5.37"),
        CudaDistribution("nvidia-cuda-nvrtc", "13.5.37"),
        CudaDistribution("nvidia-nvjitlink", "13.5.37"),
        CudaDistribution("nvidia-cublas", "13.10.0.20"),
        CudaDistribution("nvidia-cuda-cccl", "13.3.5.0.6"),
        CudaDistribution("nvidia-cudnn-cu13", "9.29.0.40"),
        CudaDistribution("nvidia-cudnn-frontend", "1.34.0"),
    ),
    includes=(
        IncludeSpec("THOR_CUDA_INCLUDE_DIR", "nvidia-cuda-runtime", Path('vector_types.h')),
        IncludeSpec("THOR_CUDA_CCCL_INCLUDE_DIR", "nvidia-cuda-cccl", Path('cub/cub.cuh')),
        IncludeSpec("THOR_CUDNN_FRONTEND_INCLUDE_DIR", "nvidia-cudnn-frontend", Path('cudnn_frontend.h')),
    ),
    libraries=(
        LibrarySpec("nvidia-cuda-runtime", ("**/libcudart.so.13", )),
        LibrarySpec("nvidia-nvjitlink", ("**/libnvJitLink.so.13", )),
        LibrarySpec("nvidia-cuda-nvrtc", ("**/libnvrtc-builtins.so.13.*", )),
        LibrarySpec("nvidia-cuda-nvrtc", ("**/libnvrtc.so.13", )),
        LibrarySpec("nvidia-cublas", ("**/libcublas.so.13", )),
        LibrarySpec("nvidia-cublas", ("**/libcublasLt.so.13", )),
        LibrarySpec("nvidia-cudnn-cu13", ("**/libcudnn.so.9", )),
    ),
)


def dependency_specifiers() -> tuple[str, ...]:
    """Return exact PEP 508 dependency pins for this built wheel."""

    return tuple(f"{dist.name}=={dist.version}" for dist in CUDA_STACK.distributions)
