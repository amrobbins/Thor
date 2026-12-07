"""Source-level CUDA stack selection for Thor wheel builds.

Only the range of CUDA toolkits Thor accepts is selected here: a CUDA major
version and the oldest minor release Thor supports within it.  A wheel build
resolves the latest NVIDIA Python wheels in that range, records the CUDA family
it got (for example ``13.5``) and the exact component versions in
``thor._cuda_stack_resolved``, and emits those exact pins in the wheel
metadata.  Import-time bootstrap must use the resolved manifest only; it must
never re-resolve newer NVIDIA packages for an already-built wheel.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# Thor builds against the newest CUDA toolkit of this major version.  Moving to
# a new major (14) also means new library sonames and cuDNN distributions below.
CUDA_MAJOR = "13"

# The oldest CUDA toolkit Thor supports within CUDA_MAJOR (C++23 CUDA, NVRTC's
# bundled CUDA/CCCL headers, CompileIQ ACF support).
MIN_CUDA_VERSION = "13.3"

# The cuda-toolkit metapackage resolves the component wheels at build time; its
# installed version names the CUDA family recorded in the resolved manifest.
CUDA_TOOLKIT_DISTRIBUTION = "cuda-toolkit"

# Non-CUDA runtime dependencies that should remain in the final wheel metadata.
BASE_DEPENDENCIES = (
    "numpy>=2.3.4",
    "ml_dtypes>=0.5.4",
)

# CUDA Toolkit extras that pull in the component wheels Thor directly uses.
CUDA_TOOLKIT_EXTRAS = (
    "cccl",
    "cublas",
    "cudart",
    "nvjitlink",
    "nvrtc",
)

# Component distribution names frozen into the built wheel.  The cuda-toolkit
# metapackage is a build-time resolver only and is intentionally not required at
# import time.
CUDA_TOOLKIT_COMPONENT_DISTRIBUTIONS = (
    "nvidia-cuda-runtime",
    "nvidia-cuda-nvrtc",
    "nvidia-nvjitlink",
    "nvidia-cublas",
    "nvidia-cuda-cccl",
)

# cuDNN is versioned independently of cuda-toolkit.  Keep these broad enough to
# take current cuDNN/cuDNN Frontend bugfixes at wheel-build time, but the built
# wheel will still freeze exact versions.
CUDNN_BUILD_REQUIREMENTS_BY_CUDA_MAJOR = {
    "13": (
        "nvidia-cudnn-cu13>=9.23,<10",
        "nvidia-cudnn-frontend>=1.25,<2",
    ),
}
CUDNN_DISTRIBUTIONS_BY_CUDA_MAJOR = {
    "13": (
        "nvidia-cudnn-cu13",
        "nvidia-cudnn-frontend",
    ),
}


@dataclass(frozen=True)
class IncludeSpec:
    env_name: str
    distribution: str
    sentinel: Path


@dataclass(frozen=True)
class LibrarySpec:
    distribution: str
    patterns: tuple[str, ...]


# Runtime bootstrap skips the CUDA Toolkit/CCCL include specs below because
# Thor vendors a complete CUDA Toolkit header tree into the package for NVRTC.
# They remain in the manifest so local CMake can validate that the selected
# Python environment has the expected NVIDIA component wheels installed.
INCLUDE_SPECS = (
    IncludeSpec("THOR_CUDA_INCLUDE_DIR", "nvidia-cuda-runtime", Path("vector_types.h")),
    IncludeSpec("THOR_CUDA_CCCL_INCLUDE_DIR", "nvidia-cuda-cccl", Path("cub") / "cub.cuh"),
    IncludeSpec("THOR_CUDNN_FRONTEND_INCLUDE_DIR", "nvidia-cudnn-frontend", Path("cudnn_frontend.h")),
)

# Libraries are preloaded by absolute path, in dependency order, from the
# resolved distributions.  Patterns are matched only inside the owning wheel's
# installed-file metadata.  Each spec must resolve to exactly one existing file.
LIBRARY_SPECS = (
    LibrarySpec("nvidia-cuda-runtime", ("**/libcudart.so.13",)),
    LibrarySpec("nvidia-nvjitlink", ("**/libnvJitLink.so.13",)),
    LibrarySpec("nvidia-cuda-nvrtc", ("**/libnvrtc-builtins.so.13.*",)),
    LibrarySpec("nvidia-cuda-nvrtc", ("**/libnvrtc.so.13",)),
    LibrarySpec("nvidia-cublas", ("**/libcublas.so.13",)),
    LibrarySpec("nvidia-cublas", ("**/libcublasLt.so.13",)),
    LibrarySpec("nvidia-cudnn-cu13", ("**/libcudnn.so.9",)),
)


def cuda_major() -> str:
    return CUDA_MAJOR


def cuda_toolkit_requirement() -> str:
    extras = ",".join(CUDA_TOOLKIT_EXTRAS)
    next_major = int(CUDA_MAJOR) + 1
    return f"{CUDA_TOOLKIT_DISTRIBUTION}[{extras}]>={MIN_CUDA_VERSION},<{next_major}"


def _major_minor(version: str) -> tuple[int, int]:
    parts = version.split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"CUDA version {version!r} is not of the form MAJOR.MINOR[...]")
    return int(parts[0]), int(parts[1])


def cuda_family_from_toolkit_version(toolkit_version: str) -> str:
    """Return the CUDA family (``MAJOR.MINOR``) of a cuda-toolkit version such as ``13.5.0``."""

    major, minor = _major_minor(toolkit_version)
    return f"{major}.{minor}"


def supports_cuda_family(cuda_version: str) -> bool:
    """True when a resolved CUDA family lies in the range this source tree accepts."""

    try:
        major, minor = _major_minor(cuda_version)
    except ValueError:
        return False
    return major == int(CUDA_MAJOR) and (major, minor) >= _major_minor(MIN_CUDA_VERSION)


def cudnn_build_requirements() -> tuple[str, ...]:
    major = cuda_major()
    try:
        return CUDNN_BUILD_REQUIREMENTS_BY_CUDA_MAJOR[major]
    except KeyError as error:  # pragma: no cover - defensive build guard
        known = ", ".join(sorted(CUDNN_BUILD_REQUIREMENTS_BY_CUDA_MAJOR))
        raise RuntimeError(f"No Thor cuDNN build requirements for CUDA major {major!r}; known: {known}") from error


def cuda_build_requirements() -> tuple[str, ...]:
    """Broad CUDA requirements installed into the isolated wheel build env."""

    return (cuda_toolkit_requirement(),) + cudnn_build_requirements()


def resolved_distribution_names() -> tuple[str, ...]:
    major = cuda_major()
    try:
        cudnn_distributions = CUDNN_DISTRIBUTIONS_BY_CUDA_MAJOR[major]
    except KeyError as error:  # pragma: no cover - defensive build guard
        known = ", ".join(sorted(CUDNN_DISTRIBUTIONS_BY_CUDA_MAJOR))
        raise RuntimeError(f"No Thor cuDNN distributions for CUDA major {major!r}; known: {known}") from error
    return CUDA_TOOLKIT_COMPONENT_DISTRIBUTIONS + cudnn_distributions
