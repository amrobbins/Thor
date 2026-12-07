"""Import-time CUDA dependency bootstrap for the Thor Python package."""

from __future__ import annotations

import ctypes as _ctypes
from fnmatch import fnmatch as _fnmatch
from importlib import metadata as _metadata
import os as _os
from pathlib import Path as _Path
import sys as _sys
import re as _re
from typing import Iterable as _Iterable
from typing import Sequence as _Sequence

from ._cuda_stack import cuda_toolkit_requirement as _source_cuda_toolkit_requirement
from ._cuda_stack import supports_cuda_family as _source_supports_cuda_family
from ._nvrtc_headers import nvrtc_bundled_headers_dir as _nvrtc_bundled_headers_dir
from ._cuda_stack_resolved import CUDA_STACK as _CUDA_STACK
from ._cuda_stack_resolved import LibrarySpec as _LibrarySpec


class CudaBootstrapError(ImportError):
    """Raised when Thor's selected CUDA user-space dependency stack is unavailable."""


_CUDA_DISTRIBUTION_SPECIFIERS = {dist.name: f"=={dist.version}" for dist in _CUDA_STACK.distributions}
_CUDA_DISTRIBUTIONS = _CUDA_STACK.distributions
_INCLUDE_SPECS = _CUDA_STACK.includes
_LIBRARY_SPECS: tuple[_LibrarySpec, ...] = _CUDA_STACK.libraries

_THOR_DISTRIBUTION = "thor-cuda"
_CUDA_RUNTIME_DISTRIBUTION = "nvidia-cuda-runtime"
_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR = 75
_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR = 76
_KERNEL_BACKENDS = {
    89: ("thor-cuda-kernels-sm89", "thor_cuda_kernels/sm89/libThor.so"),
    120: ("thor-cuda-kernels-sm120", "thor_cuda_kernels/sm120/libThor.so"),
}

_configured = False
_kernel_backend_handle: object | None = None

_SOURCE_TREE_BOOTSTRAP_ENV = "THOR_CUDA_BOOTSTRAP_SOURCE_TREE"
# Created only by the non-wheel CMake source-tree build/install target.
_SOURCE_TREE_INSTALL_MARKER = ".thor_source_tree_install"


_VERSION_PART_RE = _re.compile(r"^(\d+)")
_SPECIFIER_RE = _re.compile(r"^(==|!=|<=|>=|<|>)\s*(.+)$")


def _expected_stack_summary() -> str:
    return ", ".join(
        f"{dist.name}=={dist.version}" for dist in _CUDA_STACK.distributions
    )


def _raise_bootstrap_error(message: str) -> None:
    raise CudaBootstrapError(
        f"Thor CUDA bootstrap failed for {_CUDA_STACK.name}: {message}\n"
        f"Expected Python CUDA dependency stack: {_expected_stack_summary()}"
    )


def _version_key(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for raw_part in version.split("."):
        match = _VERSION_PART_RE.match(raw_part)
        if match is None:
            break
        parts.append(int(match.group(1)))
    return tuple(parts)


def _compare_versions(left: str, right: str) -> int:
    left_parts = list(_version_key(left))
    right_parts = list(_version_key(right))
    width = max(len(left_parts), len(right_parts))
    left_parts.extend([0] * (width - len(left_parts)))
    right_parts.extend([0] * (width - len(right_parts)))
    if left_parts < right_parts:
        return -1
    if left_parts > right_parts:
        return 1
    return 0


def _version_satisfies(version: str, specifier: str) -> bool:
    for clause in (part.strip() for part in specifier.split(",")):
        if not clause:
            continue
        match = _SPECIFIER_RE.match(clause)
        if match is None:
            _raise_bootstrap_error(f"internal invalid version specifier clause {clause!r}")
        operator, expected = match.groups()
        if operator == "==":
            if version != expected:
                return False
            continue
        if operator == "!=":
            if version == expected:
                return False
            continue
        comparison = _compare_versions(version, expected)
        if operator == ">=" and comparison < 0:
            return False
        if operator == ">" and comparison <= 0:
            return False
        if operator == "<=" and comparison > 0:
            return False
        if operator == "<" and comparison >= 0:
            return False
    return True


def _source_tree_bootstrap_enabled() -> bool:
    """Use CMake's local build/link environment for development installations.

    The non-wheel CMake build places an explicit marker alongside this module
    in both the build-tree package and the locally installed venv package.
    A split-wheel installation has no marker and must select and validate its
    matching architecture-specific kernel wheel. The environment variable
    remains an explicit override for source-tree tools not installed by CMake.
    """

    if _os.environ.get(_SOURCE_TREE_BOOTSTRAP_ENV) == "1":
        return True
    return (_Path(__file__).resolve().parent / _SOURCE_TREE_INSTALL_MARKER).is_file()


def _running_under_nanobind_stubgen() -> bool:
    """Return true for nanobind's build-time stub generator process.

    Stub generation imports the build-tree Python package before the final wheel
    has been installed with its runtime dependency metadata.  In that context
    the native extension is resolved from the build tree and linked build
    environment, while the built wheel still records and enforces the exact
    CUDA Python dependency stack for normal imports.
    """

    if not _sys.argv:
        return False

    argv0 = _Path(_sys.argv[0])
    if argv0.name != "stubgen.py":
        return False

    return any(part.lower() == "nanobind" for part in argv0.parts)


def _validate_resolved_manifest_matches_source_selection() -> None:
    if not _source_supports_cuda_family(_CUDA_STACK.cuda_version):
        _raise_bootstrap_error(
            f"resolved CUDA manifest is stale: source selects {_source_cuda_toolkit_requirement()!r}, "
            f"but the resolved wheel manifest was generated for CUDA {_CUDA_STACK.cuda_version!r}; "
            "rebuild the Thor wheel so _cuda_stack_resolved.py is regenerated"
        )


def _metadata_distribution(name: str) -> _metadata.Distribution:
    try:
        dist = _metadata.distribution(name)
    except _metadata.PackageNotFoundError:
        _raise_bootstrap_error(f"missing required distribution {name!r}")

    expected_specifier = _CUDA_DISTRIBUTION_SPECIFIERS.get(name)
    if expected_specifier is not None and not _version_satisfies(dist.version, expected_specifier):
        _raise_bootstrap_error(
            f"distribution {name!r} has version {dist.version!r}, expected {expected_specifier!r}"
        )

    return dist


def _dedupe_existing(paths: _Iterable[_Path]) -> list[_Path]:
    seen: set[str] = set()
    result: list[_Path] = []
    for path in paths:
        if not path.exists():
            continue
        try:
            canonical_path = path.resolve(strict=True)
        except OSError:
            canonical_path = path.absolute()
        key = str(canonical_path)
        if key in seen:
            continue
        seen.add(key)
        result.append(canonical_path)
    return result


def _distribution_files_matching(distribution_name: str, patterns: _Sequence[str]) -> list[_Path]:
    dist = _metadata_distribution(distribution_name)
    if dist.files is None:
        _raise_bootstrap_error(f"distribution {distribution_name!r} does not expose installed file metadata")

    matches: list[_Path] = []
    for file in dist.files:
        relative_path = str(file).replace("\\", "/")
        if not any(_fnmatch(relative_path, pattern) for pattern in patterns):
            continue
        matches.append(_Path(dist.locate_file(file)).absolute())

    return _dedupe_existing(matches)


def _resolve_one_distribution_file(distribution_name: str, patterns: _Sequence[str], description: str) -> _Path:
    matches = _distribution_files_matching(distribution_name, patterns)
    if len(matches) != 1:
        rendered_patterns = ", ".join(patterns)
        if not matches:
            _raise_bootstrap_error(
                f"{distribution_name!r} is missing required {description} matching {rendered_patterns!r}"
            )
        rendered_matches = ", ".join(str(path) for path in matches)
        _raise_bootstrap_error(
            f"{distribution_name!r} has ambiguous {description} for patterns {rendered_patterns!r}: {rendered_matches}"
        )
    return matches[0]


def _distribution_root_containing(distribution_name: str, sentinel: _Path) -> _Path:
    sentinel_posix = sentinel.as_posix()
    sentinel_depth = len(sentinel.parts)
    sentinel_path = _resolve_one_distribution_file(
        distribution_name,
        (f"**/{sentinel_posix}", sentinel_posix),
        f"include sentinel {sentinel_posix}",
    )

    root = sentinel_path
    for _ in range(sentinel_depth):
        root = root.parent
    return root


def _set_strict_env(env_name: str, value: _Path) -> None:
    value_str = str(value)
    existing = _os.environ.get(env_name)
    if existing is not None and existing != value_str:
        _raise_bootstrap_error(
            f"{env_name} is set to {existing!r}, but Thor requires {value_str!r}; "
            f"unset {env_name} or use the Thor {_CUDA_STACK.name} wheel dependencies"
        )
    _os.environ[env_name] = value_str


def _configure_include_dirs() -> None:
    # CUDA 13.3+ provides CUDA Runtime and CCCL headers through libnvrtc-builtins.
    # Thor points NVRTC at a writable cache and uses --use-bundled-headers so
    # installed wheels do not require host CUDA headers or the incomplete pip
    # runtime-header layout.
    _set_strict_env("THOR_NVRTC_BUNDLED_HEADERS_DIR", _nvrtc_bundled_headers_dir(_CUDA_STACK.cuda_version))

    for spec in _INCLUDE_SPECS:
        if spec.env_name in {"THOR_CUDA_INCLUDE_DIR", "THOR_CUDA_CCCL_INCLUDE_DIR"}:
            continue
        include_root = _distribution_root_containing(spec.distribution, spec.sentinel)
        _set_strict_env(spec.env_name, include_root)


def _preload_cuda_user_space_libs() -> None:
    rtld_flags = getattr(_os, "RTLD_GLOBAL", 0) | getattr(_os, "RTLD_NOW", 0)
    preloaded: set[str] = set()

    def preload(path: _Path) -> None:
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key in preloaded:
            return
        preloaded.add(key)
        try:
            _ctypes.CDLL(str(path), mode=rtld_flags)
        except OSError as error:
            _raise_bootstrap_error(f"failed to load required CUDA library {str(path)!r}: {error}")

    for spec in _LIBRARY_SPECS:
        path = _resolve_one_distribution_file(spec.distribution, spec.patterns, "shared library")
        preload(path)


def _installed_thor_version() -> str:
    return _metadata_distribution(_THOR_DISTRIBUTION).version


def _validate_kernel_distributions(thor_version: str) -> None:
    for distribution_name, _library_path in _KERNEL_BACKENDS.values():
        dist = _metadata_distribution(distribution_name)
        if dist.version != thor_version:
            _raise_bootstrap_error(
                f"distribution {distribution_name!r} has version {dist.version!r}, "
                f"but {_THOR_DISTRIBUTION!r} has version {thor_version!r}; "
                "reinstall thor-cuda so all Thor wheel versions match"
            )


def _cuda_runtime_library_path() -> _Path:
    runtime_specs = [spec for spec in _LIBRARY_SPECS if spec.distribution == _CUDA_RUNTIME_DISTRIBUTION]
    if len(runtime_specs) != 1:
        _raise_bootstrap_error(
            f"internal CUDA manifest error: expected exactly one {_CUDA_RUNTIME_DISTRIBUTION!r} library spec, "
            f"found {len(runtime_specs)}"
        )
    return _resolve_one_distribution_file(
        runtime_specs[0].distribution,
        runtime_specs[0].patterns,
        "CUDA runtime shared library",
    )


def _load_cuda_runtime() -> object:
    path = _cuda_runtime_library_path()
    rtld_flags = getattr(_os, "RTLD_GLOBAL", 0) | getattr(_os, "RTLD_NOW", 0)
    try:
        runtime = _ctypes.CDLL(str(path), mode=rtld_flags)
    except OSError as error:
        _raise_bootstrap_error(f"failed to load CUDA runtime {str(path)!r}: {error}")

    runtime.cudaGetDeviceCount.argtypes = [_ctypes.POINTER(_ctypes.c_int)]
    runtime.cudaGetDeviceCount.restype = _ctypes.c_int
    runtime.cudaDeviceGetAttribute.argtypes = [
        _ctypes.POINTER(_ctypes.c_int),
        _ctypes.c_int,
        _ctypes.c_int,
    ]
    runtime.cudaDeviceGetAttribute.restype = _ctypes.c_int
    runtime.cudaGetErrorString.argtypes = [_ctypes.c_int]
    runtime.cudaGetErrorString.restype = _ctypes.c_char_p
    return runtime


def _cuda_error_string(runtime: object, error_code: int) -> str:
    try:
        raw_message = runtime.cudaGetErrorString(error_code)
    except Exception:
        raw_message = None
    if raw_message:
        try:
            return raw_message.decode("utf-8", errors="replace")
        except AttributeError:
            return str(raw_message)
    return f"CUDA runtime error {error_code}"


def _visible_cuda_compute_capabilities() -> tuple[int, ...]:
    runtime = _load_cuda_runtime()
    device_count = _ctypes.c_int()
    status = int(runtime.cudaGetDeviceCount(_ctypes.byref(device_count)))
    if status != 0:
        _raise_bootstrap_error(
            f"failed to enumerate visible CUDA devices: {_cuda_error_string(runtime, status)} (error {status})"
        )
    if device_count.value <= 0:
        _raise_bootstrap_error("no visible CUDA devices were found")

    compute_capabilities: list[int] = []
    for device_index in range(device_count.value):
        major = _ctypes.c_int()
        minor = _ctypes.c_int()
        for attribute, output, description in (
            (_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR, major, "major"),
            (_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR, minor, "minor"),
        ):
            status = int(
                runtime.cudaDeviceGetAttribute(
                    _ctypes.byref(output),
                    attribute,
                    device_index,
                )
            )
            if status != 0:
                _raise_bootstrap_error(
                    f"failed to query compute capability {description} for CUDA device {device_index}: "
                    f"{_cuda_error_string(runtime, status)} (error {status})"
                )
        compute_capabilities.append(major.value * 10 + minor.value)

    return tuple(compute_capabilities)


def _select_kernel_backend(compute_capabilities: _Sequence[int]) -> tuple[str, str]:
    unique_sms = sorted(set(compute_capabilities))
    if not unique_sms:
        _raise_bootstrap_error("no visible CUDA devices were found")
    if len(unique_sms) != 1:
        rendered_sms = ", ".join(f"sm{sm}" for sm in unique_sms)
        _raise_bootstrap_error(
            f"visible CUDA devices use mixed compute capabilities ({rendered_sms}); "
            "Thor currently requires all visible GPUs in one process to use the same SM architecture. "
            "Restrict CUDA_VISIBLE_DEVICES to GPUs with one architecture."
        )

    sm = unique_sms[0]
    try:
        return _KERNEL_BACKENDS[sm]
    except KeyError:
        supported = ", ".join(f"sm{supported_sm}" for supported_sm in sorted(_KERNEL_BACKENDS))
        _raise_bootstrap_error(
            f"visible CUDA devices use unsupported compute capability sm{sm}; supported architectures: {supported}"
        )


def _preload_kernel_backend(thor_version: str) -> None:
    global _kernel_backend_handle

    compute_capabilities = _visible_cuda_compute_capabilities()
    distribution_name, relative_library_path = _select_kernel_backend(compute_capabilities)
    dist = _metadata_distribution(distribution_name)
    if dist.version != thor_version:
        _raise_bootstrap_error(
            f"selected kernel distribution {distribution_name!r} has version {dist.version!r}, "
            f"but {_THOR_DISTRIBUTION!r} has version {thor_version!r}"
        )

    library_path = _resolve_one_distribution_file(
        distribution_name,
        (relative_library_path, f"**/{relative_library_path}"),
        f"sm{compute_capabilities[0]} Thor backend library",
    )
    rtld_flags = getattr(_os, "RTLD_GLOBAL", 0) | getattr(_os, "RTLD_NOW", 0)
    try:
        _kernel_backend_handle = _ctypes.CDLL(str(library_path), mode=rtld_flags)
    except OSError as error:
        _raise_bootstrap_error(
            f"failed to load Thor kernel backend {str(library_path)!r} from {distribution_name!r}: {error}"
        )


def configure() -> None:
    global _configured
    if _configured:
        return

    if _running_under_nanobind_stubgen() or _source_tree_bootstrap_enabled():
        _configured = True
        return

    _validate_resolved_manifest_matches_source_selection()

    # Validate every declared distribution before mutating the process loader
    # state so version or installation problems fail with a single Thor-specific
    # diagnostic rather than a later low-level dynamic linker error.
    for dist in _CUDA_DISTRIBUTIONS:
        _metadata_distribution(dist.name)
    thor_version = _installed_thor_version()
    _validate_kernel_distributions(thor_version)

    _configure_include_dirs()
    _preload_cuda_user_space_libs()
    _preload_kernel_backend(thor_version)
    _configured = True
