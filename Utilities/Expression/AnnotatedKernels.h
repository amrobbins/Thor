#pragma once

// Kernels written by hand in CUDA, in a file of their own, as the kernel stitcher takes them: the way in for Thor's
// precompiled kernels as they become JIT kernels. Text only: no CUDA here.
//
// The file is what it was, less what NVRTC does not have (the standard library), with the kernels' annotations in comments
// (KernelStitcher.h, "Annotations"). CMake embeds it in the library (thor_embed_jit_header), and annotatedKernel takes one
// kernel of it. Alone, what is compiled is that kernel's text, in its author's function with its author's parameters, launch
// bounds and __restrict__: the machine code nvcc makes of it (LayerNormForwardKernels.cuh: 60 of 60 instances;
// PackedLayerNormBackwardKernels.cuh: 95 of 95; BatchNormKernels.cuh: 32 of 35, and the same instructions in other registers
// for three).
//
// To convert a kernel (LayerNormForward.{h,cpp} and LayerNormForwardKernels.cuh are the example):
//   1. its device code into a .cuh, with annotations where it loads and stores the elements of its elementwise tensors
//   2. CMakeLists.txt embeds the file, and its launch rule moves to a .cpp, which compiles what annotatedKernel gives
//      (Its parameters as they are: with a struct by value taken apart into its members none of the backward's main kernels
//      kept its machine code.)
//   3. its stage opts in (StageFusion.h), with the kernel's ports and its launch rule
//   4. the precompiled kernel stays only beside a benchmark that times both, until its numbers are in

#include "Utilities/Expression/KernelStitcher.h"

#include <string>
#include <vector>

namespace ThorImplementation {

// The kernel `name` of an annotated file's `text` (a __global__ function, or a template of one), with its template arguments
// in order ("__nv_bfloat16", "32"): the source's prelude (the file without its kernels, then the template's parameters as
// types and constants), attributes, parameters, separate_memory and body. The caller gives the rest: the label, the ports
// and scalars by the parameters' names (of a struct of the file that is passed by value: its members'), the channels, the
// threads of a block and the elements of a slot.
// Throws std::invalid_argument for a kernel that is not in the text or takes another number of arguments.
[[nodiscard]] KernelStitcher::KernelSource annotatedKernel(const std::string& text, const std::string& name, const std::vector<std::string>& template_arguments);

// Such a kernel's whole source, for one that is only ever launched alone and has no ports (a kernel with ports is its
// KernelStitcher::stitch): the function is called `name`, and thor/Rounding.h comes with `formats`.
[[nodiscard]] std::string standaloneSource(const KernelStitcher::KernelSource& kernel, const std::string& name, const std::vector<DataType>& formats);

}  // namespace ThorImplementation
