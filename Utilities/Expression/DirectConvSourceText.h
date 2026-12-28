#pragma once

// The text the direct convolution kernels' source generators share (DirectConv1dSource.cpp, where these are defined,
// and DirectConvNdSource.cpp): storage types, packets of up to 16 bytes, the conversions to and from FP32, and the
// epilogue's statements. Each returns or writes C++ source text for an NVRTC kernel.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/DirectConv1dSource.h"

#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace ThorImplementation::DirectConvText {

// FP32, FP16 or BF16: what a direct kernel's tensors hold.
[[nodiscard]] bool isValueDType(DataType dtype);
// FP8 E4M3 or E5M2: what the block store (Fp8BlockStore) writes its copies in, and what a fused kernel's tensors may hold
// too (KernelStitcher). The convolution kernels load and store none.
[[nodiscard]] bool isFp8DType(DataType dtype);
[[nodiscard]] uint32_t elementBytes(DataType dtype);
[[nodiscard]] std::string storageType(DataType dtype);

// A storage value as FP32.
[[nodiscard]] std::string decode(const std::string& expr, DataType dtype);
// An FP32 value as storage, by Thor's round-to-nearest rule (thor/Rounding.h).
[[nodiscard]] std::string encode(const std::string& expr, DataType dtype);
// Two FP32 values as one pair of a 16-bit or FP8 format: one conversion for both. a is the element at the lower address.
[[nodiscard]] std::string encodePair(const std::string& a, const std::string& b, DataType dtype);
// An FP8 pair (an lvalue of pairType) as a float2, x the element at the lower address: one conversion out of FP8 for both.
[[nodiscard]] std::string decodeFp8Pair(const std::string& pair);
[[nodiscard]] std::string pairType(DataType dtype);

// The type one packet is loaded and stored as.
[[nodiscard]] std::string packetType(uint32_t packet_bytes, DataType dtype);
// Element `lane` of a packet variable, as an lvalue of the storage type.
[[nodiscard]] std::string packetLane(const std::string& packet, uint32_t packet_bytes, DataType dtype, uint32_t lane, bool for_write);

void replaceAll(std::string& text, const std::string& from, const std::string& to);
// An epilogue's text for packet element `lane`: {acc}, {eN}, {vN} and {j} filled.
[[nodiscard]] std::string substitute(std::string text, uint32_t lane, size_t operands);

// The epilogue's derivative at z: its statements written to ss, then the expression returned. operand(i) names channel
// operand i; `site` (an identifier) keeps the statements' names apart from those of every other place it is taken.
[[nodiscard]] std::string derivativeAt(std::ostringstream& ss,
                                       const std::string& indent,
                                       const DirectConv1d::Epilogue& epilogue,
                                       const std::string& z,
                                       const std::function<std::string(size_t)>& operand,
                                       const std::string& site);

// The finish of a filter gradient whose main kernel leaves sets of sums in scratch (the channels-last backwards of
// every rank): scratch[(set * (taps + 1) + sum) * channels + channel], a set's sums being its taps and then the bias.
// The kernel
//   void <kernel_name>(const float* scratch, DW* dw, DB* dbias, unsigned int sets)
// adds a channel's sets in a fixed order and writes dw[channel * taps + tap] and, with bias_gradient, dbias[channel];
// launched in blocks of 256 threads, gradientSumsFinishThreads of them.
// With `of` the sums are of `taps` of a filter's taps (TapsOfFilter), and the kernel writes those taps of the whole
// filter's gradient: dw[channel * filter_taps + the tap's place].
// Which of a filter's taps a kernel's are: tap k of the kernel is the filter's tap
//   first_tap + k                              (run 0: adjacent taps)
//   first_tap + (k / run) * period + k % run   (runs of `run` adjacent taps, `period` taps from a run's first to the
//                                               next's: every tap of the axes outside a run of an inner axis' taps)
// With first_tap_at_launch the kernel takes first_tap at its launch and its source does not hold it,
//   void <kernel_name>(const float* scratch, DW* dw, DB* dbias, unsigned int sets, unsigned int first_tap)
// so that the finishes of as many taps of a filter are one source.
// With group_inputs (groups of several channels whose filter is laid by input channel, [C_in, R * m] with m
// group_outputs: the ragged mixing layer's GEMM layout, DirectConvNd::ForwardSpec::filter_transposed), a channel's
// taps are group_inputs a tap of the filter, in the filter's order, and place p of channel c is written at
//   dw[((c / group_outputs) * group_inputs + p % group_inputs) * (R * group_outputs) + (p / group_inputs) * group_outputs
//      + c % group_outputs]
// with R the filter's taps (a channel's count of them over group_inputs).
struct TapsOfFilter {
    uint32_t filter_taps = 0;  // the whole filter's; 0: the kernel's taps are the filter's
    uint32_t first_tap = 0;
    bool first_tap_at_launch = false;
    uint32_t run = 0;
    uint32_t period = 0;
    uint32_t group_inputs = 0;  // 0: dw[channel * taps + place]
    uint32_t group_outputs = 0;
};
[[nodiscard]] std::string gradientSumsFinishSource(const std::string& kernel_name,
                                                   uint64_t channels,
                                                   uint32_t taps,
                                                   bool bias_gradient,
                                                   DataType filter_gradient_dtype,
                                                   DataType bias_gradient_dtype,
                                                   const TapsOfFilter& of = {});
[[nodiscard]] uint64_t gradientSumsFinishThreads(uint64_t channels, uint32_t taps, bool bias_gradient);

// From acc_0 ... acc_{P-1} (FP32): the epilogue's results, declared as r_0 ... r_{P-1}, whose names are returned.
std::vector<std::string> epilogueResults(std::ostringstream& ss, const std::string& indent, uint32_t P, const DirectConv1d::Epilogue& epilogue);

// From acc_0 ... acc_{P-1} (FP32): the epilogue, then one packet stored at `address` (a pointer to the output dtype).
// 16-bit outputs are converted two at a time. An FP8 output throws std::logic_error: FP8 is stored by blocks, by the
// block store.
void epilogueAndStore(std::ostringstream& ss,
                      const std::string& indent,
                      uint32_t P,
                      const DirectConv1d::Epilogue& epilogue,
                      DataType output_dtype,
                      const std::string& address);

// One packet of dtype, declared as `name`, from P FP32 values (value(j)). Elements of fewer than 32 bits are converted two at
// a time.
void encodePacket(std::ostringstream& ss,
                  const std::string& indent,
                  uint32_t P,
                  DataType dtype,
                  const std::string& name,
                  const std::function<std::string(uint32_t)>& value);

// "<the packet of packet_bytes at address (a pointer to dtype)> = ", to be followed by a packet value.
[[nodiscard]] std::string storeAt(const std::string& address, uint32_t packet_bytes, DataType dtype);

// The JIT includes for the formats a kernel converts, and "thor/Math.h" (an epilogue may call it).
[[nodiscard]] std::string formatIncludes(const std::vector<DataType>& dtypes);

// The most value operands an epilogue has (Epilogue::value_operands).
inline constexpr size_t kMaxValueOperands = 4;

}  // namespace ThorImplementation::DirectConvText
