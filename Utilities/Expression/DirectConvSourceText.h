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
[[nodiscard]] uint32_t elementBytes(DataType dtype);
[[nodiscard]] std::string storageType(DataType dtype);

// A storage value as FP32.
[[nodiscard]] std::string decode(const std::string& expr, DataType dtype);
// An FP32 value as storage, by Thor's round-to-nearest rule (thor/Rounding.h).
[[nodiscard]] std::string encode(const std::string& expr, DataType dtype);
// Two FP32 values as one pair of a 16-bit format: one conversion for both. a is the element at the lower address.
[[nodiscard]] std::string encodePair(const std::string& a, const std::string& b, DataType dtype);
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
[[nodiscard]] std::string gradientSumsFinishSource(const std::string& kernel_name,
                                                   uint64_t channels,
                                                   uint32_t taps,
                                                   bool bias_gradient,
                                                   DataType filter_gradient_dtype,
                                                   DataType bias_gradient_dtype);
[[nodiscard]] uint64_t gradientSumsFinishThreads(uint64_t channels, uint32_t taps, bool bias_gradient);

// From acc_0 ... acc_{P-1} (FP32): the epilogue, then one packet stored at `address` (a pointer to the output dtype).
// 16-bit outputs are converted two at a time.
void epilogueAndStore(std::ostringstream& ss,
                      const std::string& indent,
                      uint32_t P,
                      const DirectConv1d::Epilogue& epilogue,
                      DataType output_dtype,
                      const std::string& address);

// One packet of dtype, declared as `name`, from P FP32 values (value(j)). 16-bit elements are converted two at a time.
void encodePacket(std::ostringstream& ss,
                  const std::string& indent,
                  uint32_t P,
                  DataType dtype,
                  const std::string& name,
                  const std::function<std::string(uint32_t)>& value);

// "<the packet of packet_bytes at address (a pointer to dtype)> = ", to be followed by a packet value.
[[nodiscard]] std::string storeAt(const std::string& address, uint32_t packet_bytes, DataType dtype);

// The JIT includes for the formats a kernel converts.
[[nodiscard]] std::string formatIncludes(const std::vector<DataType>& dtypes);

// The most value operands an epilogue has (Epilogue::value_operands).
inline constexpr size_t kMaxValueOperands = 4;

}  // namespace ThorImplementation::DirectConvText
