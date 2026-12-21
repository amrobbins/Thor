#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ThorImplementation {

// The dims of an einsum's result over operands of these dims (EinsumParser::parseAndResolve): the output labels'
// extents, and {1} for a scalar result, as Einsum::stamp stores it. Throws for a malformed equation or operands that
// do not fit it.
[[nodiscard]] std::vector<uint64_t> einsumOutputDimensions(const std::string& equation,
                                                           const std::vector<std::vector<uint64_t>>& operandDimensions);

// Whether the equation parses (EinsumParser::parse) and names this many operands; throws std::invalid_argument with
// the parser's message otherwise.
void validateEinsumEquation(const std::string& equation, size_t operandCount);

}  // namespace ThorImplementation
