#pragma once

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Common/Stream.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// What a null source of a concatenate is: zeros, or an array that something else writes (a fused kernel that makes the array
// writes it in its place), whose span is left alone.
enum class NullSources { AreZeros, AreWrittenElsewhere };

// Concatenate the arrays into dest: for every outer slice, array i holds spanElements[i] elements of
// sourceDataTypes[i], and dest holds the spans in order as elements of destDataType. outerSlices is the number of
// valid coordinates before the concatenation axis; for a non-batch physical axis this can be restricted to the valid
// batch prefix. An array of another type than dest's is converted as it moves, element by element as TypeConverter
// converts (the same bits), by the one kernel that reads every array and writes dest: no array is converted ahead of
// the concatenate and nothing is staged. Arrays of dest's type are copied; when every array has it, the launches are
// byte copies. A null sources[i] is zeros: its span of dest is written with zero bits (the zero of every element type)
// and nothing is read for it; or it is not written, by null_sources. Every base is on a boundary of its element type.
void launchConcatenate(void *dest,
                       ThorImplementation::DataType destDataType,
                       const std::vector<void *> &sources,
                       const std::vector<ThorImplementation::DataType> &sourceDataTypes,
                       uint64_t outerSlices,
                       const std::vector<uint64_t> &spanElements,
                       Stream stream,
                       NullSources null_sources = NullSources::AreZeros);
