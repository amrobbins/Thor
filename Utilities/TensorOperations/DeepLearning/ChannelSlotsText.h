#pragma once

// ChannelSlots.cuh's text, for NVRTC. CMake embeds the file in the library at configure time
// (generated/ThorChannelSlots.cpp, rewritten whenever it changes); ChannelSlotKernels.cpp puts it in front of a family's.
namespace thor::channelslots {

extern const char kHeaderSource[];

}  // namespace thor::channelslots
