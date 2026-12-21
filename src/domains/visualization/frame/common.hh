#ifndef JETSTREAM_DOMAINS_VISUALIZATION_FRAME_COMMON_HH
#define JETSTREAM_DOMAINS_VISUALIZATION_FRAME_COMMON_HH

#include <string>

#include "jetstream/types.hh"

namespace Jetstream::detail {

constexpr U64 kFrameMaxOverlays = 15;

inline std::string FrameInputPortName(const U64 index) {
    return index == 0 ? "frame" : "overlay" + std::to_string(index);
}

}  // namespace Jetstream::detail

#endif  // JETSTREAM_DOMAINS_VISUALIZATION_FRAME_COMMON_HH
