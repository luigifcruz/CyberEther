#ifndef JETSTREAM_DOMAINS_IO_VIDEO_DECODER_MODULE_HH
#define JETSTREAM_DOMAINS_IO_VIDEO_DECODER_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct VideoDecoder : public Module::Config {
    U64 width = 640;
    U64 height = 360;
    std::string inputFormat = "auto";
    U64 audioSampleRate = 48000;
    U64 bufferMs = 750;
    U64 byteCapacity = 8 * 1024 * 1024;

    JST_MODULE_TYPE(video_decoder);
    JST_MODULE_PARAMS(width, height, inputFormat, audioSampleRate, bufferMs, byteCapacity);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_IO_VIDEO_DECODER_MODULE_HH
