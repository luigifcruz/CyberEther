#ifndef JETSTREAM_DOMAINS_IO_VIDEO_DECODER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_IO_VIDEO_DECODER_MODULE_IMPL_HH

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <jetstream/domains/io/video_decoder/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

#include "tools/library.hh"
#include "tools/session.hh"

namespace Jetstream::Modules {

struct VideoDecoderState {
    std::atomic<U64> sampleCount{0};
    std::atomic<U64> frameSequence{0};
};

struct VideoDecoderImpl : public Module::Impl, public DynamicConfig<VideoDecoder> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;

 protected:
    static constexpr U64 kMaximumSize = 8192;
    static constexpr U64 kMaximumPixels = 3840 * 2160;
    static constexpr U64 kMinimumSampleRate = 8000;
    static constexpr U64 kMaximumSampleRate = 192000;
    static constexpr U64 kMaximumBufferMs = 10000;
    static constexpr U64 kMaximumByteCapacity = 256 * 1024 * 1024;
    static constexpr U64 kReservedChunks = 32;
    static constexpr std::array<const char*, 6> kInputFormats = {"auto", "mpegts", "mp4", "h264", "hevc", "mpegvideo"};

    Tensor stream;
    Tensor frame;
    Tensor audio;

    std::shared_ptr<FfmpegLibrary> library;
    std::unique_ptr<FfmpegSession> session;
    std::shared_ptr<VideoDecoderState> state;

    bool playing = false;
    F64 mediaAnchor = 0.0;
    std::chrono::steady_clock::time_point wallAnchor;
    std::optional<FfmpegPicture> pendingPicture;
    U64 pendingSamples = 0;
    U64 shownFrames = 0;
    U64 skippedFrames = 0;
    Extent2D<U64> notifiedSize = {0, 0};

    Tools::Snapshot<std::string> status{std::string("Stopped")};
    Tools::Snapshot<std::string> videoStream{std::string("None")};
    Tools::Snapshot<std::string> audioStream{std::string("None")};
    Tools::Snapshot<U64> frames{0};
    Tools::Snapshot<U64> droppedFrames{0};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_IO_VIDEO_DECODER_MODULE_IMPL_HH
