#include <jetstream/domains/io/video_decoder/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/io/video_decoder/module.hh>

namespace Jetstream::Blocks {

struct VideoDecoderImpl : public Block::Impl, public DynamicConfig<Blocks::VideoDecoder> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::VideoDecoder> videoDecoderConfig = std::make_shared<Modules::VideoDecoder>();
};

Result VideoDecoderImpl::configure() {
    videoDecoderConfig->width = width;
    videoDecoderConfig->height = height;
    videoDecoderConfig->inputFormat = inputFormat;
    videoDecoderConfig->audioSampleRate = audioSampleRate;
    videoDecoderConfig->bufferMs = bufferMs;

    return Result::SUCCESS;
}

Result VideoDecoderImpl::define() {
    JST_CHECK(defineInterfaceInput("stream", "Stream", "Compressed bytes, such as MPEG-TS or fragmented MP4."));
    JST_CHECK(defineInterfaceOutput("frame", "Frame", "The current picture, letterboxed to the frame size."));
    JST_CHECK(defineInterfaceOutput("audio", "Audio", "Stereo audio due since the last buffer."));

    JST_CHECK(defineInterfaceConfig("width",
                                    "Width",
                                    "Width of the output frame.",
                                    {{"type", "uint"}, {"unit", "px"}}));

    JST_CHECK(defineInterfaceConfig("height",
                                    "Height",
                                    "Height of the output frame.",
                                    {{"type", "uint"}, {"unit", "px"}}));

    JST_CHECK(defineInterfaceConfig("inputFormat",
                                    "Input Format",
                                    "Container of the stream, or auto to detect it.",
                                    {{"type", "dropdown"},
                                     {"options", Parser::Sequence{
                                         Parser::Map{{"label", std::string("Auto")}, {"value", std::string("auto")}},
                                         Parser::Map{{"label", std::string("H.264")}, {"value", std::string("h264")}},
                                         Parser::Map{{"label", std::string("HEVC")}, {"value", std::string("hevc")}},
                                         Parser::Map{{"label", std::string("MP4")}, {"value", std::string("mp4")}},
                                         Parser::Map{{"label", std::string("MPEG-2 Video")}, {"value", std::string("mpegvideo")}},
                                         Parser::Map{{"label", std::string("MPEG-TS")}, {"value", std::string("mpegts")}},
                                     }}}));

    JST_CHECK(defineInterfaceConfig("audioSampleRate",
                                    "Audio Rate",
                                    "Sample rate of the audio output.",
                                    {{"type", "uint"}, {"unit", "Hz"}, {"advanced", true}}));

    JST_CHECK(defineInterfaceConfig("bufferMs",
                                    "Buffer",
                                    "Media held before playback starts, to ride out gaps in the stream.",
                                    {{"type", "uint"}, {"unit", "ms"}, {"advanced", true}}));

    JST_CHECK(defineInterfaceMetric("status",
                                    "Status",
                                    "Whether the decoder waits, buffers or plays, or why it cannot.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return moduleReadout<std::string>("video_decoder", "status").value_or(std::string("N/A"));
        }));

    JST_CHECK(defineInterfaceMetric("video",
                                    "Video",
                                    "Codec, size and frame rate of the video stream.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return moduleReadout<std::string>("video_decoder", "video").value_or(std::string("None"));
        }));

    JST_CHECK(defineInterfaceMetric("audio",
                                    "Audio",
                                    "Codec, sample rate and channels of the audio stream.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return moduleReadout<std::string>("video_decoder", "audio").value_or(std::string("None"));
        }));

    JST_CHECK(defineInterfaceMetric("frames",
                                    "Frames",
                                    "Pictures shown since the block started.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return jst::fmt::format("{}", moduleReadout<U64>("video_decoder", "frames").value_or(0));
        }));

    JST_CHECK(defineInterfaceMetric("droppedFrames",
                                    "Dropped",
                                    "Pictures skipped because they were late. A rising count means the chain falls behind.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return jst::fmt::format("{}", moduleReadout<U64>("video_decoder", "droppedFrames").value_or(0));
        }));

    return Result::SUCCESS;
}

Result VideoDecoderImpl::create() {
    JST_CHECK(moduleCreate("video_decoder", videoDecoderConfig, {
        {"stream", inputs().at("stream")},
    }));
    JST_CHECK(moduleExposeOutput("frame", {"video_decoder", "frame"}));
    JST_CHECK(moduleExposeOutput("audio", {"video_decoder", "audio"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(VideoDecoderImpl, {"video_decoder"});

}  // namespace Jetstream::Blocks
