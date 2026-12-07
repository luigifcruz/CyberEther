#include <jetstream/domains/dsp/atsc1_channel/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/mpegts_program/module.hh>
#include <jetstream/domains/io/video_decoder/module.hh>

#include <algorithm>
#include <mutex>
#include <optional>

namespace Jetstream::Blocks {

namespace {

Parser::Sequence AutoOption() {
    return {Parser::Map{{"label", std::string("Auto")}, {"value", std::string("auto")}}};
}

}  // namespace

struct Atsc1ChannelImpl : public Block::Impl, public DynamicConfig<Blocks::Atsc1Channel> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::MpegtsProgram> mpegtsProgramConfig = std::make_shared<Modules::MpegtsProgram>();
    std::shared_ptr<Modules::VideoDecoder> videoDecoderConfig = std::make_shared<Modules::VideoDecoder>();

 private:
    Parser::Sequence serviceOptions();

    std::mutex optionsMutex;
    std::optional<U64> cachedVersion;
    Parser::Sequence cachedOptions = AutoOption();
};

Parser::Sequence Atsc1ChannelImpl::serviceOptions() {
    if (!inputs().contains("stream")) {
        return AutoOption();
    }
    const std::any value = inputs().at("stream").tensor.attribute("programList");
    if (value.type() != typeid(Parser::Map)) {
        return AutoOption();
    }
    const auto& list = std::any_cast<const Parser::Map&>(value);
    const U64 version = Parser::Get<U64>(list, "version");

    std::lock_guard lock(optionsMutex);
    if (cachedVersion == version) {
        return cachedOptions;
    }

    std::vector<std::pair<std::string, std::string>> entries;
    for (const auto& entry : Parser::Get<Parser::Sequence>(list, "programs")) {
        if (entry.type() != typeid(Parser::Map)) {
            continue;
        }
        const auto& program = std::any_cast<const Parser::Map&>(entry);
        if (Parser::Get<U64>(program, "mapPid") == 0) {
            continue;
        }
        const auto major = Parser::Get<U64>(program, "majorChannel");
        const auto name = Parser::Get<std::string>(program, "name");
        if (major > 0) {
            const auto channel = jst::fmt::format("{}.{}", major, Parser::Get<U64>(program, "minorChannel"));
            entries.emplace_back(name.empty() ? channel : jst::fmt::format("{} {}", channel, name), channel);
        } else {
            const auto number = jst::fmt::format("{}", Parser::Get<U64>(program, "number"));
            entries.emplace_back(jst::fmt::format("Program {}", number), number);
        }
    }
    std::sort(entries.begin(), entries.end());

    cachedVersion = version;
    cachedOptions = AutoOption();
    for (const auto& [label, option] : entries) {
        cachedOptions.push_back(Parser::Map{{"label", label}, {"value", option}});
    }
    return cachedOptions;
}

Result Atsc1ChannelImpl::configure() {
    mpegtsProgramConfig->service = service;

    videoDecoderConfig->width = width;
    videoDecoderConfig->height = height;
    videoDecoderConfig->inputFormat = "mpegts";
    videoDecoderConfig->bufferMs = bufferMs;

    return Result::SUCCESS;
}

Result Atsc1ChannelImpl::define() {
    JST_CHECK(defineInterfaceInput("stream", "Stream", "MPEG-TS bytes of an ATSC 1.0 channel."));
    JST_CHECK(defineInterfaceOutput("frame", "Frame", "The current picture of the program."));
    JST_CHECK(defineInterfaceOutput("audio", "Audio", "Stereo audio of the program."));

    JST_CHECK(defineInterfaceConfig("service",
                                    "Service",
                                    "Program to play: auto, or a program listed by the ATSC 1.0 Receiver.",
                                    {{"type", "dropdown"}, {"options", AutoOption()}},
                                    [this]() { return serviceOptions(); }));

    JST_CHECK(defineInterfaceConfig("width",
                                    "Width",
                                    "Width of the output frame.",
                                    {{"type", "uint"}, {"unit", "px"}}));

    JST_CHECK(defineInterfaceConfig("height",
                                    "Height",
                                    "Height of the output frame.",
                                    {{"type", "uint"}, {"unit", "px"}}));

    JST_CHECK(defineInterfaceConfig("bufferMs",
                                    "Buffer",
                                    "Media held before playback starts, to ride out gaps in the stream.",
                                    {{"type", "uint"}, {"unit", "ms"}}));

    JST_CHECK(defineInterfaceMetric("service",
                                    "Service",
                                    "The selected channel and name, or program number.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return moduleReadout<std::string>("mpegts_program", "service").value_or(std::string("None"));
        }));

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

    return Result::SUCCESS;
}

Result Atsc1ChannelImpl::create() {
    JST_CHECK(moduleCreate("mpegts_program", mpegtsProgramConfig, {
        {"stream", inputs().at("stream")},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("video_decoder", videoDecoderConfig, {
        {"stream", moduleGetOutput({"mpegts_program", "stream"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleExposeOutput("frame", {"video_decoder", "frame"}));
    JST_CHECK(moduleExposeOutput("audio", {"video_decoder", "audio"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(Atsc1ChannelImpl,
                   {"mpegts_program", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"video_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});

}  // namespace Jetstream::Blocks
