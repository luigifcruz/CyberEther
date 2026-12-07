#include <jetstream/domains/dsp/atsc3_channel/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/atsc3_transport/module.hh>
#include <jetstream/domains/io/video_decoder/module.hh>

#include <algorithm>
#include <mutex>
#include <optional>

namespace Jetstream::Blocks {

namespace {

constexpr U64 kBufferMs = 750;
constexpr U64 kRouteProtocol = 1;

Parser::Sequence AutoOption() {
    return {Parser::Map{{"label", std::string("Auto")}, {"value", std::string("auto")}}};
}

}  // namespace

struct Atsc3ChannelImpl : public Block::Impl, public DynamicConfig<Blocks::Atsc3Channel> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Atsc3Transport> atsc3TransportConfig = std::make_shared<Modules::Atsc3Transport>();
    std::shared_ptr<Modules::VideoDecoder> videoDecoderConfig = std::make_shared<Modules::VideoDecoder>();

 private:
    Parser::Sequence serviceOptions();

    std::mutex optionsMutex;
    std::optional<U64> cachedVersion;
    Parser::Sequence cachedOptions = AutoOption();
};

Parser::Sequence Atsc3ChannelImpl::serviceOptions() {
    if (!inputs().contains("packets")) {
        return AutoOption();
    }
    const std::any value = inputs().at("packets").tensor.attribute("serviceList");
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
    for (const auto& entry : Parser::Get<Parser::Sequence>(list, "services")) {
        if (entry.type() != typeid(Parser::Map)) {
            continue;
        }
        const auto& service = std::any_cast<const Parser::Map&>(entry);
        if (Parser::Get<U64>(service, "protocol") != kRouteProtocol ||
            Parser::Get<U64>(service, "destinationAddress") == 0) {
            continue;
        }
        const auto major = Parser::Get<U64>(service, "majorChannel");
        const auto name = Parser::Get<std::string>(service, "name");
        const auto value = (major > 0)
            ? jst::fmt::format("{}.{}", major, Parser::Get<U64>(service, "minorChannel"))
            : jst::fmt::format("{}", Parser::Get<U64>(service, "serviceId"));
        entries.emplace_back(name.empty() ? value : jst::fmt::format("{} {}", value, name), value);
    }
    std::sort(entries.begin(), entries.end());

    cachedVersion = version;
    cachedOptions = AutoOption();
    for (const auto& [label, option] : entries) {
        cachedOptions.push_back(Parser::Map{{"label", label}, {"value", option}});
    }
    return cachedOptions;
}

Result Atsc3ChannelImpl::configure() {
    atsc3TransportConfig->service = service;

    videoDecoderConfig->width = width;
    videoDecoderConfig->height = height;
    videoDecoderConfig->inputFormat = "mp4";
    videoDecoderConfig->bufferMs = kBufferMs;

    return Result::SUCCESS;
}

Result Atsc3ChannelImpl::define() {
    JST_CHECK(defineInterfaceInput("packets", "Packets", "IPv4 datagrams of an ATSC 3.0 pipe."));
    JST_CHECK(defineInterfaceOutput("frame", "Frame", "The current picture of the service."));

    JST_CHECK(defineInterfaceConfig("service",
                                    "Service",
                                    "Service to play: auto, or a service listed by the ATSC 3.0 Receiver.",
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

    JST_CHECK(defineInterfaceMetric("service",
                                    "Service",
                                    "The selected channel and name.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return moduleReadout<std::string>("atsc3_transport", "service").value_or(std::string("None"));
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

    return Result::SUCCESS;
}

Result Atsc3ChannelImpl::create() {
    JST_CHECK(moduleCreate("atsc3_transport", atsc3TransportConfig, {
        {"packets", inputs().at("packets")},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("video_decoder", videoDecoderConfig, {
        {"stream", moduleGetOutput({"atsc3_transport", "stream"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleExposeOutput("frame", {"video_decoder", "frame"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(Atsc3ChannelImpl,
                   {"atsc3_transport", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"video_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});

}  // namespace Jetstream::Blocks
