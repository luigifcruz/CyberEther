#include <jetstream/domains/dsp/dab_channel/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/reshape/module.hh>
#include <jetstream/domains/dsp/dab_service/module.hh>
#include <jetstream/domains/dsp/dab_superframe/module.hh>
#include <jetstream/domains/dsp/deinterleaver/module.hh>
#include <jetstream/domains/dsp/viterbi_decoder/module.hh>
#include <jetstream/domains/io/video_decoder/module.hh>

namespace Jetstream::Blocks {

namespace {

constexpr const char* kCifShape = "[4, 55296]";
constexpr U64 kPictureSize = 16;

}  // namespace

struct DabChannelImpl : public Block::Impl, public DynamicConfig<Blocks::DabChannel> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Reshape> reshapeConfig = std::make_shared<Modules::Reshape>();
    std::shared_ptr<Modules::Deinterleaver> deinterleaverConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::DabService> dabServiceConfig = std::make_shared<Modules::DabService>();
    std::shared_ptr<Modules::ViterbiDecoder> viterbiDecoderConfig = std::make_shared<Modules::ViterbiDecoder>();
    std::shared_ptr<Modules::DabSuperframe> dabSuperframeConfig = std::make_shared<Modules::DabSuperframe>();
    std::shared_ptr<Modules::VideoDecoder> videoDecoderConfig = std::make_shared<Modules::VideoDecoder>();
};

Result DabChannelImpl::configure() {
    reshapeConfig->shape = kCifShape;
    deinterleaverConfig->mode = "dab_time";
    dabServiceConfig->service = service;
    viterbiDecoderConfig->mode = "dab_r1_4";
    viterbiDecoderConfig->puncturing = "dab_msc";
    videoDecoderConfig->width = kPictureSize;
    videoDecoderConfig->height = kPictureSize;
    videoDecoderConfig->inputFormat = "auto";

    return Result::SUCCESS;
}

Result DabChannelImpl::define() {
    JST_CHECK(defineInterfaceInput("multiplex", "Multiplex", "Main service channel bits with the service list."));
    JST_CHECK(defineInterfaceOutput("audio", "Audio", "Stereo audio of the selected service."));

    JST_CHECK(defineInterfaceConfig("service",
                                    "Service",
                                    "Service to follow: auto, a service ID such as C221, or a label.",
                                    {{"type", "text"}}));

    JST_CHECK(defineInterfaceMetric("service",
                                    "Service",
                                    "The selected service ID and label.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return moduleReadout<std::string>("dab_service", "service").value_or(std::string("None"));
        }));

    JST_CHECK(defineInterfaceMetric("audio",
                                    "Audio",
                                    "Coding of the service's audio.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return moduleReadout<std::string>("dab_superframe", "audio").value_or(std::string("N/A"));
        }));

    JST_CHECK(defineInterfaceMetric("accessUnits",
                                    "Audio Frames",
                                    "Audio frames written since the block started.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return jst::fmt::format("{}", moduleReadout<U64>("dab_superframe", "accessUnits").value_or(0));
        }));

    JST_CHECK(defineInterfaceMetric("status",
                                    "Status",
                                    "Whether the decoder waits, buffers or plays, or why it cannot.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return moduleReadout<std::string>("video_decoder", "status").value_or(std::string("N/A"));
        }));

    JST_CHECK(defineInterfaceMetric("failedUnits",
                                    "Failed",
                                    "Superframes and audio frames that failed their checks.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return jst::fmt::format("{}", moduleReadout<U64>("dab_superframe", "failedUnits").value_or(0));
        }));

    return Result::SUCCESS;
}

Result DabChannelImpl::create() {
    JST_CHECK(moduleCreate("reshape", reshapeConfig, {
        {"buffer", inputs().at("multiplex")},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("deinterleaver", deinterleaverConfig, {
        {"buffer", moduleGetOutput({"reshape", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("dab_service", dabServiceConfig, {
        {"cifs", moduleGetOutput({"deinterleaver", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("viterbi_decoder", viterbiDecoderConfig, {
        {"llrs", moduleGetOutput({"dab_service", "bits"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("dab_superframe", dabSuperframeConfig, {
        {"frames", moduleGetOutput({"viterbi_decoder", "bits"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("video_decoder", videoDecoderConfig, {
        {"stream", moduleGetOutput({"dab_superframe", "stream"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleExposeOutput("audio", {"video_decoder", "audio"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(DabChannelImpl,
                   {"reshape", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"deinterleaver", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"dab_service", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"viterbi_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"dab_superframe", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"video_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});

}  // namespace Jetstream::Blocks
