#include <jetstream/domains/dsp/atsc1_receiver/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/duplicate/module.hh>
#include <jetstream/domains/dsp/atsc1_demod/module.hh>
#include <jetstream/domains/dsp/atsc1_derandomizer/module.hh>
#include <jetstream/domains/dsp/atsc1_trellis_decoder/module.hh>
#include <jetstream/domains/dsp/deinterleaver/module.hh>
#include <jetstream/domains/dsp/mpegts_deframer/module.hh>
#include <jetstream/domains/dsp/rs_decoder/module.hh>
#include <jetstream/domains/dsp/rrc_filter/module.hh>

namespace Jetstream::Blocks {

namespace {

constexpr F64 kSymbolRate = 4500000.0 * 684.0 / 286.0;
constexpr F32 kRrcSymbolRate = static_cast<F32>(kSymbolRate / 2.0);
constexpr F32 kRrcRollOff = 0.1152f;
constexpr U64 kRrcTaps = 41;
constexpr U64 kConstellationPoints = 4096;
constexpr U64 kRsParityBytes = 20;

}  // namespace

struct Atsc1ReceiverImpl : public Block::Impl, public DynamicConfig<Blocks::Atsc1Receiver> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::RrcFilter> rrcFilterConfig = std::make_shared<Modules::RrcFilter>();
    std::shared_ptr<Modules::Duplicate> duplicateConfig = std::make_shared<Modules::Duplicate>();
    std::shared_ptr<Modules::Atsc1Demod> atsc1DemodConfig = std::make_shared<Modules::Atsc1Demod>();
    std::shared_ptr<Modules::Atsc1TrellisDecoder> atsc1TrellisDecoderConfig =
        std::make_shared<Modules::Atsc1TrellisDecoder>();
    std::shared_ptr<Modules::Deinterleaver> deinterleaverConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::RsDecoder> rsDecoderConfig = std::make_shared<Modules::RsDecoder>();
    std::shared_ptr<Modules::Atsc1Derandomizer> atsc1DerandomizerConfig =
        std::make_shared<Modules::Atsc1Derandomizer>();
    std::shared_ptr<Modules::MpegtsDeframer> mpegtsDeframerConfig = std::make_shared<Modules::MpegtsDeframer>();
};

Result Atsc1ReceiverImpl::configure() {
    rrcFilterConfig->symbolRate = kRrcSymbolRate;
    rrcFilterConfig->sampleRate = static_cast<F32>(sampleRate);
    rrcFilterConfig->rollOff = kRrcRollOff;
    rrcFilterConfig->taps = kRrcTaps;

    duplicateConfig->residency = "host";
    duplicateConfig->outputDevice = GetDeviceName(DeviceType::CPU);

    atsc1DemodConfig->sampleRate = sampleRate;
    atsc1DemodConfig->constellationPoints = kConstellationPoints;

    deinterleaverConfig->mode = "atsc1_byte";

    rsDecoderConfig->parityBytes = kRsParityBytes;

    mpegtsDeframerConfig->packetsPerTick = packetsPerTick;

    return Result::SUCCESS;
}

Result Atsc1ReceiverImpl::define() {
    JST_CHECK(defineInterfaceInput("signal", "Signal", "Complex baseband of one ATSC 1.0 channel."));
    JST_CHECK(defineInterfaceOutput("stream", "Stream", "Recovered MPEG-TS bytes."));
    JST_CHECK(defineInterfaceOutput("constellation", "Constellation", "Symbol level against slicer error."));

    JST_CHECK(defineInterfaceConfig("sampleRate",
                                    "Sample Rate",
                                    "Rate of the input signal.",
                                    {{"type", "float"}, {"unit", "MHz"}, {"scale", 1.0e6f}, {"precision", 3}}));

    JST_CHECK(defineInterfaceConfig("packetsPerTick",
                                    "Packets per Tick",
                                    "Packets written to the stream per buffer.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceMetric("locked",
                                    "Lock",
                                    "Whether field sync has been found.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto locked = moduleReadout<bool>("atsc1_demod", "locked");
            if (!locked) {
                return std::string("Searching");
            }

            return std::string(*locked ? "Locked" : "Searching");
        }));

    JST_CHECK(defineInterfaceMetric("snr",
                                    "SNR",
                                    "Signal-to-noise ratio from the slicer error. Low values mean errors downstream.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto locked = moduleReadout<bool>("atsc1_demod", "locked");
            const auto snr = moduleReadout<F32>("atsc1_demod", "snr");
            if (!locked || !*locked || !snr) {
                return std::string("N/A");
            }

            return jst::fmt::format("{:.1f} dB", *snr);
        }));

    JST_CHECK(defineInterfaceMetric("validPackets",
                                    "Valid Packets",
                                    "Share of packets that passed Reed-Solomon correction. Low values mean a weak signal.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto valid = moduleReadout<U64>("mpegts_deframer", "validPackets");
            const auto total = moduleReadout<U64>("mpegts_deframer", "totalPackets");
            if (!total || *total == 0 || !valid) {
                return std::string("N/A");
            }

            const F64 share = static_cast<F64>(*valid) / static_cast<F64>(*total);
            return jst::fmt::format("{:.1f}%", share * 100.0);
        }));

    JST_CHECK(defineInterfaceMetric("droppedPackets",
                                    "Dropped Packets",
                                    "Valid packets lost because too many were waiting for the stream.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto dropped = moduleReadout<U64>("mpegts_deframer", "droppedPackets");
            if (!dropped) {
                return std::string("0");
            }

            return jst::fmt::format("{}", *dropped);
        }));

    JST_CHECK(defineInterfaceMetric("programTable",
                                    "Programs",
                                    "Programs listed in the stream, with channel numbers and names when available.",
                                    {{"type", "table"}},
        [this]() -> std::any {
            return moduleReadout<Parser::Map>("mpegts_deframer", "programTable").value_or(Parser::Map{});
        }));

    return Result::SUCCESS;
}

Result Atsc1ReceiverImpl::create() {
    JST_CHECK(moduleCreate("rrc_filter", rrcFilterConfig, {
        {"buffer", inputs().at("signal")},
    }));

    JST_CHECK(moduleCreate("duplicate", duplicateConfig, {
        {"buffer", moduleGetOutput({"rrc_filter", "buffer"})},
    }));

    JST_CHECK(moduleCreate("atsc1_demod", atsc1DemodConfig, {
        {"signal", moduleGetOutput({"duplicate", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("atsc1_trellis_decoder", atsc1TrellisDecoderConfig, {
        {"segments", moduleGetOutput({"atsc1_demod", "segments"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("deinterleaver", deinterleaverConfig, {
        {"buffer", moduleGetOutput({"atsc1_trellis_decoder", "codewords"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("rs_decoder", rsDecoderConfig, {
        {"codewords", moduleGetOutput({"deinterleaver", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("atsc1_derandomizer", atsc1DerandomizerConfig, {
        {"payload", moduleGetOutput({"rs_decoder", "payload"})},
        {"valid", moduleGetOutput({"rs_decoder", "valid"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("mpegts_deframer", mpegtsDeframerConfig, {
        {"payload", moduleGetOutput({"atsc1_derandomizer", "payload"})},
        {"valid", moduleGetOutput({"atsc1_derandomizer", "valid"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleExposeOutput("stream", {"mpegts_deframer", "stream"}));
    JST_CHECK(moduleExposeOutput("constellation", {"atsc1_demod", "constellation"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(Atsc1ReceiverImpl,
                   {"rrc_filter"},
                   {"duplicate"},
                   {"atsc1_demod", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"atsc1_trellis_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"deinterleaver", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"rs_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"atsc1_derandomizer", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"mpegts_deframer", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});

}  // namespace Jetstream::Blocks
