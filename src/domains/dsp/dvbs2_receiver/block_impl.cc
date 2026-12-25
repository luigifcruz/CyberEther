#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <string_view>

#include <jetstream/detail/block_impl.hh>
#include <jetstream/domains/core/multiply_constant/module.hh>
#include <jetstream/domains/dsp/bch_decoder/module.hh>
#include <jetstream/domains/dsp/deinterleaver/module.hh>
#include <jetstream/domains/dsp/dvbs2_plframe/module.hh>
#include <jetstream/domains/dsp/dvbs2_receiver/block.hh>
#include <jetstream/domains/dsp/dvbs2_transport/module.hh>
#include <jetstream/domains/dsp/ldpc_decoder/module.hh>
#include <jetstream/domains/dsp/soft_demapper/module.hh>
#include <jetstream/memory/attributes.hh>

#include "jetstream/detail/dvbs2_profile.hh"

namespace Jetstream::Blocks {

namespace {

constexpr std::array<std::string_view, 28> kModes{
    "QPSK 1/4", "QPSK 1/3", "QPSK 2/5", "QPSK 1/2", "QPSK 3/5", "QPSK 2/3",
    "QPSK 3/4", "QPSK 4/5", "QPSK 5/6", "QPSK 8/9", "QPSK 9/10",
    "8PSK 3/5", "8PSK 2/3", "8PSK 3/4", "8PSK 5/6", "8PSK 8/9", "8PSK 9/10",
    "16APSK 2/3", "16APSK 3/4", "16APSK 4/5", "16APSK 5/6", "16APSK 8/9", "16APSK 9/10",
    "32APSK 3/4", "32APSK 4/5", "32APSK 5/6", "32APSK 8/9", "32APSK 9/10",
};

Parser::Sequence Options(std::span<const std::string_view> values) {
    Parser::Sequence options;
    for (const auto value : values) {
        options.push_back(Parser::Map{{"label", std::string(value)}, {"value", std::string(value)}});
    }
    return options;
}

constexpr std::array<std::string_view, 2> kFrameSizes{"Normal", "Short"};
constexpr std::array<std::string_view, 3> kRolloffs{"0.20", "0.25", "0.35"};
constexpr std::array<F64, 3> kRolloffValues{0.20, 0.25, 0.35};
constexpr F32 kConstellationDisplayScale = 2.0f / 3.0f;

}  // namespace

struct Dvbs2ReceiverImpl : public Block::Impl, public DynamicConfig<Dvbs2Receiver> {
 public:
    Result define() override;
    Result configure() override;
    Result create() override;

 private:
    std::shared_ptr<Modules::Dvbs2Plframe> plframe = std::make_shared<Modules::Dvbs2Plframe>();
    std::shared_ptr<Modules::SoftDemapper> demapper = std::make_shared<Modules::SoftDemapper>();
    std::shared_ptr<Modules::Deinterleaver> deinterleaver = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::LdpcDecoder> ldpc = std::make_shared<Modules::LdpcDecoder>();
    std::shared_ptr<Modules::BchDecoder> bch = std::make_shared<Modules::BchDecoder>();
    std::shared_ptr<Modules::Dvbs2Transport> transport = std::make_shared<Modules::Dvbs2Transport>();
};

Result Dvbs2ReceiverImpl::define() {
    JST_CHECK(defineInterfaceInput("signal", "Signal", "Complex baseband of one DVB-S2 channel."));
    JST_CHECK(defineInterfaceOutput("stream", "Stream", "Recovered, CRC-checked MPEG-TS packets."));
    JST_CHECK(defineInterfaceOutput("constellation", "Constellation", "Corrected XFECFRAME cells scaled for display."));
    JST_CHECK(defineInterfaceConfig("modcod", "MODCOD", "Modulation and code rate.",
                                    {{"type", "dropdown"}, {"options", Options(kModes)}}));
    JST_CHECK(defineInterfaceConfig("frameSize", "Frame Size", "Physical FECFRAME size.",
                                    {{"type", "dropdown"}, {"options", Options(kFrameSizes)}}));
    JST_CHECK(defineInterfaceConfig("pilots", "Pilots", "Expect physical-layer pilot blocks.", {{"type", "bool"}}));
    JST_CHECK(defineInterfaceConfig("rolloff", "Roll-off", "Transmit root-raised-cosine roll-off.",
                                    {{"type", "dropdown"}, {"options", Options(kRolloffs)}}));
    JST_CHECK(defineInterfaceConfig("sampleRate", "Sample Rate", "Fallback when the input has no sample-rate metadata.",
                                    {{"type", "float"}, {"unit", "MHz"}, {"scale", 1.0e6f}, {"precision", 6}}));
    JST_CHECK(defineInterfaceConfig("symbolRate", "Symbol Rate", "Transmitted symbols per second.",
                                    {{"type", "float"}, {"unit", "MBd"}, {"scale", 1.0e6f}, {"precision", 6}}));
    JST_CHECK(defineInterfaceConfig("goldCode", "Gold Code", "Physical layer scrambling sequence index.",
                                    {{"type", "int"}, {"advanced", true}}));
    JST_CHECK(defineInterfaceConfig("maxIterations", "LDPC Limit", "Maximum LDPC decoder iterations per frame.",
                                    {{"type", "int"}, {"advanced", true}}));
    JST_CHECK(defineInterfaceMetric("locked", "PL Lock", "Physical frame alignment.", {{"type", "label"}},
        [this]() -> std::any { return std::string(moduleReadout<bool>("plframe", "locked").value_or(false) ? "Locked" : "Searching"); }));
    JST_CHECK(defineInterfaceMetric("detected", "Detected", "Latest detected modulation and code rate.", {{"type", "label"}},
        [this]() -> std::any {
            const U64 pls = moduleReadout<U64>("plframe", "detected").value_or(0);
            return pls ? std::string(kModes[(pls >> 2) - 1]) + ((pls & 2) ? " short" : " normal") : std::string("None");
        }));
    JST_CHECK(defineInterfaceMetric("carrierHz", "Applied Offset", "Carrier correction applied before timing.", {{"type", "label"}},
        [this]() -> std::any { return jst::fmt::format("{:.1f} Hz", moduleReadout<F32>("plframe", "carrierHz").value_or(0.0f)); }));
    JST_CHECK(defineInterfaceMetric("badFrames", "Rejected BBFRAMEs", "Framing or FEC failures.", {{"type", "label"}},
        [this]() -> std::any { return std::to_string(moduleReadout<U64>("transport", "badFrames").value_or(0)); }));
    JST_CHECK(defineInterfaceMetric("merDb",
                                    "PL Header MER",
                                    "Modulation error ratio of the last locked physical-layer header. Higher is better.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto merDb = moduleReadout<F32>("plframe", "merDb");
            if (!merDb || std::isnan(*merDb)) {
                return std::string("N/A");
            }

            return jst::fmt::format("{:.1f} dB", *merDb);
        }));

    JST_CHECK(defineInterfaceMetric("fer",
                                    "BBFRAME FER",
                                    "Share of observed frames rejected by FEC or header validation since start. Frames missed before decoding are not counted.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto fer = moduleReadout<F64>("transport", "fer");
            if (!fer || *fer < 0) {
                return std::string("N/A");
            }

            return jst::fmt::format("{:.3f}%", *fer * 100.0);
        }));

    JST_CHECK(defineInterfaceMetric("badPackets", "Packet CRC Errors", "Discarded packets with incorrect CRC.", {{"type", "label"}},
        [this]() -> std::any { return std::to_string(moduleReadout<U64>("transport", "badPackets").value_or(0)); }));
    return Result::SUCCESS;
}

Result Dvbs2ReceiverImpl::configure() {
    const auto mode = std::ranges::find(kModes, modcod);
    const auto roll = std::ranges::find(kRolloffs, rolloff);
    if (mode == kModes.end() || roll == kRolloffs.end() || std::ranges::find(kFrameSizes, frameSize) == kFrameSizes.end()) {
        JST_ERROR("[BLOCK_DVBS2_RECEIVER] Unknown MODCOD, frame size, or roll-off.");
        return Result::ERROR;
    }
    const U64 id = static_cast<U64>(mode - kModes.begin()) + 1;
    const auto profile = detail::dvbs2::ResolveProfile(id, frameSize == "Short", pilots);
    if (!profile) {
        JST_ERROR("[BLOCK_DVBS2_RECEIVER] MODCOD '{}' does not support the selected frame size.", modcod);
        return Result::ERROR;
    }
    std::optional<F32> inputRate;
    if (inputs().contains("signal")) {
        JST_CHECK(ReadAttribute(inputs().at("signal").tensor, "sampleRate", inputRate));
    }
    plframe->sampleRate = inputRate.value_or(sampleRate);
    plframe->symbolRate = symbolRate;
    plframe->modcod = id;
    plframe->shortFrame = profile->shortFrame;
    plframe->pilots = pilots;
    plframe->rolloff = kRolloffValues[roll - kRolloffs.begin()];
    plframe->goldCode = goldCode;
    auto rate = std::string(mode->substr(mode->find(' ') + 1));
    std::replace(rate.begin(), rate.end(), '/', '_');
    if (profile->bitsPerSymbol == 2) {
        demapper->constellation = "dvbs2_qpsk";
        deinterleaver->mode = "passthrough";
    } else if (profile->bitsPerSymbol == 3) {
        demapper->constellation = "dvbs2_8psk";
        deinterleaver->mode = profile->reverseColumns ? "dvbs2_8psk_3_5" : "dvbs2_8psk";
    } else {
        deinterleaver->mode = profile->bitsPerSymbol == 4 ? "dvbs2_16apsk" : "dvbs2_32apsk";
        demapper->constellation = deinterleaver->mode + '_' + rate;
    }
    demapper->exactLogMap = true;
    demapper->noiseFactor = 1.0f;

    ldpc->profile = std::string(profile->shortFrame ? "dvbs2_short_" : "dvbs2_normal_") + rate;
    ldpc->maxIterations = maxIterations;
    bch->profile = profile->shortFrame ? "dvbs2_short" : "dvbs2_normal_t" + std::to_string(profile->bchCorrectionLimit);
    return Result::SUCCESS;
}

Result Dvbs2ReceiverImpl::create() {
    JST_CHECK(moduleCreate("plframe", plframe, {{"signal", inputs().at("signal")}}, DeviceType::CPU, RuntimeType::NATIVE, "generic"));
    JST_CHECK(moduleCreate("demapper", demapper, {{"cells", moduleGetOutput({"plframe", "cells"})}}, DeviceType::CPU, RuntimeType::NATIVE, "generic"));
    JST_CHECK(moduleCreate("deinterleaver", deinterleaver, {{"buffer", moduleGetOutput({"demapper", "llrs"})}}, DeviceType::CPU, RuntimeType::NATIVE, "generic"));
    JST_CHECK(moduleCreate("ldpc", ldpc, {{"llrs", moduleGetOutput({"deinterleaver", "buffer"})}}, DeviceType::CPU, RuntimeType::NATIVE, "generic"));
    JST_CHECK(moduleCreate("bch", bch, {{"bits", moduleGetOutput({"ldpc", "bits"})}}, DeviceType::CPU, RuntimeType::NATIVE, "generic"));
    JST_CHECK(moduleCreate("transport", transport, {
        {"payload", moduleGetOutput({"bch", "payload"})},
        {"valid", moduleGetOutput({"bch", "valid"})},
        {"sequence", moduleGetOutput({"plframe", "sequence"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));
    JST_CHECK(moduleExposeOutput("stream", {"transport", "stream"}));
    auto multiplyConstantConfig = std::make_shared<Modules::MultiplyConstant>();
    multiplyConstantConfig->constant = kConstellationDisplayScale;
    JST_CHECK(moduleCreate("multiply_constant", multiplyConstantConfig,
                           {{"factor", moduleGetOutput({"plframe", "cells"})}},
                           DeviceType::CPU, RuntimeType::NATIVE, "generic"));
    JST_CHECK(moduleExposeOutput("constellation", {"multiply_constant", "product"}));
    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(Dvbs2ReceiverImpl,
                   {"dvbs2_plframe", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"soft_demapper", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"deinterleaver", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"ldpc_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"bch_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"dvbs2_transport", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"multiply_constant", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});

}  // namespace Jetstream::Blocks
