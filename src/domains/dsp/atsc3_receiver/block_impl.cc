#include <jetstream/domains/dsp/atsc3_receiver/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/duplicate/module.hh>
#include <jetstream/domains/core/slice/module.hh>
#include <jetstream/domains/dsp/atsc3_alp/module.hh>
#include <jetstream/domains/dsp/atsc3_channel_estimator/module.hh>
#include <jetstream/domains/dsp/atsc3_deframer/module.hh>
#include <jetstream/domains/dsp/atsc3_frame_sync/module.hh>
#include <jetstream/domains/dsp/atsc3_signaling/module.hh>
#include <jetstream/domains/dsp/bch_decoder/module.hh>
#include <jetstream/domains/dsp/deinterleaver/module.hh>
#include <jetstream/domains/dsp/fft/module.hh>
#include <jetstream/domains/dsp/ldpc_decoder/module.hh>
#include <jetstream/domains/dsp/ofdm_sync/module.hh>
#include <jetstream/domains/dsp/pilot_equalizer/module.hh>
#include <jetstream/domains/dsp/soft_demapper/module.hh>
#include <jetstream/memory/attributes.hh>

#include <array>
#include <charconv>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream::Blocks {

namespace {

constexpr U64 kFftSize = 32768;
constexpr U64 kGuardInterval = 1024;
constexpr U64 kPreambleSymbols = 1;
constexpr U64 kPayloadSymbols = 49;
constexpr U64 kActiveCarriers = 27649;
constexpr U64 kActiveStart = (kFftSize - kActiveCarriers + 1) / 2;
constexpr const char* kPilotPattern = "SP12_2";
constexpr const char* kBasicCells = "[0:3820]";
constexpr const char* kConstellationCells = "[0:4096]";
constexpr U64 kSignalingMode = 1;
constexpr U64 kSignalingIterations = 80;
constexpr U64 kPayloadIterations = 50;
constexpr U64 kFecCodewordBits = 64800;
constexpr const char* kSignalingConstellation = "atsc3_qpsk";
constexpr const char* kDefaultModulation = "256-QAM";
constexpr const char* kDefaultCodeRate = "10/15";
constexpr const char* kFecType = "BCH 64K";
constexpr const char* kInterleaving = "CTI";

struct PayloadMode {
    const char* modulation;
    const char* codeRate;
    const char* constellation;
    const char* ldpcProfile;
    const char* bitInterleaver;
    U64 bitsPerCell;
};

constexpr std::array<PayloadMode, 13> kPayloadModes = {{
    {"QPSK", "10/15", "atsc3_qpsk", "atsc3_64k_10_15", "atsc3_bit_64k_10_15_qpsk", 2},
    {"16-QAM", "10/15", "16nuc_10_15", "atsc3_64k_10_15", "atsc3_bit_64k_10_15_16qam", 4},
    {"64-QAM", "10/15", "64nuc_10_15", "atsc3_64k_10_15", "atsc3_bit_64k_10_15_64qam", 6},
    {"256-QAM", "2/15", "256nuc_2_15", "atsc3_64k_2_15", "atsc3_bit_64k_2_15_256qam", 8},
    {"256-QAM", "3/15", "256nuc_3_15", "atsc3_64k_3_15", "atsc3_bit_64k_3_15_256qam", 8},
    {"256-QAM", "4/15", "256nuc_4_15", "atsc3_64k_4_15", "atsc3_bit_64k_4_15_256qam", 8},
    {"256-QAM", "5/15", "256nuc_5_15", "atsc3_64k_5_15", "atsc3_bit_64k_5_15_256qam", 8},
    {"256-QAM", "6/15", "256nuc_6_15", "atsc3_64k_6_15", "atsc3_bit_64k_6_15_256qam", 8},
    {"256-QAM", "7/15", "256nuc_7_15", "atsc3_64k_7_15", "atsc3_bit_64k_7_15_256qam", 8},
    {"256-QAM", "8/15", "256nuc_8_15", "atsc3_64k_8_15", "atsc3_bit_64k_8_15_256qam", 8},
    {"256-QAM", "9/15", "256nuc_9_15", "atsc3_64k_9_15", "atsc3_bit_64k_9_15_256qam", 8},
    {"256-QAM", "10/15", "256nuc", "atsc3_64k_10_15", "atsc3_bit_64k_10_15_256qam", 8},
    {"256-QAM", "11/15", "256nuc_11_15", "atsc3_64k_11_15", "atsc3_bit_64k_11_15_256qam", 8},
}};

const PayloadMode* FindPayloadMode(const std::string& modulation, const std::string& codeRate) {
    for (const auto& entry : kPayloadModes) {
        if (modulation == entry.modulation && codeRate == entry.codeRate) {
            return &entry;
        }
    }

    return nullptr;
}

}  // namespace

struct Atsc3ReceiverImpl : public Block::Impl, public DynamicConfig<Blocks::Atsc3Receiver> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::optional<F32> inputRate() const;
    std::string unsupportedMode();
    Parser::Sequence plpOptions(const std::string& selected);

    std::mutex optionsMutex;
    std::optional<std::string> cachedSelected;
    Parser::Map cachedTable;
    Parser::Sequence cachedOptions;

    std::shared_ptr<Modules::Atsc3FrameSync> atsc3FrameSyncConfig = std::make_shared<Modules::Atsc3FrameSync>();
    std::shared_ptr<Modules::OfdmSync> ofdmSyncConfig = std::make_shared<Modules::OfdmSync>();
    std::shared_ptr<Modules::Fft> fftConfig = std::make_shared<Modules::Fft>();
    std::shared_ptr<Modules::Atsc3ChannelEstimator> atsc3ChannelEstimatorConfig =
        std::make_shared<Modules::Atsc3ChannelEstimator>();
    std::shared_ptr<Modules::PilotEqualizer> preambleEqualizerConfig = std::make_shared<Modules::PilotEqualizer>();
    std::shared_ptr<Modules::Deinterleaver> frequencyConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::Slice> basicSliceConfig = std::make_shared<Modules::Slice>();
    std::shared_ptr<Modules::SoftDemapper> basicDemapperConfig = std::make_shared<Modules::SoftDemapper>();
    std::shared_ptr<Modules::LdpcDecoder> basicLdpcConfig = std::make_shared<Modules::LdpcDecoder>();
    std::shared_ptr<Modules::LdpcDecoder> detailLdpcConfig = std::make_shared<Modules::LdpcDecoder>();
    std::shared_ptr<Modules::BchDecoder> basicBchConfig = std::make_shared<Modules::BchDecoder>();
    std::shared_ptr<Modules::Atsc3Signaling> basicConfig = std::make_shared<Modules::Atsc3Signaling>();
    std::shared_ptr<Modules::SoftDemapper> detailDemapperConfig = std::make_shared<Modules::SoftDemapper>();
    std::shared_ptr<Modules::BchDecoder> detailBchConfig = std::make_shared<Modules::BchDecoder>();
    std::shared_ptr<Modules::Atsc3Signaling> detailConfig = std::make_shared<Modules::Atsc3Signaling>();
    std::shared_ptr<Modules::PilotEqualizer> payloadEqualizerConfig = std::make_shared<Modules::PilotEqualizer>();
    std::shared_ptr<Modules::Atsc3Deframer> atsc3DeframerConfig = std::make_shared<Modules::Atsc3Deframer>();
    std::shared_ptr<Modules::Deinterleaver> timeConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::SoftDemapper> payloadDemapperConfig = std::make_shared<Modules::SoftDemapper>();
    std::shared_ptr<Modules::Deinterleaver> bitConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::LdpcDecoder> payloadLdpcConfig = std::make_shared<Modules::LdpcDecoder>();
    std::shared_ptr<Modules::BchDecoder> payloadBchConfig = std::make_shared<Modules::BchDecoder>();
    std::shared_ptr<Modules::Atsc3Alp> atsc3AlpConfig = std::make_shared<Modules::Atsc3Alp>();
    std::shared_ptr<Modules::Slice> constellationSliceConfig = std::make_shared<Modules::Slice>();
    std::shared_ptr<Modules::Duplicate> toDeviceConfig = std::make_shared<Modules::Duplicate>();
    std::shared_ptr<Modules::Duplicate> toHostConfig = std::make_shared<Modules::Duplicate>();
};

std::optional<F32> Atsc3ReceiverImpl::inputRate() const {
    std::optional<F32> rate;
    if (inputs().contains("signal") &&
        ReadAttribute(inputs().at("signal").tensor, "sampleRate", rate) != Result::SUCCESS) {
        rate.reset();
    }
    return rate;
}

Result Atsc3ReceiverImpl::configure() {
    atsc3FrameSyncConfig->sampleRate = inputRate().value_or(sampleRate);
    atsc3FrameSyncConfig->fftSize = kFftSize;
    atsc3FrameSyncConfig->guardInterval = kGuardInterval;
    atsc3FrameSyncConfig->preambleSymbols = kPreambleSymbols;
    atsc3FrameSyncConfig->payloadSymbols = kPayloadSymbols;

    ofdmSyncConfig->fftSize = kFftSize;
    ofdmSyncConfig->guardInterval = kGuardInterval;
    ofdmSyncConfig->symbolCount = kPreambleSymbols + kPayloadSymbols;

    atsc3ChannelEstimatorConfig->fftSize = kFftSize;
    atsc3ChannelEstimatorConfig->guardInterval = kGuardInterval;
    atsc3ChannelEstimatorConfig->preambleSymbols = kPreambleSymbols;
    atsc3ChannelEstimatorConfig->payloadSymbols = kPayloadSymbols;
    atsc3ChannelEstimatorConfig->pilotPattern = kPilotPattern;

    preambleEqualizerConfig->activeStart = kActiveStart;
    payloadEqualizerConfig->activeStart = kActiveStart;

    frequencyConfig->mode = "atsc3_frequency_32k";

    basicSliceConfig->slice = kBasicCells;

    basicDemapperConfig->constellation = kSignalingConstellation;
    detailDemapperConfig->constellation = kSignalingConstellation;

    basicLdpcConfig->profile = "atsc3_l1_basic";
    basicLdpcConfig->maxIterations = kSignalingIterations;
    basicLdpcConfig->signalingMode = kSignalingMode;

    detailLdpcConfig->profile = "atsc3_l1_detail";
    detailLdpcConfig->maxIterations = kSignalingIterations;
    detailLdpcConfig->signalingMode = kSignalingMode;

    basicBchConfig->profile = "atsc3_16k";
    detailBchConfig->profile = "atsc3_16k";


    basicConfig->mode = "basic";
    basicConfig->signalingMode = kSignalingMode;

    detailConfig->mode = "detail";
    detailConfig->plp = plp;

    const std::string modulation = notice<std::string>("plpModulation", kDefaultModulation);
    const std::string codeRate = notice<std::string>("plpCodeRate", kDefaultCodeRate);
    const PayloadMode* payloadMode = FindPayloadMode(modulation, codeRate);
    if (payloadMode == nullptr) {
        payloadMode = FindPayloadMode(kDefaultModulation, kDefaultCodeRate);
    }

    timeConfig->mode = "atsc3_time";
    timeConfig->blockLength = kFecCodewordBits / payloadMode->bitsPerCell;

    payloadDemapperConfig->constellation = payloadMode->constellation;

    bitConfig->mode = payloadMode->bitInterleaver;

    payloadLdpcConfig->profile = payloadMode->ldpcProfile;
    payloadLdpcConfig->maxIterations = kPayloadIterations;

    payloadBchConfig->profile = "atsc3_64k";

    constellationSliceConfig->slice = kConstellationCells;

    toDeviceConfig->residency = "shared";
    toDeviceConfig->outputDevice = GetDeviceName(device());

    toHostConfig->residency = "host";
    toHostConfig->outputDevice = GetDeviceName(DeviceType::CPU);

    return Result::SUCCESS;
}

std::string Atsc3ReceiverImpl::unsupportedMode() {
    std::vector<std::string> issues;
    const auto check = [&issues](const bool supported, const std::string& issue) {
        if (!supported) {
            issues.push_back(issue);
        }
    };

    const auto fftSize = moduleReadout<U64>("atsc3_signaling_basic", "fftSize").value_or(kFftSize);
    const auto guardInterval = moduleReadout<U64>("atsc3_signaling_basic", "guardInterval").value_or(kGuardInterval);
    const auto pilotPattern = moduleReadout<std::string>("atsc3_signaling_basic", "pilotPattern").value_or(kPilotPattern);
    const auto payloadSymbols = moduleReadout<U64>("atsc3_signaling_basic", "payloadSymbols").value_or(kPayloadSymbols);
    const auto preambleSymbols =
        moduleReadout<U64>("atsc3_signaling_basic", "preambleSymbols").value_or(kPreambleSymbols);
    const auto subframes = moduleReadout<U64>("atsc3_signaling_basic", "subframes").value_or(1);
    const auto mimo = moduleReadout<bool>("atsc3_signaling_basic", "mimo").value_or(false);
    const auto pilotBoost = moduleReadout<U64>("atsc3_signaling_basic", "pilotBoost").value_or(0);
    const auto peakReduction = moduleReadout<U64>("atsc3_signaling_basic", "peakReduction").value_or(0);
    const auto reducedCarriers = moduleReadout<U64>("atsc3_signaling_basic", "reducedCarriers").value_or(0);
    const auto preambleReducedCarriers =
        moduleReadout<U64>("atsc3_signaling_basic", "preambleReducedCarriers").value_or(0);
    const auto detailMode = moduleReadout<U64>("atsc3_signaling_basic", "detailMode").value_or(kSignalingMode);
    check(fftSize == kFftSize, jst::fmt::format("{}K FFT", fftSize / 1024));
    check(guardInterval == kGuardInterval, jst::fmt::format("GI {}", guardInterval));
    check(pilotPattern == kPilotPattern, pilotPattern);
    check(payloadSymbols == kPayloadSymbols, jst::fmt::format("{} symbols", payloadSymbols));
    check(preambleSymbols == kPreambleSymbols, jst::fmt::format("{} preamble symbols", preambleSymbols));
    check(subframes == 1, jst::fmt::format("{} subframes", subframes));
    check(!mimo, "MIMO");
    check(pilotBoost == 0, jst::fmt::format("pilot boost {}", pilotBoost));
    check(peakReduction == 0, jst::fmt::format("peak reduction {}", peakReduction));
    check(reducedCarriers == 0, jst::fmt::format("carrier reduction {}", reducedCarriers));
    check(preambleReducedCarriers == 0, jst::fmt::format("preamble carrier reduction {}", preambleReducedCarriers));
    check(detailMode == kSignalingMode, jst::fmt::format("L1-Detail mode {}", detailMode));

    const auto interleaved = moduleReadout<bool>("atsc3_signaling_detail", "frequencyInterleaver").value_or(false);
    const auto modulation = moduleReadout<std::string>("atsc3_signaling_detail", "plpModulation").value_or("");
    const auto codeRate = moduleReadout<std::string>("atsc3_signaling_detail", "plpCodeRate").value_or("");
    const auto fecType = moduleReadout<std::string>("atsc3_signaling_detail", "plpFecType").value_or("");
    const auto interleaving = moduleReadout<std::string>("atsc3_signaling_detail", "plpInterleaving").value_or("");
    const auto detailValid = moduleReadout<bool>("atsc3_signaling_detail", "valid").value_or(false);
    const auto boundaryNullCells = moduleReadout<U64>("atsc3_signaling_detail", "boundaryNullCells").value_or(0);
    check(!interleaved, "frequency interleaving");
    check(boundaryNullCells == 0, jst::fmt::format("{} boundary null cells", boundaryNullCells));
    const auto selectedPlp = moduleReadout<U64>("atsc3_signaling_detail", "plp").value_or(0);
    check(!detailValid || !fecType.empty(), jst::fmt::format("no PLP {}", selectedPlp));
    if (!fecType.empty()) {
        check(FindPayloadMode(modulation, codeRate) != nullptr, jst::fmt::format("{} {}", modulation, codeRate));
        check(fecType == kFecType, fecType);
        check(interleaving == kInterleaving, jst::fmt::format("{} interleaving", interleaving));
    }

    return jst::fmt::format("{}", jst::fmt::join(issues, ", "));
}

Parser::Sequence Atsc3ReceiverImpl::plpOptions(const std::string& selected) {
    const auto table = moduleReadout<Parser::Map>("atsc3_signaling_detail", "plpTable").value_or(Parser::Map{});

    std::lock_guard lock(optionsMutex);
    if (cachedSelected == selected && Parser::Equal(std::any(table), std::any(cachedTable))) {
        return cachedOptions;
    }

    std::map<U64, std::string> entries;
    U64 selectedId = 0;
    const char* selectedEnd = selected.data() + selected.size();
    const auto [selectedPtr, selectedEc] = std::from_chars(selected.data(), selectedEnd, selectedId);
    if (selectedEc == std::errc{} && selectedPtr == selectedEnd) {
        entries[selectedId] = jst::fmt::format("PLP {}", selectedId);
    }
    if (table.contains("rows")) {
        for (const auto& row : Parser::Get<std::vector<std::vector<std::string>>>(table, "rows")) {
            U64 id = 0;
            if (row.size() < 3 || std::from_chars(row[0].data(), row[0].data() + row[0].size(), id).ec != std::errc{}) {
                continue;
            }
            const bool serviceList = row.size() > 4 && row[4] == "Yes";
            entries[id] = jst::fmt::format("PLP {} ({} {}{})", id, row[1], row[2], serviceList ? ", service list" : "");
        }
    }

    cachedSelected = selected;
    cachedTable = table;
    cachedOptions = {Parser::Map{{"label", std::string("Auto")}, {"value", std::string("auto")}}};
    for (const auto& [id, label] : entries) {
        cachedOptions.push_back(Parser::Map{{"label", label}, {"value", jst::fmt::format("{}", id)}});
    }
    return cachedOptions;
}

Result Atsc3ReceiverImpl::define() {
    JST_CHECK(defineInterfaceInput("signal", "Signal", "Complex baseband of one ATSC 3.0 channel."));
    JST_CHECK(defineInterfaceOutput("packets", "Packets", "IPv4 datagrams of the selected pipe, each after its length."));
    JST_CHECK(defineInterfaceOutput("constellation", "Constellation", "Equalized cells of the selected pipe."));

    const std::string selectedPlp = candidate()->plp;
    JST_CHECK(defineInterfaceConfig("plp",
                                    "PLP",
                                    "Physical layer pipe to decode: auto for the pipe that carries the service list, "
                                    "or a pipe the frame carries.",
                                    {{"type", "dropdown"}},
                                    [this, selectedPlp]() { return plpOptions(selectedPlp); }));

    if (!inputRate()) {
        JST_CHECK(defineInterfaceConfig("sampleRate",
                                        "Sample Rate",
                                        "Sample rate of an input that carries none.",
                                        {{"type", "float"}, {"unit", "MHz"}, {"scale", 1.0e6f}, {"precision", 3}}));
    }

    JST_CHECK(defineInterfaceMetric("locked",
                                    "Lock",
                                    "Whether each frame lines up with its guard interval, or what the station uses that "
                                    "the receiver cannot decode.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto locked = moduleReadout<bool>("atsc3_frame_sync", "locked");
            if (!locked || !*locked) {
                return std::string("Searching");
            }

            const auto valid = moduleReadout<bool>("atsc3_signaling_basic", "valid");
            const std::string issues = (valid && *valid) ? unsupportedMode() : std::string();
            return issues.empty() ? std::string("Locked") : jst::fmt::format("Unsupported: {}", issues);
        }));

    JST_CHECK(defineInterfaceMetric("plpTable",
                                    "PLPs",
                                    "Physical layer pipes the frame carries.",
                                    {{"type", "table"}},
        [this]() -> std::any {
            return moduleReadout<Parser::Map>("atsc3_signaling_detail", "plpTable").value_or(Parser::Map{});
        }));

    JST_CHECK(defineInterfaceMetric("services",
                                    "Services",
                                    "Services in the service list, with channel, name and protection.",
                                    {{"type", "table"}},
        [this]() -> std::any {
            return moduleReadout<Parser::Map>("atsc3_alp", "serviceTable").value_or(Parser::Map{});
        }));

    return Result::SUCCESS;
}

Result Atsc3ReceiverImpl::create() {
    JST_CHECK(moduleCreate("atsc3_frame_sync", atsc3FrameSyncConfig, {
        {"signal", inputs().at("signal")},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("duplicate_frame", toDeviceConfig, {
        {"buffer", moduleGetOutput({"atsc3_frame_sync", "frame"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("ofdm_sync", ofdmSyncConfig, {
        {"signal", moduleGetOutput({"duplicate_frame", "buffer"})},
    }));

    JST_CHECK(moduleCreate("fft", fftConfig, {
        {"signal", moduleGetOutput({"ofdm_sync", "symbols"})},
    }));

    JST_CHECK(moduleCreate("atsc3_channel_estimator", atsc3ChannelEstimatorConfig, {
        {"spectra", moduleGetOutput({"fft", "signal"})},
    }));

    JST_CHECK(moduleCreate("pilot_equalizer_preamble", preambleEqualizerConfig, {
        {"spectra", moduleGetOutput({"fft", "signal"})},
        {"channel", moduleGetOutput({"atsc3_channel_estimator", "preambleChannel"})},
        {"cellMap", moduleGetOutput({"atsc3_channel_estimator", "preambleCellMap"})},
    }));

    JST_CHECK(moduleCreate("deinterleaver_frequency", frequencyConfig, {
        {"buffer", moduleGetOutput({"pilot_equalizer_preamble", "cells"})},
    }));

    JST_CHECK(moduleCreate("duplicate_preamble", toHostConfig, {
        {"buffer", moduleGetOutput({"deinterleaver_frequency", "buffer"})},
    }));

    JST_CHECK(moduleCreate("slice_basic", basicSliceConfig, {
        {"buffer", moduleGetOutput({"duplicate_preamble", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("soft_demapper_basic", basicDemapperConfig, {
        {"cells", moduleGetOutput({"slice_basic", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("ldpc_decoder_basic", basicLdpcConfig, {
        {"llrs", moduleGetOutput({"soft_demapper_basic", "llrs"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("bch_decoder_basic", basicBchConfig, {
        {"bits", moduleGetOutput({"ldpc_decoder_basic", "bits"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("atsc3_signaling_basic", basicConfig, {
        {"cells", moduleGetOutput({"duplicate_preamble", "buffer"})},
        {"signaling", moduleGetOutput({"bch_decoder_basic", "payload"})},
        {"valid", moduleGetOutput({"bch_decoder_basic", "valid"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("soft_demapper_detail", detailDemapperConfig, {
        {"cells", moduleGetOutput({"atsc3_signaling_basic", "detailCells"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("ldpc_decoder_detail", detailLdpcConfig, {
        {"llrs", moduleGetOutput({"soft_demapper_detail", "llrs"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("bch_decoder_detail", detailBchConfig, {
        {"bits", moduleGetOutput({"ldpc_decoder_detail", "bits"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("atsc3_signaling_detail", detailConfig, {
        {"signaling", moduleGetOutput({"bch_decoder_detail", "payload"})},
        {"valid", moduleGetOutput({"bch_decoder_detail", "valid"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("pilot_equalizer_payload", payloadEqualizerConfig, {
        {"spectra", moduleGetOutput({"fft", "signal"})},
        {"channel", moduleGetOutput({"atsc3_channel_estimator", "payloadChannel"})},
        {"cellMap", moduleGetOutput({"atsc3_channel_estimator", "payloadCellMap"})},
        {"symbolCorrection", moduleGetOutput({"atsc3_channel_estimator", "symbolCorrection"})},
    }));

    JST_CHECK(moduleCreate("duplicate_detail", toDeviceConfig, {
        {"buffer", moduleGetOutput({"atsc3_signaling_detail", "detail"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("atsc3_deframer", atsc3DeframerConfig, {
        {"preambleCells", moduleGetOutput({"deinterleaver_frequency", "buffer"})},
        {"payloadCells", moduleGetOutput({"pilot_equalizer_payload", "cells"})},
        {"detail", moduleGetOutput({"duplicate_detail", "buffer"})},
    }));

    JST_CHECK(moduleCreate("deinterleaver_time", timeConfig, {
        {"buffer", moduleGetOutput({"atsc3_deframer", "cells"})},
    }));

    JST_CHECK(moduleCreate("soft_demapper_payload", payloadDemapperConfig, {
        {"cells", moduleGetOutput({"deinterleaver_time", "buffer"})},
    }));

    JST_CHECK(moduleCreate("deinterleaver_bit", bitConfig, {
        {"buffer", moduleGetOutput({"soft_demapper_payload", "llrs"})},
    }));

    JST_CHECK(moduleCreate("ldpc_decoder_payload", payloadLdpcConfig, {
        {"llrs", moduleGetOutput({"deinterleaver_bit", "buffer"})},
    }));

    JST_CHECK(moduleCreate("bch_decoder_payload", payloadBchConfig, {
        {"bits", moduleGetOutput({"ldpc_decoder_payload", "bits"})},
    }));

    JST_CHECK(moduleCreate("duplicate_payload", toHostConfig, {
        {"buffer", moduleGetOutput({"bch_decoder_payload", "payload"})},
    }));

    JST_CHECK(moduleCreate("duplicate_valid", toHostConfig, {
        {"buffer", moduleGetOutput({"bch_decoder_payload", "valid"})},
    }));

    JST_CHECK(moduleCreate("atsc3_alp", atsc3AlpConfig, {
        {"payload", moduleGetOutput({"duplicate_payload", "buffer"})},
        {"valid", moduleGetOutput({"duplicate_valid", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("slice_constellation", constellationSliceConfig, {
        {"buffer", moduleGetOutput({"atsc3_deframer", "cells"})},
    }, device(), RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("duplicate_constellation", toHostConfig, {
        {"buffer", moduleGetOutput({"slice_constellation", "buffer"})},
    }));

    JST_CHECK(moduleExposeOutput("packets", {"atsc3_alp", "packets"}));
    JST_CHECK(moduleExposeOutput("constellation", {"duplicate_constellation", "buffer"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(Atsc3ReceiverImpl,
                   {"atsc3_frame_sync", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"duplicate", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"ofdm_sync"},
                   {"fft"},
                   {"atsc3_channel_estimator"},
                   {"pilot_equalizer"},
                   {"deinterleaver"},
                   {"duplicate"},
                   {"slice", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"slice", false, DeviceType::None, RuntimeType::NATIVE, "generic"},
                   {"soft_demapper", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"ldpc_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"bch_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"atsc3_signaling", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"atsc3_deframer"},
                   {"soft_demapper"},
                   {"ldpc_decoder"},
                   {"bch_decoder"},
                   {"atsc3_alp", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});

}  // namespace Jetstream::Blocks
