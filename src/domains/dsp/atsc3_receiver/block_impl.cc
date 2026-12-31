#include <jetstream/domains/dsp/atsc3_receiver/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/duplicate/module.hh>
#include <jetstream/domains/core/slice/module.hh>
#include <jetstream/domains/dsp/atsc3_alp/module.hh>
#include <jetstream/domains/dsp/atsc3_channel_estimator/module.hh>
#include <jetstream/domains/dsp/atsc3_deframer/module.hh>
#include <jetstream/domains/dsp/atsc3_frame_sync/module.hh>
#include <jetstream/domains/dsp/atsc3_ldm/module.hh>
#include <jetstream/domains/dsp/atsc3_signaling/module.hh>
#include <jetstream/domains/dsp/bch_decoder/module.hh>
#include <jetstream/domains/dsp/deinterleaver/module.hh>
#include <jetstream/domains/dsp/fft/module.hh>
#include <jetstream/domains/dsp/iq_balance/module.hh>
#include <jetstream/domains/dsp/ldpc_decoder/module.hh>
#include <jetstream/domains/dsp/ofdm_sync/module.hh>
#include <jetstream/domains/dsp/pilot_equalizer/module.hh>
#include <jetstream/domains/dsp/soft_demapper/module.hh>
#include <jetstream/memory/attributes.hh>

#include <algorithm>
#include <array>
#include <charconv>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream::Blocks {

namespace {

constexpr U64 kDefaultFftSize = 32768;
constexpr U64 kDefaultGuardInterval = 1024;
constexpr U64 kPreambleSymbols = 1;
constexpr U64 kDefaultPayloadSymbols = 49;
constexpr const char* kDefaultPilotPattern = "SP12_2";
constexpr U64 kMaximumFrameSamples = 4194304;
constexpr U64 kDefaultSignalingMode = 1;
constexpr U64 kMaximumSupportedSignalingMode = 3;
constexpr U64 kMaximumPilotBoost = 4;
constexpr U64 kMaximumReducedCarriers = 4;
constexpr std::array<U64, kMaximumSupportedSignalingMode> kBasicCellsByMode = {3820, 934, 484};
constexpr std::array<U64, kMaximumSupportedSignalingMode> kDetailBitsByMode = {2352, 3072, 6312};
constexpr std::array<const char*, 8> kSupportedPilotPatterns = {
    "SP3_2", "SP4_2", "SP6_2", "SP8_2", "SP12_2", "SP16_2", "SP24_2", "SP32_2",
};
constexpr const char* kConstellationCells = "[0:4096]";
constexpr const char* kLdmConstellationCells = "[0, 0:4096]";
constexpr U64 kMaximumSupportedLdmLayer = 1;
constexpr U64 kMaximumLdmInjectionLevel = 30;
constexpr U64 kSignalingIterations = 80;
constexpr U64 kPayloadIterations = 50;
constexpr U64 kFecCodewordBits = 64800;
constexpr const char* kSignalingConstellation = "atsc3_qpsk";
constexpr const char* kDefaultModulation = "256-QAM";
constexpr const char* kDefaultCodeRate = "10/15";
constexpr const char* kFecType = "BCH 64K";
constexpr const char* kInterleaving = "CTI";

struct FftMode {
    U64 fftSize;
    U64 activeCarriers;
    const char* frequencyMode;
    U64 defaultPreamblePilotSpacing;
    std::array<U64, 7> preamblePilotSpacings;
};

constexpr std::array<FftMode, 3> kFftModes = {{
    {8192, 6913, "atsc3_frequency_8k", 8, {3, 4, 6, 8, 16}},
    {16384, 13825, "atsc3_frequency_16k", 12, {3, 4, 6, 8, 12, 16, 32}},
    {32768, 27649, "atsc3_frequency_32k", 12, {3, 6, 8, 12, 16, 24, 32}},
}};

const FftMode* FindFftMode(const U64 fftSize) {
    for (const auto& entry : kFftModes) {
        if (fftSize == entry.fftSize) {
            return &entry;
        }
    }

    return nullptr;
}

bool IsSupportedPreambleSpacing(const FftMode& mode, const U64 spacing) {
    for (const U64 entry : mode.preamblePilotSpacings) {
        if (spacing > 0 && spacing == entry) {
            return true;
        }
    }

    return false;
}

bool IsSupportedPilotPattern(const std::string& pattern) {
    for (const char* entry : kSupportedPilotPatterns) {
        if (pattern == entry) {
            return true;
        }
    }

    return false;
}

U64 FrameSamples(const U64 payloadSymbols, const U64 fftSize, const U64 guardInterval) {
    return (kPreambleSymbols + payloadSymbols) * (fftSize + guardInterval);
}

struct PayloadMode {
    const char* modulation;
    const char* codeRate;
    const char* constellation;
    const char* ldpcProfile;
    const char* bitInterleaver;
    U64 bitsPerCell;
};

constexpr std::array<PayloadMode, 15> kPayloadModes = {{
    {"QPSK", "4/15", "atsc3_qpsk", "atsc3_64k_4_15", "atsc3_bit_64k_4_15_qpsk", 2},
    {"QPSK", "10/15", "atsc3_qpsk", "atsc3_64k_10_15", "atsc3_bit_64k_10_15_qpsk", 2},
    {"16-QAM", "10/15", "16nuc_10_15", "atsc3_64k_10_15", "atsc3_bit_64k_10_15_16qam", 4},
    {"64-QAM", "6/15", "64nuc_6_15", "atsc3_64k_6_15", "atsc3_bit_64k_6_15_64qam", 6},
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

bool IsSupportedCoreConstellation(const std::string& constellation) {
    return constellation == "atsc3_qpsk" || constellation == "16nuc_10_15";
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
    Result configurePayloadSymbols(const Tensor& cellMap);
    Parser::Sequence plpOptions(const std::string& selected);

    std::mutex optionsMutex;
    std::optional<std::string> cachedSelected;
    Parser::Map cachedTable;
    Parser::Sequence cachedOptions;

    bool ldmActive = false;
    bool payloadReordered = false;
    U64 boundaryCells = 0;

    std::shared_ptr<Modules::Atsc3FrameSync> atsc3FrameSyncConfig = std::make_shared<Modules::Atsc3FrameSync>();
    std::shared_ptr<Modules::IqBalance> iqBalanceConfig = std::make_shared<Modules::IqBalance>();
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
    std::shared_ptr<Modules::Deinterleaver> payloadFrequencyConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::Atsc3Deframer> atsc3DeframerConfig = std::make_shared<Modules::Atsc3Deframer>();
    std::shared_ptr<Modules::Deinterleaver> timeConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::SoftDemapper> coreDemapperConfig = std::make_shared<Modules::SoftDemapper>();
    std::shared_ptr<Modules::Deinterleaver> coreBitConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::LdpcDecoder> coreLdpcConfig = std::make_shared<Modules::LdpcDecoder>();
    std::shared_ptr<Modules::Deinterleaver> coreBitEncodeConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::BchDecoder> coreBchConfig = std::make_shared<Modules::BchDecoder>();
    std::shared_ptr<Modules::Atsc3Ldm> atsc3LdmConfig = std::make_shared<Modules::Atsc3Ldm>();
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
    const FftMode* fftMode = FindFftMode(notice<U64>("preambleFftSize", kDefaultFftSize));
    if (fftMode == nullptr) {
        fftMode = FindFftMode(kDefaultFftSize);
    }
    const U64 fftSize = fftMode->fftSize;

    const U64 detectedGuard = notice<U64>("preambleGuardInterval", kDefaultGuardInterval);
    const U64 guardInterval = (detectedGuard > 0 && detectedGuard < fftSize) ? detectedGuard : kDefaultGuardInterval;

    const U64 defaultSpacing = fftMode->defaultPreamblePilotSpacing;
    const U64 detectedSpacing = notice<U64>("preamblePilotSpacing", defaultSpacing);
    const U64 preamblePilotSpacing = IsSupportedPreambleSpacing(*fftMode, detectedSpacing)
        ? detectedSpacing
        : defaultSpacing;

    const U64 detectedPayloadSymbols = notice<U64>("payloadSymbols", kDefaultPayloadSymbols);
    const bool usablePayload = detectedPayloadSymbols > 0 &&
                               FrameSamples(detectedPayloadSymbols, fftSize, guardInterval) <= kMaximumFrameSamples;
    const U64 payloadSymbols = usablePayload ? detectedPayloadSymbols : kDefaultPayloadSymbols;

    const std::string detectedPattern = notice<std::string>("pilotPattern", kDefaultPilotPattern);
    const std::string pilotPattern = IsSupportedPilotPattern(detectedPattern)
        ? detectedPattern
        : std::string(kDefaultPilotPattern);

    const U64 detectedPilotBoost = notice<U64>("pilotBoost", 0);
    const U64 pilotBoost = (detectedPilotBoost <= kMaximumPilotBoost) ? detectedPilotBoost : 0;

    const U64 detectedReducedCarriers = notice<U64>("reducedCarriers", 0);
    const U64 reducedCarriers = (detectedReducedCarriers <= kMaximumReducedCarriers) ? detectedReducedCarriers : 0;

    const U64 detectedPreambleReduced = notice<U64>("preambleReducedCarriers", 0);
    const U64 preambleReducedCarriers = (detectedPreambleReduced <= kMaximumReducedCarriers)
        ? detectedPreambleReduced
        : 0;

    const bool boundaryFirst = notice<bool>("boundaryFirst", true);
    const bool boundaryLast = notice<bool>("boundaryLast", true);

    const U64 detectedBasicMode = notice<U64>("l1BasicMode", kDefaultSignalingMode);
    const U64 basicMode = (detectedBasicMode >= 1 && detectedBasicMode <= kMaximumSupportedSignalingMode)
        ? detectedBasicMode
        : kDefaultSignalingMode;

    const U64 detectedDetailMode = notice<U64>("detailMode", kDefaultSignalingMode);
    const U64 detailMode = (detectedDetailMode >= 1 && detectedDetailMode <= kMaximumSupportedSignalingMode)
        ? detectedDetailMode
        : kDefaultSignalingMode;

    atsc3FrameSyncConfig->sampleRate = inputRate().value_or(sampleRate);
    atsc3FrameSyncConfig->fftSize = fftSize;
    atsc3FrameSyncConfig->guardInterval = guardInterval;
    atsc3FrameSyncConfig->preambleSymbols = kPreambleSymbols;
    atsc3FrameSyncConfig->payloadSymbols = payloadSymbols;

    ofdmSyncConfig->fftSize = fftSize;
    ofdmSyncConfig->guardInterval = guardInterval;
    ofdmSyncConfig->symbolCount = kPreambleSymbols + payloadSymbols;

    atsc3ChannelEstimatorConfig->fftSize = fftSize;
    atsc3ChannelEstimatorConfig->guardInterval = guardInterval;
    atsc3ChannelEstimatorConfig->preambleSymbols = kPreambleSymbols;
    atsc3ChannelEstimatorConfig->preamblePilotSpacing = preamblePilotSpacing;
    atsc3ChannelEstimatorConfig->preambleReducedCarriers = preambleReducedCarriers;
    atsc3ChannelEstimatorConfig->payloadSymbols = payloadSymbols;
    atsc3ChannelEstimatorConfig->pilotPattern = pilotPattern;
    atsc3ChannelEstimatorConfig->pilotBoost = pilotBoost;
    atsc3ChannelEstimatorConfig->reducedCarriers = reducedCarriers;
    atsc3ChannelEstimatorConfig->boundaryFirst = boundaryFirst;
    atsc3ChannelEstimatorConfig->boundaryLast = boundaryLast;

    const U64 activeStart = (fftSize - fftMode->activeCarriers + 1) / 2;
    preambleEqualizerConfig->activeStart = activeStart;
    payloadEqualizerConfig->activeStart = activeStart;

    frequencyConfig->mode = fftMode->frequencyMode;

    payloadFrequencyConfig->mode = notice<bool>("frequencyInterleaver", false) ? fftMode->frequencyMode : "passthrough";
    payloadFrequencyConfig->firstSymbol = kPreambleSymbols;

    basicSliceConfig->slice = jst::fmt::format("[0:{}]", kBasicCellsByMode[basicMode - 1]);

    basicDemapperConfig->constellation = kSignalingConstellation;
    detailDemapperConfig->constellation = kSignalingConstellation;

    basicLdpcConfig->profile = "atsc3_l1_basic";
    basicLdpcConfig->maxIterations = kSignalingIterations;
    basicLdpcConfig->signalingMode = basicMode;

    detailLdpcConfig->profile = "atsc3_l1_detail";
    detailLdpcConfig->maxIterations = kSignalingIterations;
    detailLdpcConfig->signalingMode = detailMode;

    basicBchConfig->profile = "atsc3_16k";
    detailBchConfig->profile = "atsc3_16k";

    basicConfig->mode = "basic";
    basicConfig->signalingMode = basicMode;

    detailConfig->mode = "detail";
    detailConfig->plp = plp;

    const std::string modulation = notice<std::string>("plpModulation", kDefaultModulation);
    const std::string codeRate = notice<std::string>("plpCodeRate", kDefaultCodeRate);
    const PayloadMode* payloadMode = FindPayloadMode(modulation, codeRate);
    if (payloadMode == nullptr) {
        payloadMode = FindPayloadMode(kDefaultModulation, kDefaultCodeRate);
    }

    const U64 plpLayer = notice<U64>("plpLayer", 0);
    const std::string coreModulation = notice<std::string>("corePlpModulation", "");
    const std::string coreCodeRate = notice<std::string>("corePlpCodeRate", "");
    const std::string coreFecType = notice<std::string>("corePlpFecType", "");
    const PayloadMode* coreMode = FindPayloadMode(coreModulation, coreCodeRate);
    ldmActive = plpLayer == 1 && notice<bool>("fillsCorePlp", false) && coreMode != nullptr && coreFecType == kFecType &&
                IsSupportedCoreConstellation(coreMode->constellation);

    atsc3DeframerConfig->layered = ldmActive;

    timeConfig->mode = "atsc3_time";
    timeConfig->blockLength = kFecCodewordBits / (ldmActive ? coreMode->bitsPerCell : payloadMode->bitsPerCell);

    if (ldmActive) {
        coreDemapperConfig->constellation = coreMode->constellation;

        coreBitConfig->mode = coreMode->bitInterleaver;
        coreBitConfig->inverse = false;

        coreLdpcConfig->profile = coreMode->ldpcProfile;
        coreLdpcConfig->maxIterations = kPayloadIterations;
        coreLdpcConfig->outputCodeword = true;

        coreBitEncodeConfig->mode = coreMode->bitInterleaver;
        coreBitEncodeConfig->inverse = true;

        coreBchConfig->profile = "atsc3_64k";

        atsc3LdmConfig->coreConstellation = coreMode->constellation;
        atsc3LdmConfig->enhancedBlockLength = kFecCodewordBits / payloadMode->bitsPerCell;
    }

    payloadDemapperConfig->constellation = payloadMode->constellation;

    bitConfig->mode = payloadMode->bitInterleaver;
    bitConfig->inverse = false;

    payloadLdpcConfig->profile = payloadMode->ldpcProfile;
    payloadLdpcConfig->maxIterations = kPayloadIterations;
    payloadLdpcConfig->outputCodeword = false;

    payloadBchConfig->profile = "atsc3_64k";

    constellationSliceConfig->slice = ldmActive ? kLdmConstellationCells : kConstellationCells;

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

    const auto preambleFftSize = moduleReadout<U64>("atsc3_frame_sync", "preambleFftSize").value_or(kDefaultFftSize);
    const auto preambleGuardInterval =
        moduleReadout<U64>("atsc3_frame_sync", "preambleGuardInterval").value_or(kDefaultGuardInterval);
    const auto l1BasicMode = moduleReadout<U64>("atsc3_frame_sync", "l1BasicMode").value_or(kDefaultSignalingMode);
    check(preambleFftSize == 0 || FindFftMode(preambleFftSize) != nullptr,
          jst::fmt::format("{}K preamble FFT", preambleFftSize / 1024));
    check(preambleFftSize == 0 || (l1BasicMode >= 1 && l1BasicMode <= kMaximumSupportedSignalingMode),
          jst::fmt::format("L1-Basic mode {}", l1BasicMode));
    if (!moduleReadout<bool>("atsc3_signaling_basic", "valid").value_or(false)) {
        return jst::fmt::format("{}", jst::fmt::join(issues, ", "));
    }

    const auto fftSize = moduleReadout<U64>("atsc3_signaling_basic", "fftSize").value_or(preambleFftSize);
    const auto guardInterval =
        moduleReadout<U64>("atsc3_signaling_basic", "guardInterval").value_or(preambleGuardInterval);
    const auto pilotPattern =
        moduleReadout<std::string>("atsc3_signaling_basic", "pilotPattern").value_or(kDefaultPilotPattern);
    const auto payloadSymbols =
        moduleReadout<U64>("atsc3_signaling_basic", "payloadSymbols").value_or(kDefaultPayloadSymbols);
    const auto preambleSymbols =
        moduleReadout<U64>("atsc3_signaling_basic", "preambleSymbols").value_or(kPreambleSymbols);
    const auto subframes = moduleReadout<U64>("atsc3_signaling_basic", "subframes").value_or(1);
    const auto mimo = moduleReadout<bool>("atsc3_signaling_basic", "mimo").value_or(false);
    const auto pilotBoost = moduleReadout<U64>("atsc3_signaling_basic", "pilotBoost").value_or(0);
    const auto peakReduction = moduleReadout<U64>("atsc3_signaling_basic", "peakReduction").value_or(0);
    const auto reducedCarriers = moduleReadout<U64>("atsc3_signaling_basic", "reducedCarriers").value_or(0);
    const auto preambleReducedCarriers =
        moduleReadout<U64>("atsc3_signaling_basic", "preambleReducedCarriers").value_or(0);
    const auto detailMode = moduleReadout<U64>("atsc3_signaling_basic", "detailMode").value_or(kDefaultSignalingMode);
    check(FindFftMode(fftSize) != nullptr && (preambleFftSize == 0 || fftSize == preambleFftSize),
          jst::fmt::format("{}K FFT", fftSize / 1024));
    check(guardInterval > 0 && guardInterval < fftSize &&
              (preambleGuardInterval == 0 || guardInterval == preambleGuardInterval),
          jst::fmt::format("GI {}", guardInterval));
    check(IsSupportedPilotPattern(pilotPattern), pilotPattern);
    check(payloadSymbols > 0, jst::fmt::format("{} symbols", payloadSymbols));
    const U64 frameSamples = FrameSamples(payloadSymbols, fftSize, guardInterval);
    check(frameSamples <= kMaximumFrameSamples, jst::fmt::format("frames of {} samples", frameSamples));
    check(preambleSymbols == kPreambleSymbols, jst::fmt::format("{} preamble symbols", preambleSymbols));
    check(subframes == 1, jst::fmt::format("{} subframes", subframes));
    check(!mimo, "MIMO");
    check(pilotBoost <= kMaximumPilotBoost, jst::fmt::format("pilot boost {}", pilotBoost));
    check(peakReduction == 0, jst::fmt::format("peak reduction {}", peakReduction));
    check(reducedCarriers <= kMaximumReducedCarriers, jst::fmt::format("carrier reduction {}", reducedCarriers));
    check(preambleReducedCarriers <= kMaximumReducedCarriers,
          jst::fmt::format("preamble carrier reduction {}", preambleReducedCarriers));
    check(detailMode >= 1 && detailMode <= kMaximumSupportedSignalingMode,
          jst::fmt::format("L1-Detail mode {}", detailMode));
    const auto detailBytes = moduleReadout<U64>("atsc3_signaling_basic", "detailBytes").value_or(0);
    check(detailMode < 1 || detailMode > kMaximumSupportedSignalingMode ||
              detailBytes * 8 <= kDetailBitsByMode[detailMode - 1],
          jst::fmt::format("segmented L1-Detail of {} bytes", detailBytes));

    const auto modulation = moduleReadout<std::string>("atsc3_signaling_detail", "plpModulation").value_or("");
    const auto codeRate = moduleReadout<std::string>("atsc3_signaling_detail", "plpCodeRate").value_or("");
    const auto fecType = moduleReadout<std::string>("atsc3_signaling_detail", "plpFecType").value_or("");
    const auto interleaving = moduleReadout<std::string>("atsc3_signaling_detail", "plpInterleaving").value_or("");
    const auto layer = moduleReadout<U64>("atsc3_signaling_detail", "plpLayer").value_or(0);
    const auto injectionLevel = moduleReadout<U64>("atsc3_signaling_detail", "plpLdmInjectionLevel").value_or(0);
    const auto coreModulation = moduleReadout<std::string>("atsc3_signaling_detail", "corePlpModulation").value_or("");
    const auto coreCodeRate = moduleReadout<std::string>("atsc3_signaling_detail", "corePlpCodeRate").value_or("");
    const auto coreFecType = moduleReadout<std::string>("atsc3_signaling_detail", "corePlpFecType").value_or("");
    const auto detailValid = moduleReadout<bool>("atsc3_signaling_detail", "valid").value_or(false);
    const auto boundaryNullCells = moduleReadout<U64>("atsc3_signaling_detail", "boundaryNullCells").value_or(0);
    const auto fillsCorePlp = moduleReadout<bool>("atsc3_signaling_detail", "fillsCorePlp").value_or(false);
    check(!detailValid || boundaryNullCells < boundaryCells,
          jst::fmt::format("{} boundary null cells", boundaryNullCells));
    const auto selectedPlp = moduleReadout<U64>("atsc3_signaling_detail", "plp").value_or(0);
    check(!detailValid || !fecType.empty(), jst::fmt::format("no PLP {}", selectedPlp));
    if (!fecType.empty()) {
        check(layer <= kMaximumSupportedLdmLayer, jst::fmt::format("LDM layer {}", layer));
        check(FindPayloadMode(modulation, codeRate) != nullptr, jst::fmt::format("{} {}", modulation, codeRate));
        check(fecType == kFecType, fecType);
        check(interleaving == kInterleaving, jst::fmt::format("{} interleaving", interleaving));
        if (layer == 1) {
            check(fillsCorePlp, "LDM pipe that does not match one core pipe");
            check(injectionLevel <= kMaximumLdmInjectionLevel, jst::fmt::format("LDM injection {}", injectionLevel));
            const PayloadMode* coreMode = FindPayloadMode(coreModulation, coreCodeRate);
            check(!fillsCorePlp || (coreMode != nullptr && IsSupportedCoreConstellation(coreMode->constellation)),
                  jst::fmt::format("core {} {}", coreModulation, coreCodeRate));
            check(!fillsCorePlp || coreFecType == kFecType, jst::fmt::format("core {}", coreFecType));
        }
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
    JST_CHECK(defineInterfaceOutput("packets", "Packets", "IPv4 datagrams of the selected pipe and its LDM core, each after its length."));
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
            if (moduleReadout<bool>("atsc3_frame_sync", "reservedPreamble").value_or(false)) {
                return std::string("Unsupported: reserved bootstrap structure");
            }

            const auto locked = moduleReadout<bool>("atsc3_frame_sync", "locked");
            if (!locked || !*locked) {
                return std::string("Searching");
            }

            const std::string issues = unsupportedMode();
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

Result Atsc3ReceiverImpl::configurePayloadSymbols(const Tensor& cellMap) {
    std::optional<std::vector<U64>> symbolCells;
    JST_CHECK(ReadAttribute(cellMap, "symbolCells", symbolCells));
    if (!symbolCells || symbolCells->empty()) {
        JST_ERROR("[BLOCK_ATSC3_RECEIVER] Channel estimator reports no payload symbols.");
        return Result::ERROR;
    }

    boundaryCells = std::min(symbolCells->front(), symbolCells->back());
    const U64 detectedNullCells = notice<U64>("boundaryNullCells", 0);
    const U64 boundaryNullCells = (detectedNullCells < boundaryCells) ? detectedNullCells : 0;

    payloadFrequencyConfig->symbolCells = *symbolCells;
    payloadFrequencyConfig->symbolNullCells.assign(symbolCells->size(), 0);
    if (atsc3ChannelEstimatorConfig->boundaryFirst) {
        payloadFrequencyConfig->symbolNullCells.front() = boundaryNullCells;
    }
    if (atsc3ChannelEstimatorConfig->boundaryLast) {
        payloadFrequencyConfig->symbolNullCells.back() = boundaryNullCells;
    }
    payloadReordered = payloadFrequencyConfig->mode != "passthrough" || boundaryNullCells > 0;

    return Result::SUCCESS;
}

Result Atsc3ReceiverImpl::create() {
    JST_CHECK(moduleCreate("atsc3_frame_sync", atsc3FrameSyncConfig, {
        {"signal", inputs().at("signal")},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("duplicate_frame", toDeviceConfig, {
        {"buffer", moduleGetOutput({"atsc3_frame_sync", "frame"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("iq_balance", iqBalanceConfig, {
        {"signal", moduleGetOutput({"duplicate_frame", "buffer"})},
    }));

    JST_CHECK(moduleCreate("ofdm_sync", ofdmSyncConfig, {
        {"signal", moduleGetOutput({"iq_balance", "signal"})},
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

    JST_CHECK(moduleCreate("deinterleaver_frequency_reliability", frequencyConfig, {
        {"buffer", moduleGetOutput({"pilot_equalizer_preamble", "reliability"})},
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

    JST_CHECK(configurePayloadSymbols(moduleGetOutput({"atsc3_channel_estimator", "payloadCellMap"}).tensor));

    TensorLink frameCells = moduleGetOutput({"pilot_equalizer_payload", "cells"});
    TensorLink frameReliability = moduleGetOutput({"pilot_equalizer_payload", "reliability"});
    if (payloadReordered) {
        JST_CHECK(moduleCreate("deinterleaver_frequency_payload", payloadFrequencyConfig, {
            {"buffer", frameCells},
        }));

        JST_CHECK(moduleCreate("deinterleaver_frequency_payload_reliability", payloadFrequencyConfig, {
            {"buffer", frameReliability},
        }));

        frameCells = moduleGetOutput({"deinterleaver_frequency_payload", "buffer"});
        frameReliability = moduleGetOutput({"deinterleaver_frequency_payload_reliability", "buffer"});
    }

    JST_CHECK(moduleCreate("duplicate_detail", toDeviceConfig, {
        {"buffer", moduleGetOutput({"atsc3_signaling_detail", "detail"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("atsc3_deframer", atsc3DeframerConfig, {
        {"preambleCells", moduleGetOutput({"deinterleaver_frequency", "buffer"})},
        {"payloadCells", frameCells},
        {"preambleReliability", moduleGetOutput({"deinterleaver_frequency_reliability", "buffer"})},
        {"payloadReliability", frameReliability},
        {"detail", moduleGetOutput({"duplicate_detail", "buffer"})},
    }));

    JST_CHECK(moduleCreate("deinterleaver_time", timeConfig, {
        {"buffer", moduleGetOutput({"atsc3_deframer", "cells"})},
    }));

    JST_CHECK(moduleCreate("deinterleaver_time_reliability", timeConfig, {
        {"buffer", moduleGetOutput({"atsc3_deframer", "reliability"})},
    }));

    TensorLink payloadCells = moduleGetOutput({"deinterleaver_time", "buffer"});
    TensorLink payloadReliability = moduleGetOutput({"deinterleaver_time_reliability", "buffer"});
    TensorLink constellationSource = moduleGetOutput({"atsc3_deframer", "cells"});
    if (ldmActive) {
        JST_CHECK(moduleCreate("soft_demapper_core", coreDemapperConfig, {
            {"cells", moduleGetOutput({"deinterleaver_time", "buffer"})},
            {"reliability", moduleGetOutput({"deinterleaver_time_reliability", "buffer"})},
        }));

        JST_CHECK(moduleCreate("deinterleaver_bit_core", coreBitConfig, {
            {"buffer", moduleGetOutput({"soft_demapper_core", "llrs"})},
        }));

        JST_CHECK(moduleCreate("ldpc_decoder_core", coreLdpcConfig, {
            {"llrs", moduleGetOutput({"deinterleaver_bit_core", "buffer"})},
        }));

        JST_CHECK(moduleCreate("bch_decoder_core", coreBchConfig, {
            {"bits", moduleGetOutput({"ldpc_decoder_core", "bits"})},
        }));

        JST_CHECK(moduleCreate("duplicate_core_payload", toHostConfig, {
            {"buffer", moduleGetOutput({"bch_decoder_core", "payload"})},
        }));

        JST_CHECK(moduleCreate("duplicate_core_valid", toHostConfig, {
            {"buffer", moduleGetOutput({"bch_decoder_core", "valid"})},
        }));

        JST_CHECK(moduleCreate("deinterleaver_bit_core_encode", coreBitEncodeConfig, {
            {"buffer", moduleGetOutput({"ldpc_decoder_core", "codeword"})},
        }));

        JST_CHECK(moduleCreate("atsc3_ldm", atsc3LdmConfig, {
            {"cells", moduleGetOutput({"deinterleaver_time", "buffer"})},
            {"coreBits", moduleGetOutput({"deinterleaver_bit_core_encode", "buffer"})},
            {"reliability", moduleGetOutput({"deinterleaver_time_reliability", "buffer"})},
        }));

        payloadCells = moduleGetOutput({"atsc3_ldm", "cells"});
        payloadReliability = moduleGetOutput({"atsc3_ldm", "reliability"});
        constellationSource = payloadCells;
    }

    JST_CHECK(moduleCreate("soft_demapper_payload", payloadDemapperConfig, {
        {"cells", payloadCells},
        {"reliability", payloadReliability},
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

    TensorMap alpInputs = {
        {"payload", moduleGetOutput({"duplicate_payload", "buffer"})},
        {"valid", moduleGetOutput({"duplicate_valid", "buffer"})},
    };
    if (ldmActive) {
        alpInputs["corePayload"] = moduleGetOutput({"duplicate_core_payload", "buffer"});
        alpInputs["coreValid"] = moduleGetOutput({"duplicate_core_valid", "buffer"});
    }
    JST_CHECK(moduleCreate("atsc3_alp", atsc3AlpConfig, alpInputs, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("slice_constellation", constellationSliceConfig, {
        {"buffer", constellationSource},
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
                   {"iq_balance"},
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
                   {"atsc3_ldm", true},
                   {"soft_demapper"},
                   {"ldpc_decoder"},
                   {"bch_decoder"},
                   {"atsc3_alp", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});

}  // namespace Jetstream::Blocks
