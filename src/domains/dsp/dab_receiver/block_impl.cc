#include <jetstream/domains/dsp/dab_receiver/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/duplicate/module.hh>
#include <jetstream/domains/core/reshape/module.hh>
#include <jetstream/domains/core/slice/module.hh>
#include <jetstream/domains/dsp/dab_demod/module.hh>
#include <jetstream/domains/dsp/dab_frame_sync/module.hh>
#include <jetstream/domains/dsp/dab_multiplex/module.hh>
#include <jetstream/domains/dsp/deinterleaver/module.hh>
#include <jetstream/domains/dsp/fft/module.hh>
#include <jetstream/domains/dsp/ofdm_sync/module.hh>
#include <jetstream/domains/dsp/soft_demapper/module.hh>
#include <jetstream/domains/dsp/viterbi_decoder/module.hh>

#include <algorithm>

namespace Jetstream::Blocks {

namespace {

constexpr U64 kFftSize = 2048;
constexpr U64 kGuardInterval = 504;
constexpr U64 kSymbols = 76;
constexpr const char* kFicRows = "[0:3]";
constexpr const char* kFicBlocks = "[4, 2304]";
constexpr const char* kMscRows = "[3:75]";
constexpr const char* kConstellationRows = "[3:6]";

}  // namespace

struct DabReceiverImpl : public Block::Impl, public DynamicConfig<Blocks::DabReceiver> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::DabFrameSync> dabFrameSyncConfig = std::make_shared<Modules::DabFrameSync>();
    std::shared_ptr<Modules::Duplicate> toDeviceConfig = std::make_shared<Modules::Duplicate>();
    std::shared_ptr<Modules::OfdmSync> ofdmSyncConfig = std::make_shared<Modules::OfdmSync>();
    std::shared_ptr<Modules::Fft> fftConfig = std::make_shared<Modules::Fft>();
    std::shared_ptr<Modules::DabDemod> dabDemodConfig = std::make_shared<Modules::DabDemod>();
    std::shared_ptr<Modules::Deinterleaver> frequencyConfig = std::make_shared<Modules::Deinterleaver>();
    std::shared_ptr<Modules::SoftDemapper> softDemapperConfig = std::make_shared<Modules::SoftDemapper>();
    std::shared_ptr<Modules::Duplicate> llrsToHostConfig = std::make_shared<Modules::Duplicate>();
    std::shared_ptr<Modules::Duplicate> symbolsToHostConfig = std::make_shared<Modules::Duplicate>();
    std::shared_ptr<Modules::Slice> ficSliceConfig = std::make_shared<Modules::Slice>();
    std::shared_ptr<Modules::Reshape> ficReshapeConfig = std::make_shared<Modules::Reshape>();
    std::shared_ptr<Modules::ViterbiDecoder> viterbiDecoderConfig = std::make_shared<Modules::ViterbiDecoder>();
    std::shared_ptr<Modules::Slice> mscSliceConfig = std::make_shared<Modules::Slice>();
    std::shared_ptr<Modules::DabMultiplex> dabMultiplexConfig = std::make_shared<Modules::DabMultiplex>();
    std::shared_ptr<Modules::Slice> constellationSliceConfig = std::make_shared<Modules::Slice>();
};

Result DabReceiverImpl::configure() {
    toDeviceConfig->residency = "shared";
    toDeviceConfig->outputDevice = GetDeviceName(device());

    ofdmSyncConfig->fftSize = kFftSize;
    ofdmSyncConfig->guardInterval = kGuardInterval;
    ofdmSyncConfig->symbolCount = kSymbols;

    frequencyConfig->mode = "dab_mode1_freq";

    softDemapperConfig->constellation = "dab_qpsk";

    llrsToHostConfig->residency = "host";
    llrsToHostConfig->outputDevice = GetDeviceName(DeviceType::CPU);
    symbolsToHostConfig->residency = "host";
    symbolsToHostConfig->outputDevice = GetDeviceName(DeviceType::CPU);

    ficSliceConfig->slice = kFicRows;
    ficReshapeConfig->shape = kFicBlocks;

    viterbiDecoderConfig->mode = "dab_r1_4";
    viterbiDecoderConfig->puncturing = "dab_fic";

    mscSliceConfig->slice = kMscRows;
    constellationSliceConfig->slice = kConstellationRows;

    return Result::SUCCESS;
}

Result DabReceiverImpl::define() {
    JST_CHECK(defineInterfaceInput("signal", "Signal", "Complex baseband of one DAB ensemble at 2.048 MS/s."));
    JST_CHECK(defineInterfaceOutput("multiplex", "Multiplex", "Main service channel bits with the service list."));
    JST_CHECK(defineInterfaceOutput("constellation", "Constellation", "Carrier phase changes of three main service channel symbols."));

    JST_CHECK(defineInterfaceMetric("locked",
                                    "Lock",
                                    "Whether frames are being found.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto locked = moduleReadout<bool>("dab_frame_sync", "locked");
            return std::string((locked && *locked) ? "Locked" : "Searching");
        }));

    JST_CHECK(defineInterfaceMetric("carrierOffset",
                                    "Carrier Offset",
                                    "Frequency error of the tuner against the ensemble.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto locked = moduleReadout<bool>("dab_frame_sync", "locked");
            const auto carrierOffset = moduleReadout<F32>("dab_frame_sync", "carrierOffset");
            if (!locked || !*locked || !carrierOffset) {
                return std::string("N/A");
            }

            return jst::fmt::format("{:.0f} Hz", *carrierOffset);
        }));

    JST_CHECK(defineInterfaceMetric("ensemble",
                                    "Ensemble",
                                    "Name of the ensemble.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto ensemble = moduleReadout<std::string>("dab_multiplex", "ensemble");
            return (ensemble && !ensemble->empty()) ? *ensemble : std::string("N/A");
        }));

    JST_CHECK(defineInterfaceMetric("services",
                                    "Services",
                                    "Audio services in the ensemble, with their rate and protection.",
                                    {{"type", "table"}},
        [this]() -> std::any {
            return moduleReadout<Parser::Map>("dab_multiplex", "serviceTable").value_or(Parser::Map{});
        }));

    JST_CHECK(defineInterfaceMetric("validFibs",
                                    "Valid FIBs",
                                    "Share of information blocks that passed their check.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto valid = moduleReadout<U64>("dab_multiplex", "validFibs");
            const auto total = moduleReadout<U64>("dab_multiplex", "totalFibs");
            if (!valid || !total || *total == 0) {
                return std::string("N/A");
            }

            return jst::fmt::format("{:.1f}%", 100.0 * static_cast<F64>(std::min(*valid, *total)) / static_cast<F64>(*total));
        }));

    return Result::SUCCESS;
}

Result DabReceiverImpl::create() {
    JST_CHECK(moduleCreate("dab_frame_sync", dabFrameSyncConfig, {
        {"signal", inputs().at("signal")},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("duplicate_frame", toDeviceConfig, {
        {"buffer", moduleGetOutput({"dab_frame_sync", "frame"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("ofdm_sync", ofdmSyncConfig, {
        {"signal", moduleGetOutput({"duplicate_frame", "buffer"})},
    }));

    JST_CHECK(moduleCreate("fft", fftConfig, {
        {"signal", moduleGetOutput({"ofdm_sync", "symbols"})},
    }));

    JST_CHECK(moduleCreate("dab_demod", dabDemodConfig, {
        {"spectra", moduleGetOutput({"fft", "signal"})},
    }));

    JST_CHECK(moduleCreate("deinterleaver", frequencyConfig, {
        {"buffer", moduleGetOutput({"dab_demod", "symbols"})},
    }));

    JST_CHECK(moduleCreate("soft_demapper", softDemapperConfig, {
        {"cells", moduleGetOutput({"deinterleaver", "buffer"})},
    }));

    JST_CHECK(moduleCreate("duplicate_llrs", llrsToHostConfig, {
        {"buffer", moduleGetOutput({"soft_demapper", "llrs"})},
    }));

    JST_CHECK(moduleCreate("slice_fic", ficSliceConfig, {
        {"buffer", moduleGetOutput({"duplicate_llrs", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("reshape", ficReshapeConfig, {
        {"buffer", moduleGetOutput({"slice_fic", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("viterbi_decoder", viterbiDecoderConfig, {
        {"llrs", moduleGetOutput({"reshape", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("slice_msc", mscSliceConfig, {
        {"buffer", moduleGetOutput({"duplicate_llrs", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("dab_multiplex", dabMultiplexConfig, {
        {"fic", moduleGetOutput({"viterbi_decoder", "bits"})},
        {"msc", moduleGetOutput({"slice_msc", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleCreate("duplicate_symbols", symbolsToHostConfig, {
        {"buffer", moduleGetOutput({"dab_demod", "symbols"})},
    }));

    JST_CHECK(moduleCreate("slice_constellation", constellationSliceConfig, {
        {"buffer", moduleGetOutput({"duplicate_symbols", "buffer"})},
    }, DeviceType::CPU, RuntimeType::NATIVE, "generic"));

    JST_CHECK(moduleExposeOutput("multiplex", {"dab_multiplex", "multiplex"}));
    JST_CHECK(moduleExposeOutput("constellation", {"slice_constellation", "buffer"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(DabReceiverImpl,
                   {"dab_frame_sync", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"duplicate", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"ofdm_sync"},
                   {"fft"},
                   {"dab_demod"},
                   {"deinterleaver"},
                   {"soft_demapper"},
                   {"duplicate"},
                   {"slice", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"reshape", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"viterbi_decoder", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"},
                   {"dab_multiplex", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});

}  // namespace Jetstream::Blocks
