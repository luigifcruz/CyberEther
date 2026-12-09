#include <jetstream/domains/dsp/pilot_equalizer/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/pilot_equalizer/module.hh>

namespace Jetstream::Blocks {

struct PilotEqualizerImpl : public Block::Impl, public DynamicConfig<Blocks::PilotEqualizer> {
 public:
    Result validate() override;
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::PilotEqualizer> pilotEqualizerConfig =
        std::make_shared<Modules::PilotEqualizer>();
};

Result PilotEqualizerImpl::validate() {
    const auto& config = *candidate();

    if (!config.phaseTracking && phaseTracking && inputs().contains("symbolCorrection")) {
        JST_ERROR("[BLOCK_PILOT_EQUALIZER] Disconnect 'symbolCorrection' before disabling phase tracking.");
        return Result::ERROR;
    }

    if (config.phaseTracking != phaseTracking) {
        return Result::RECREATE;
    }

    return Result::SUCCESS;
}

Result PilotEqualizerImpl::configure() {
    pilotEqualizerConfig->activeStart = activeStart;
    pilotEqualizerConfig->carrierCount = carrierCount;

    return Result::SUCCESS;
}

Result PilotEqualizerImpl::define() {
    const auto& config = *candidate();

    JST_CHECK(defineInterfaceInput("spectra", "Spectra", "Frequency-domain OFDM symbols."));
    JST_CHECK(defineInterfaceInput("channel", "Channel", "Channel response for each active carrier."));
    JST_CHECK(defineInterfaceInput("cellMap", "Cell Map", "Cells to gather, as symbol and carrier pairs."));
    if (config.phaseTracking) {
        JST_CHECK(defineInterfaceInput("symbolCorrection",
                                       "Symbol Correction",
                                       "Amplitude, phase and gain correction for each symbol."));
    }
    JST_CHECK(defineInterfaceOutput("cells", "Cells", "Equalized payload cells."));
    JST_CHECK(defineInterfaceOutput("reliability", "Reliability", "Weight of each cell."));

    JST_CHECK(defineInterfaceConfig("activeStart",
                                    "Active Start",
                                    "Spectra bin of the first active carrier.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceConfig("carrierCount",
                                    "Carriers",
                                    "Active carriers, or 0 for the channel length.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceConfig("phaseTracking",
                                    "Phase Tracking",
                                    "Add an input that corrects each symbol.",
                                    {{"type", "bool"}}));

    return Result::SUCCESS;
}

Result PilotEqualizerImpl::create() {
    TensorMap moduleInputs = {
        {"spectra", inputs().at("spectra")},
        {"channel", inputs().at("channel")},
        {"cellMap", inputs().at("cellMap")},
    };
    if (phaseTracking) {
        moduleInputs["symbolCorrection"] = inputs().at("symbolCorrection");
    }

    JST_CHECK(moduleCreate("pilot_equalizer", pilotEqualizerConfig, moduleInputs));
    JST_CHECK(moduleExposeOutput("cells", {"pilot_equalizer", "cells"}));
    JST_CHECK(moduleExposeOutput("reliability", {"pilot_equalizer", "reliability"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(PilotEqualizerImpl, {"pilot_equalizer"});

}  // namespace Jetstream::Blocks
