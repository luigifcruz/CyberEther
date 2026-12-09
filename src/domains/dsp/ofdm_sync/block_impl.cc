#include <jetstream/domains/dsp/ofdm_sync/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/ofdm_sync/module.hh>

namespace Jetstream::Blocks {

struct OfdmSyncImpl : public Block::Impl, public DynamicConfig<Blocks::OfdmSync> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::OfdmSync> ofdmSyncConfig =
        std::make_shared<Modules::OfdmSync>();
};

Result OfdmSyncImpl::configure() {
    ofdmSyncConfig->fftSize = fftSize;
    ofdmSyncConfig->guardInterval = guardInterval;
    ofdmSyncConfig->symbolCount = symbolCount;
    ofdmSyncConfig->startOffset = startOffset;
    ofdmSyncConfig->phaseIncrement = phaseIncrement;
    ofdmSyncConfig->initialPhase = initialPhase;
    ofdmSyncConfig->fftShift = fftShift;

    return Result::SUCCESS;
}

Result OfdmSyncImpl::define() {
    JST_CHECK(defineInterfaceInput("signal", "Signal", "Time-domain OFDM frame samples."));
    JST_CHECK(defineInterfaceOutput("symbols", "Symbols", "Symbol bodies without guard intervals."));

    JST_CHECK(defineInterfaceConfig("fftSize",
                                    "FFT Size",
                                    "Symbol body length in samples.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceConfig("guardInterval",
                                    "Guard Interval",
                                    "Samples skipped before each body.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceConfig("symbolCount",
                                    "Symbols",
                                    "Symbols cut from each frame.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceConfig("startOffset",
                                    "Start Offset",
                                    "Samples skipped before the first guard interval.",
                                    {{"type", "uint"}, {"advanced", true}}));

    JST_CHECK(defineInterfaceConfig("phaseIncrement",
                                    "Phase Increment",
                                    "Rotation added for each sample.",
                                    {{"type", "float"}, {"unit", "rad"}, {"precision", 6}, {"advanced", true}}));

    JST_CHECK(defineInterfaceConfig("initialPhase",
                                    "Initial Phase",
                                    "Rotation at the start offset.",
                                    {{"type", "float"}, {"unit", "rad"}, {"precision", 3}, {"advanced", true}}));

    JST_CHECK(defineInterfaceConfig("fftShift",
                                    "FFT Shift",
                                    "Negate every odd sample so the FFT puts DC in the center bin.",
                                    {{"type", "bool"}}));

    return Result::SUCCESS;
}

Result OfdmSyncImpl::create() {
    JST_CHECK(moduleCreate("ofdm_sync", ofdmSyncConfig, {
        {"signal", inputs().at("signal")},
    }));
    JST_CHECK(moduleExposeOutput("symbols", {"ofdm_sync", "symbols"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(OfdmSyncImpl, {"ofdm_sync"});

}  // namespace Jetstream::Blocks
