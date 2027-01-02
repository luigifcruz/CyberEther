#include <jetstream/domains/dsp/ssb/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/ssb/module.hh>
#include <jetstream/memory/attributes.hh>

#include <optional>

namespace Jetstream::Blocks {

struct SsbImpl : public Block::Impl, public DynamicConfig<Blocks::SSB> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::optional<F32> inputRate() const;

    std::shared_ptr<Modules::SSB> ssbConfig = std::make_shared<Modules::SSB>();
};

std::optional<F32> SsbImpl::inputRate() const {
    std::optional<F32> rate;
    if (inputs().contains("signal") &&
        ReadAttribute(inputs().at("signal").tensor, "sampleRate", rate) != Result::SUCCESS) {
        rate.reset();
    }
    return rate;
}

Result SsbImpl::configure() {
    ssbConfig->mode = mode;
    ssbConfig->lowCut = lowCut;
    ssbConfig->highCut = highCut;
    ssbConfig->frequencyOffset = frequencyOffset;
    ssbConfig->sampleRate = inputRate().value_or(sampleRate);

    return Result::SUCCESS;
}

Result SsbImpl::define() {
    JST_CHECK(defineInterfaceInput("signal",
                                   "Input",
                                   "Complex baseband signal to demodulate."));

    JST_CHECK(defineInterfaceOutput("signal",
                                    "Output",
                                    "Demodulated audio signal."));

    JST_CHECK(defineInterfaceConfig("mode",
                                    "Mode",
                                    "Sideband to demodulate.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "USB"}, {"value", "usb"}},
                                        Parser::Map{{"label", "LSB"}, {"value", "lsb"}},
                                    }}}));

    JST_CHECK(defineInterfaceConfig("lowCut",
                                    "Low Cut",
                                    "Lower edge of the audio passband.",
                                    {{"type", "float"}, {"unit", "Hz"}, {"precision", 0}}));

    JST_CHECK(defineInterfaceConfig("highCut",
                                    "High Cut",
                                    "Upper edge of the audio passband.",
                                    {{"type", "float"}, {"unit", "Hz"}, {"precision", 0}}));

    JST_CHECK(defineInterfaceConfig("frequencyOffset",
                                    "Frequency Offset",
                                    "Carrier offset in the input signal.",
                                    {{"type", "float"}, {"unit", "Hz"}, {"precision", 1}}));

    if (!inputRate()) {
        JST_CHECK(defineInterfaceConfig("sampleRate",
                                        "Sample Rate",
                                        "Sample rate of an input that carries none.",
                                        {{"type", "float"}, {"unit", "kHz"}, {"scale", 1.0e3f}, {"precision", 1}}));
    }

    return Result::SUCCESS;
}

Result SsbImpl::create() {
    JST_CHECK(moduleCreate("ssb", ssbConfig, {
        {"signal", inputs().at("signal")}
    }));
    JST_CHECK(moduleExposeOutput("signal", {"ssb", "signal"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(SsbImpl, {"ssb"});

}  // namespace Jetstream::Blocks
