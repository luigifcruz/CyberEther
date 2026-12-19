#include <jetstream/domains/dsp/fft/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/fft/module.hh>

namespace Jetstream::Blocks {

struct FftImpl : public Block::Impl, public DynamicConfig<Blocks::Fft> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Fft> fftConfig = std::make_shared<Modules::Fft>();
};

Result FftImpl::configure() {
    fftConfig->forward = forward;
    fftConfig->complexOutput = complexOutput;
    fftConfig->realOutput = realOutput;
    fftConfig->oddOutput = oddOutput;

    return Result::SUCCESS;
}

Result FftImpl::define() {
    const auto& config = *candidate();

    JST_CHECK(defineInterfaceInput("signal",
                                   "Input",
                                   "Input signal to transform."));

    JST_CHECK(defineInterfaceOutput("signal",
                                    "Output",
                                    "Transformed signal output."));

    JST_CHECK(defineInterfaceConfig("forward",
                                    "Direction",
                                    "Transform direction: Forward converts time-domain to "
                                    "frequency-domain, Inverse converts back.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Forward"}, {"value", "true"}},
                                        Parser::Map{{"label", "Inverse"}, {"value", "false"}},
                                    }}}));

    const auto input = inputs().find("signal");
    if (config.forward &&
        input != inputs().end() &&
        input->second.resolved() &&
        (input->second.tensor.dtype() == DataType::F32 ||
         input->second.tensor.dtype() == DataType::F64)) {
        JST_CHECK(defineInterfaceConfig("complexOutput",
                                        "Complex Output",
                                        "Output N/2 + 1 complex frequency bins.",
                                        {{"type", "bool"}}));
    }

    if (!config.forward &&
        input != inputs().end() &&
        input->second.resolved() &&
        (input->second.tensor.dtype() == DataType::CF32 ||
         input->second.tensor.dtype() == DataType::CF64)) {
        JST_CHECK(defineInterfaceConfig("realOutput",
                                        "Real Output",
                                        "Output real samples from an N/2 + 1 complex half spectrum.",
                                        {{"type", "bool"}}));

        if (config.realOutput) {
            JST_CHECK(defineInterfaceConfig("oddOutput",
                                            "Odd Output",
                                            "Output an odd number of real samples instead of an even number.",
                                            {{"type", "bool"}}));
        }
    }

    return Result::SUCCESS;
}

Result FftImpl::create() {
    JST_CHECK(moduleCreate("fft", fftConfig, {
        {"signal", inputs().at("signal")}
    }));
    JST_CHECK(moduleExposeOutput("signal", {"fft", "signal"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(FftImpl, {"fft"});

}  // namespace Jetstream::Blocks
