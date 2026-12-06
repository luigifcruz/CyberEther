#include <jetstream/domains/dsp/ldpc_decoder/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/ldpc_decoder/module.hh>

namespace Jetstream::Blocks {

struct LdpcDecoderImpl : public Block::Impl, public DynamicConfig<Blocks::LdpcDecoder> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::LdpcDecoder> ldpcDecoderConfig =
        std::make_shared<Modules::LdpcDecoder>();
};

Result LdpcDecoderImpl::configure() {
    ldpcDecoderConfig->profile = profile;
    ldpcDecoderConfig->maxIterations = maxIterations;
    ldpcDecoderConfig->scaleFactor = scaleFactor;
    ldpcDecoderConfig->signalingMode = signalingMode;

    return Result::SUCCESS;
}

Result LdpcDecoderImpl::define() {
    const auto& config = *candidate();

    JST_CHECK(defineInterfaceInput("llrs", "LLRs", "Soft bit log-likelihood ratios."));
    JST_CHECK(defineInterfaceOutput("bits", "Bits", "Packed information bytes."));
    JST_CHECK(defineInterfaceOutput("failedChecks", "Failed Checks", "Unsatisfied parity checks per codeword."));

    JST_CHECK(defineInterfaceConfig("profile",
                                    "Profile",
                                    "Parity-check matrix and codeword length.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "ATSC 3 16K 3/15"}, {"value", "atsc3_16k_3_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 10/15"}, {"value", "atsc3_64k_10_15"}},
                                        Parser::Map{{"label", "ATSC 3 L1-Basic"}, {"value", "atsc3_l1_basic"}},
                                        Parser::Map{{"label", "ATSC 3 L1-Detail"}, {"value", "atsc3_l1_detail"}},
                                    }}}));

    if (config.profile == "atsc3_l1_basic" || config.profile == "atsc3_l1_detail") {
        JST_CHECK(defineInterfaceConfig("signalingMode",
                                        "Signaling Mode",
                                        "Protection mode of the L1 signaling.",
                                        {{"type", "uint"}}));
    }

    JST_CHECK(defineInterfaceConfig("maxIterations",
                                    "Max Iterations",
                                    "Upper bound on message-passing iterations.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceConfig("scaleFactor",
                                    "Scale Factor",
                                    "Normalization weight applied to check messages.",
                                    {{"type", "float"}}));

    return Result::SUCCESS;
}

Result LdpcDecoderImpl::create() {
    JST_CHECK(moduleCreate("ldpc_decoder", ldpcDecoderConfig, {
        {"llrs", inputs().at("llrs")},
    }));
    JST_CHECK(moduleExposeOutput("bits", {"ldpc_decoder", "bits"}));
    JST_CHECK(moduleExposeOutput("failedChecks", {"ldpc_decoder", "failedChecks"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(LdpcDecoderImpl, {"ldpc_decoder"});

}  // namespace Jetstream::Blocks
