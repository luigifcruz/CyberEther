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
                                        Parser::Map{{"label", "ATSC 3 64K 2/15"}, {"value", "atsc3_64k_2_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 3/15"}, {"value", "atsc3_64k_3_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 4/15"}, {"value", "atsc3_64k_4_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 5/15"}, {"value", "atsc3_64k_5_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 6/15"}, {"value", "atsc3_64k_6_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 7/15"}, {"value", "atsc3_64k_7_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 8/15"}, {"value", "atsc3_64k_8_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 9/15"}, {"value", "atsc3_64k_9_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 10/15"}, {"value", "atsc3_64k_10_15"}},
                                        Parser::Map{{"label", "ATSC 3 64K 11/15"}, {"value", "atsc3_64k_11_15"}},
                                        Parser::Map{{"label", "ATSC 3 L1-Basic"}, {"value", "atsc3_l1_basic"}},
                                        Parser::Map{{"label", "ATSC 3 L1-Detail"}, {"value", "atsc3_l1_detail"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 1/4"}, {"value", "dvbs2_normal_1_4"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 1/3"}, {"value", "dvbs2_normal_1_3"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 2/5"}, {"value", "dvbs2_normal_2_5"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 1/2"}, {"value", "dvbs2_normal_1_2"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 3/5"}, {"value", "dvbs2_normal_3_5"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 2/3"}, {"value", "dvbs2_normal_2_3"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 3/4"}, {"value", "dvbs2_normal_3_4"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 4/5"}, {"value", "dvbs2_normal_4_5"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 5/6"}, {"value", "dvbs2_normal_5_6"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 8/9"}, {"value", "dvbs2_normal_8_9"}},
                                        Parser::Map{{"label", "DVB-S2 Normal 9/10"}, {"value", "dvbs2_normal_9_10"}},
                                        Parser::Map{{"label", "DVB-S2 Short 1/4"}, {"value", "dvbs2_short_1_4"}},
                                        Parser::Map{{"label", "DVB-S2 Short 1/3"}, {"value", "dvbs2_short_1_3"}},
                                        Parser::Map{{"label", "DVB-S2 Short 2/5"}, {"value", "dvbs2_short_2_5"}},
                                        Parser::Map{{"label", "DVB-S2 Short 1/2"}, {"value", "dvbs2_short_1_2"}},
                                        Parser::Map{{"label", "DVB-S2 Short 3/5"}, {"value", "dvbs2_short_3_5"}},
                                        Parser::Map{{"label", "DVB-S2 Short 2/3"}, {"value", "dvbs2_short_2_3"}},
                                        Parser::Map{{"label", "DVB-S2 Short 3/4"}, {"value", "dvbs2_short_3_4"}},
                                        Parser::Map{{"label", "DVB-S2 Short 4/5"}, {"value", "dvbs2_short_4_5"}},
                                        Parser::Map{{"label", "DVB-S2 Short 5/6"}, {"value", "dvbs2_short_5_6"}},
                                        Parser::Map{{"label", "DVB-S2 Short 8/9"}, {"value", "dvbs2_short_8_9"}},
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
