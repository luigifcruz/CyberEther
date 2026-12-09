#include <jetstream/domains/dsp/viterbi_decoder/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/viterbi_decoder/module.hh>

namespace Jetstream::Blocks {

struct ViterbiDecoderImpl : public Block::Impl, public DynamicConfig<Blocks::ViterbiDecoder> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::ViterbiDecoder> viterbiDecoderConfig =
        std::make_shared<Modules::ViterbiDecoder>();
};

Result ViterbiDecoderImpl::configure() {
    viterbiDecoderConfig->mode = mode;
    viterbiDecoderConfig->puncturing = puncturing;
    viterbiDecoderConfig->tailBiting = tailBiting;
    viterbiDecoderConfig->packBits = packBits;

    return Result::SUCCESS;
}

Result ViterbiDecoderImpl::define() {
    JST_CHECK(defineInterfaceInput("llrs", "LLRs", "Soft-decision convolutional log-likelihood ratios."));
    JST_CHECK(defineInterfaceOutput("bits", "Bits", "Decoded hard bits or packed bytes."));

    JST_CHECK(defineInterfaceConfig("mode",
                                    "Mode",
                                    "Convolutional mother code rate and generator polynomials.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "DAB Rate 1/4"}, {"value", "dab_r1_4"}},
                                        Parser::Map{{"label", "Rate 1/2"}, {"value", "r1_2"}},
                                        Parser::Map{{"label", "Rate 1/3"}, {"value", "r1_3"}},
                                    }}}));

    JST_CHECK(defineInterfaceConfig("puncturing",
                                    "Puncturing",
                                    "Pattern of sent bits to expand back to the mother code.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "None"}, {"value", "none"}},
                                        Parser::Map{{"label", "DAB FIC"}, {"value", "dab_fic"}},
                                        Parser::Map{{"label", "DAB MSC"}, {"value", "dab_msc"}},
                                    }}}));

    JST_CHECK(defineInterfaceConfig("tailBiting",
                                    "Tail Biting",
                                    "Use circular wrap-around trellis decoding without tail bits.",
                                    {{"type", "bool"}}));

    JST_CHECK(defineInterfaceConfig("packBits",
                                    "Pack Bits",
                                    "Pack decoded bits MSB-first into output bytes.",
                                    {{"type", "bool"}}));

    return Result::SUCCESS;
}

Result ViterbiDecoderImpl::create() {
    JST_CHECK(moduleCreate("viterbi_decoder", viterbiDecoderConfig, {
        {"llrs", inputs().at("llrs")},
    }));
    JST_CHECK(moduleExposeOutput("bits", {"viterbi_decoder", "bits"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(ViterbiDecoderImpl, {"viterbi_decoder"});

}  // namespace Jetstream::Blocks
