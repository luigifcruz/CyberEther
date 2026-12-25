#include <jetstream/domains/dsp/bch_decoder/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/bch_decoder/module.hh>

namespace Jetstream::Blocks {

struct BchDecoderImpl : public Block::Impl, public DynamicConfig<Blocks::BchDecoder> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::BchDecoder> bchDecoderConfig = std::make_shared<Modules::BchDecoder>();
};

Result BchDecoderImpl::configure() {
    bchDecoderConfig->profile = profile;
    bchDecoderConfig->descramble = descramble;

    return Result::SUCCESS;
}

Result BchDecoderImpl::define() {
    JST_CHECK(defineInterfaceInput("bits", "Bits", "Packed codeword bytes from the LDPC decoder."));
    JST_CHECK(defineInterfaceOutput("payload", "Payload", "Corrected data bytes without the check bytes."));
    JST_CHECK(defineInterfaceOutput("valid", "Valid", "One flag per codeword, set when it decodes."));

    JST_CHECK(defineInterfaceConfig("profile",
                                    "Profile",
                                    "Outer BCH code of the frame.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "ATSC 3.0 16K"}, {"value", "atsc3_16k"}},
                                        Parser::Map{{"label", "ATSC 3.0 64K"}, {"value", "atsc3_64k"}},
                                        Parser::Map{{"label", "DVB-S2 Short"}, {"value", "dvbs2_short"}},
                                        Parser::Map{{"label", "DVB-S2 Normal t=8"}, {"value", "dvbs2_normal_t8"}},
                                        Parser::Map{{"label", "DVB-S2 Normal t=10"}, {"value", "dvbs2_normal_t10"}},
                                        Parser::Map{{"label", "DVB-S2 Normal t=12"}, {"value", "dvbs2_normal_t12"}},
                                    }}}));

    JST_CHECK(defineInterfaceConfig("descramble",
                                    "Descramble",
                                    "Remove baseband scrambling for the selected profile.",
                                    {{"type", "bool"}}));

    return Result::SUCCESS;
}

Result BchDecoderImpl::create() {
    JST_CHECK(moduleCreate("bch_decoder", bchDecoderConfig, {
        {"bits", inputs().at("bits")},
    }));
    JST_CHECK(moduleExposeOutput("payload", {"bch_decoder", "payload"}));
    JST_CHECK(moduleExposeOutput("valid", {"bch_decoder", "valid"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(BchDecoderImpl, {"bch_decoder"});

}  // namespace Jetstream::Blocks
