#include <jetstream/domains/dsp/rs_decoder/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/rs_decoder/module.hh>

namespace Jetstream::Blocks {

struct RsDecoderImpl : public Block::Impl, public DynamicConfig<Blocks::RsDecoder> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::RsDecoder> rsDecoderConfig = std::make_shared<Modules::RsDecoder>();
};

Result RsDecoderImpl::configure() {
    rsDecoderConfig->parityBytes = parityBytes;
    rsDecoderConfig->fieldPolynomial = fieldPolynomial;

    return Result::SUCCESS;
}

Result RsDecoderImpl::define() {
    JST_CHECK(defineInterfaceInput("codewords", "Codewords", "Reed-Solomon codewords, one per row."));
    JST_CHECK(defineInterfaceOutput("payload", "Payload", "Corrected data bytes without the parity bytes."));
    JST_CHECK(defineInterfaceOutput("valid", "Valid", "One flag per codeword, set when it decodes."));

    JST_CHECK(defineInterfaceConfig("parityBytes",
                                    "Parity Bytes",
                                    "Parity bytes at the end of each codeword. Half of them can be corrected.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceConfig("fieldPolynomial",
                                    "Field Polynomial",
                                    "Primitive polynomial of the byte field, as a number.",
                                    {{"type", "uint"}}));

    return Result::SUCCESS;
}

Result RsDecoderImpl::create() {
    JST_CHECK(moduleCreate("rs_decoder", rsDecoderConfig, {
        {"codewords", inputs().at("codewords")},
    }));
    JST_CHECK(moduleExposeOutput("payload", {"rs_decoder", "payload"}));
    JST_CHECK(moduleExposeOutput("valid", {"rs_decoder", "valid"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(RsDecoderImpl, {"rs_decoder"});

}  // namespace Jetstream::Blocks
