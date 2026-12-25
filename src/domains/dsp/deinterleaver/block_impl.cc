#include <jetstream/domains/dsp/deinterleaver/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/deinterleaver/module.hh>

namespace Jetstream::Blocks {

struct DeinterleaverImpl : public Block::Impl, public DynamicConfig<Blocks::Deinterleaver> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Deinterleaver> deinterleaverConfig =
        std::make_shared<Modules::Deinterleaver>();
};

Result DeinterleaverImpl::configure() {
    deinterleaverConfig->mode = mode;
    deinterleaverConfig->blockLength = blockLength;

    return Result::SUCCESS;
}

Result DeinterleaverImpl::define() {
    const auto& config = *candidate();

    JST_CHECK(defineInterfaceInput("buffer", "Buffer", "Interleaved symbols or soft bits."));
    JST_CHECK(defineInterfaceOutput("buffer", "Buffer", "Deinterleaved symbols or soft bits."));

    JST_CHECK(defineInterfaceConfig("mode",
                                    "Mode",
                                    "Deinterleaving permutation table.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "ATSC 1 Byte"}, {"value", "atsc1_byte"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 2/15 256-QAM"}, {"value", "atsc3_bit_64k_2_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 3/15 256-QAM"}, {"value", "atsc3_bit_64k_3_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 4/15 QPSK"}, {"value", "atsc3_bit_64k_4_15_qpsk"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 4/15 256-QAM"}, {"value", "atsc3_bit_64k_4_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 5/15 256-QAM"}, {"value", "atsc3_bit_64k_5_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 6/15 64-QAM"}, {"value", "atsc3_bit_64k_6_15_64qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 6/15 256-QAM"}, {"value", "atsc3_bit_64k_6_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 7/15 256-QAM"}, {"value", "atsc3_bit_64k_7_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 8/15 256-QAM"}, {"value", "atsc3_bit_64k_8_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 9/15 256-QAM"}, {"value", "atsc3_bit_64k_9_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 10/15 QPSK"}, {"value", "atsc3_bit_64k_10_15_qpsk"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 10/15 16-QAM"}, {"value", "atsc3_bit_64k_10_15_16qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 10/15 64-QAM"}, {"value", "atsc3_bit_64k_10_15_64qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 10/15 256-QAM"}, {"value", "atsc3_bit_64k_10_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Bits 64K 11/15 256-QAM"}, {"value", "atsc3_bit_64k_11_15_256qam"}},
                                        Parser::Map{{"label", "ATSC 3 Frequency 8K"}, {"value", "atsc3_frequency_8k"}},
                                        Parser::Map{{"label", "ATSC 3 Frequency 16K"}, {"value", "atsc3_frequency_16k"}},
                                        Parser::Map{{"label", "ATSC 3 Frequency 32K"}, {"value", "atsc3_frequency_32k"}},
                                        Parser::Map{{"label", "ATSC 3 Time"}, {"value", "atsc3_time"}},
                                        Parser::Map{{"label", "DAB Mode I Freq"}, {"value", "dab_mode1_freq"}},
                                        Parser::Map{{"label", "DAB Time"}, {"value", "dab_time"}},
                                        Parser::Map{{"label", "Passthrough"}, {"value", "passthrough"}},
                                    }}}));

    if (config.mode == "atsc3_time") {
        JST_CHECK(defineInterfaceConfig("blockLength",
                                        "Block Length",
                                        "Cells per forward error correction block.",
                                        {{"type", "uint"}}));
    }

    return Result::SUCCESS;
}

Result DeinterleaverImpl::create() {
    JST_CHECK(moduleCreate("deinterleaver", deinterleaverConfig, {
        {"buffer", inputs().at("buffer")},
    }));
    JST_CHECK(moduleExposeOutput("buffer", {"deinterleaver", "buffer"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(DeinterleaverImpl, {"deinterleaver"});

}  // namespace Jetstream::Blocks
