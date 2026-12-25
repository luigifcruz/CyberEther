#include <jetstream/domains/dsp/soft_demapper/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/soft_demapper/module.hh>

namespace Jetstream::Blocks {

struct SoftDemapperImpl : public Block::Impl, public DynamicConfig<Blocks::SoftDemapper> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::SoftDemapper> softDemapperConfig =
        std::make_shared<Modules::SoftDemapper>();
};

Result SoftDemapperImpl::configure() {
    softDemapperConfig->constellation = constellation;
    softDemapperConfig->noiseFactor = noiseFactor;
    softDemapperConfig->noiseVariance = noiseVariance;
    softDemapperConfig->exactLogMap = exactLogMap;
    softDemapperConfig->llrClip = llrClip;

    return Result::SUCCESS;
}

Result SoftDemapperImpl::define() {
    JST_CHECK(defineInterfaceInput("cells", "Cells", "Equalized complex constellation symbols."));
    JST_CHECK(defineInterfaceOutput("llrs", "LLRs", "Soft bit log-likelihood ratios."));

    JST_CHECK(defineInterfaceConfig("constellation",
                                    "Constellation",
                                    "Constellation mapping used for soft demapping.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "16-NUC 10/15"}, {"value", "16nuc_10_15"}},
                                        Parser::Map{{"label", "16-QAM"}, {"value", "16qam"}},
                                        Parser::Map{{"label", "64-NUC 10/15"}, {"value", "64nuc_10_15"}},
                                        Parser::Map{{"label", "64-QAM"}, {"value", "64qam"}},
                                        Parser::Map{{"label", "256-NUC"}, {"value", "256nuc"}},
                                        Parser::Map{{"label", "256-NUC 2/15"}, {"value", "256nuc_2_15"}},
                                        Parser::Map{{"label", "256-NUC 3/15"}, {"value", "256nuc_3_15"}},
                                        Parser::Map{{"label", "256-NUC 4/15"}, {"value", "256nuc_4_15"}},
                                        Parser::Map{{"label", "256-NUC 5/15"}, {"value", "256nuc_5_15"}},
                                        Parser::Map{{"label", "256-NUC 6/15"}, {"value", "256nuc_6_15"}},
                                        Parser::Map{{"label", "256-NUC 7/15"}, {"value", "256nuc_7_15"}},
                                        Parser::Map{{"label", "256-NUC 8/15"}, {"value", "256nuc_8_15"}},
                                        Parser::Map{{"label", "256-NUC 9/15"}, {"value", "256nuc_9_15"}},
                                        Parser::Map{{"label", "256-NUC 11/15"}, {"value", "256nuc_11_15"}},
                                        Parser::Map{{"label", "256-QAM"}, {"value", "256qam"}},
                                        Parser::Map{{"label", "ATSC 3 QPSK"}, {"value", "atsc3_qpsk"}},
                                        Parser::Map{{"label", "DAB QPSK"}, {"value", "dab_qpsk"}},
                                        Parser::Map{{"label", "DVB-S2 QPSK"}, {"value", "dvbs2_qpsk"}},
                                        Parser::Map{{"label", "DVB-S2 8PSK"}, {"value", "dvbs2_8psk"}},
                                        Parser::Map{{"label", "DVB-S2 16APSK 2/3"}, {"value", "dvbs2_16apsk_2_3"}},
                                        Parser::Map{{"label", "DVB-S2 16APSK 3/4"}, {"value", "dvbs2_16apsk_3_4"}},
                                        Parser::Map{{"label", "DVB-S2 16APSK 4/5"}, {"value", "dvbs2_16apsk_4_5"}},
                                        Parser::Map{{"label", "DVB-S2 16APSK 5/6"}, {"value", "dvbs2_16apsk_5_6"}},
                                        Parser::Map{{"label", "DVB-S2 16APSK 8/9"}, {"value", "dvbs2_16apsk_8_9"}},
                                        Parser::Map{{"label", "DVB-S2 16APSK 9/10"}, {"value", "dvbs2_16apsk_9_10"}},
                                        Parser::Map{{"label", "DVB-S2 32APSK 3/4"}, {"value", "dvbs2_32apsk_3_4"}},
                                        Parser::Map{{"label", "DVB-S2 32APSK 4/5"}, {"value", "dvbs2_32apsk_4_5"}},
                                        Parser::Map{{"label", "DVB-S2 32APSK 5/6"}, {"value", "dvbs2_32apsk_5_6"}},
                                        Parser::Map{{"label", "DVB-S2 32APSK 8/9"}, {"value", "dvbs2_32apsk_8_9"}},
                                        Parser::Map{{"label", "DVB-S2 32APSK 9/10"}, {"value", "dvbs2_32apsk_9_10"}},
                                        Parser::Map{{"label", "QPSK"}, {"value", "qpsk"}},
                                    }}}));

    JST_CHECK(defineInterfaceConfig("noiseFactor",
                                    "Noise Factor",
                                    "Scale factor applied to estimated noise variance.",
                                    {{"type", "float"}, {"advanced", true}}));

    JST_CHECK(defineInterfaceConfig("noiseVariance",
                                    "Noise Variance",
                                    "Fixed noise variance override, or 0 for automatic estimation.",
                                    {{"type", "float"}, {"advanced", true}}));

    JST_CHECK(defineInterfaceConfig("exactLogMap",
                                    "Exact Log-MAP",
                                    "Use exact log-sum-exp instead of max-log approximation.",
                                    {{"type", "bool"}, {"advanced", true}}));

    JST_CHECK(defineInterfaceConfig("llrClip",
                                    "LLR Clip",
                                    "Symmetric magnitude cap on output soft bits.",
                                    {{"type", "float"}, {"advanced", true}}));

    return Result::SUCCESS;
}

Result SoftDemapperImpl::create() {
    JST_CHECK(moduleCreate("soft_demapper", softDemapperConfig, {
        {"cells", inputs().at("cells")},
    }));
    JST_CHECK(moduleExposeOutput("llrs", {"soft_demapper", "llrs"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(SoftDemapperImpl, {"soft_demapper"});

}  // namespace Jetstream::Blocks
