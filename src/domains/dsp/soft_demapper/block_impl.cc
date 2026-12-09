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
                                        Parser::Map{{"label", "16-QAM"}, {"value", "16qam"}},
                                        Parser::Map{{"label", "64-QAM"}, {"value", "64qam"}},
                                        Parser::Map{{"label", "256-NUC"}, {"value", "256nuc"}},
                                        Parser::Map{{"label", "256-QAM"}, {"value", "256qam"}},
                                        Parser::Map{{"label", "ATSC 3 QPSK"}, {"value", "atsc3_qpsk"}},
                                        Parser::Map{{"label", "DAB QPSK"}, {"value", "dab_qpsk"}},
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
