#ifndef JETSTREAM_DOMAINS_DSP_DAB_MULTIPLEX_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_DAB_MULTIPLEX_MODULE_IMPL_HH

#include <memory>
#include <string>

#include <jetstream/domains/dsp/dab_multiplex/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/parser.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct DabMultiplexState {
    Tools::Snapshot<Parser::Map> ensemble{Parser::Map{}};
};

struct DabMultiplexImpl : public Module::Impl, public DynamicConfig<DabMultiplex> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kFibBytes = 32;
    static constexpr U64 kFibPayloadBytes = 30;
    static constexpr U64 kFicBlockBytes = 96;
    static constexpr U64 kFibsPerBlock = kFicBlockBytes / kFibBytes;

    Tensor fic;
    Tensor msc;
    Tensor multiplex;

    std::shared_ptr<DabMultiplexState> state;
    Tools::Snapshot<std::string> ensembleLabel{std::string()};
    Tools::Snapshot<Parser::Map> serviceTable{Parser::Map{}};
    Tools::Snapshot<U64> validFibs{0};
    Tools::Snapshot<U64> totalFibs{0};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DAB_MULTIPLEX_MODULE_IMPL_HH
