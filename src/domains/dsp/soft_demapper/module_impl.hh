#ifndef JETSTREAM_DOMAINS_DSP_SOFT_DEMAPPER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_SOFT_DEMAPPER_MODULE_IMPL_HH

#include <jetstream/domains/dsp/soft_demapper/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct SoftDemapperImpl : public Module::Impl, public DynamicConfig<SoftDemapper> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    Tensor cells;
    Tensor reliability;
    Tensor llrs;
    Tensor constellationCpu;

    U64 validatedBitsPerSymbol = 0;

    bool hasReliability = false;
    U64 batchCount = 1;
    U64 cellsPerBlock = 0;
    U64 bitsPerSymbol = 0;
    bool groupedBits = false;
    bool nuc256 = false;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_SOFT_DEMAPPER_MODULE_IMPL_HH
