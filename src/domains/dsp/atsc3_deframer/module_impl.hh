#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_DEFRAMER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_DEFRAMER_MODULE_IMPL_HH

#include <atomic>
#include <memory>

#include <jetstream/domains/dsp/atsc3_deframer/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct Atsc3DeframerState {
    std::atomic<U64> cellCount{0};
};

struct Atsc3DeframerPlan {
    U64 preambleStart = 0;
    U64 start = 0;
    U64 count = 0;
};

struct Atsc3DeframerImpl : public Module::Impl, public DynamicConfig<Atsc3Deframer> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    Result planGather(Atsc3DeframerPlan& plan) const;

    Tensor preambleCells;
    Tensor payloadCells;
    Tensor preambleReliability;
    Tensor payloadReliability;
    Tensor detail;
    Tensor cells;
    Tensor reliability;

    bool validatedReliability = false;

    bool hasReliability = false;

    std::shared_ptr<Atsc3DeframerState> state;
    Tools::Snapshot<U64> plpCells{0};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_DEFRAMER_MODULE_IMPL_HH
