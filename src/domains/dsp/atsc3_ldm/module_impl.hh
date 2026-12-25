#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_LDM_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_LDM_MODULE_IMPL_HH

#include <atomic>
#include <memory>
#include <optional>

#include <jetstream/domains/dsp/atsc3_ldm/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct Atsc3LdmState {
    std::atomic<U64> packetCount{0};
    std::atomic<U64> restartCount{0};
};

struct Atsc3LdmPlan {
    U64 coreRows = 0;
    U64 incomingCells = 0;
    U64 skip = 0;
    U64 oldCarry = 0;
    U64 ready = 0;
    U64 newCarry = 0;
    U64 carryWriteOffset = 0;
    U64 carrySourceOffset = 0;
    U64 carryCopyCount = 0;
    F32 cellScale = 1.0f;
    F32 coreScale = 1.0f;
};

struct Atsc3LdmImpl : public Module::Impl, public DynamicConfig<Atsc3Ldm> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    Result planCancel(Atsc3LdmPlan& plan);
    void resetAlignment();

    Tensor cells;
    Tensor coreBits;
    Tensor reliability;
    Tensor output;
    Tensor outputReliability;
    Tensor constellationCpu;

    U64 validatedCoreBitsPerCell = 0;
    U64 validatedCoreRowCount = 0;
    U64 validatedCoreBlockLength = 0;
    U64 validatedEnhancedRowCount = 0;
    U64 validatedOutputSize = 0;
    bool validatedReliability = false;

    U64 coreBitsPerCell = 0;
    U64 coreRowCount = 0;
    U64 coreBlockLength = 0;
    U64 enhancedRowCount = 0;
    bool hasReliability = false;

    bool aligned = false;
    U64 enhancedPhase = 0;
    U64 expectedOrigin = 0;
    U64 carryCount = 0;
    std::optional<U64> previousRestartCount;

    std::shared_ptr<Atsc3LdmState> state;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_LDM_MODULE_IMPL_HH
