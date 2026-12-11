#ifndef JETSTREAM_DOMAINS_DSP_FILTER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_FILTER_MODULE_IMPL_HH

#include <jetstream/domains/dsp/filter/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/memory/axis.hh>

namespace Jetstream::Modules {

struct FilterImpl : public Module::Impl,
                    public DynamicConfig<Filter> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result reconfigure() override;

 protected:
    Tensor input;
    Tensor output;

    struct Plan {
        SignalAxes inputAxes;
        SignalAxes outputAxes;
        Shape outputShape;
        U64 headCount = 0;
        U64 tapSpan = 0;
        U64 historyLength = 0;
        U64 inputSamples = 0;
        U64 batchCount = 0;
        U64 streamLength = 0;
        U64 inputLaneCount = 0;
        U64 outputLaneCount = 0;
        U64 outputSamples = 0;
        U64 outputPerLane = 0;
        U64 pendingCapacity = 0;
        U64 workspaceSize = 0;
        F64 step = 1.0;
        F32 sampleRateMetadata = 0.0f;
        F32 bandwidthMetadata = 0.0f;
    } validatedPlan, plan;

    std::vector<F64> basePhaseCycles;
    std::vector<F64> freqCycles;
    std::vector<F64> freqCyclesHigh;
    U64 sampleOffset = 0;

    static constexpr U64 kPhaseCount = 64;
    static constexpr U64 kPhaseChunkShift = 24;

    void buildPrototypeTable(F32* destination) const;
    void buildShiftTable(CF32* destination) const;
    void initializePhaseState();
    void updatePhaseStateForCenter();
    void computeStepRange(F64 currentTime, U64& produced, F64& updatedTime) const;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_FILTER_MODULE_IMPL_HH
