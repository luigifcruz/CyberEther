#ifndef JETSTREAM_DOMAINS_DSP_SSB_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_SSB_MODULE_IMPL_HH

#include <jetstream/domains/dsp/ssb/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/memory/axis.hh>

#include <array>
#include <vector>

namespace Jetstream::Modules {

struct SsbImpl : public Module::Impl, public DynamicConfig<SSB> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result reconfigure() override;

 protected:
    static constexpr U64 kBiquadCount = 4;
    static constexpr U64 kFilterOrder = kBiquadCount * 2;

    struct Biquad {
        F64 b0 = 0.0;
        F64 b1 = 0.0;
        F64 b2 = 0.0;
        F64 a1 = 0.0;
        F64 a2 = 0.0;
    };

    struct BiquadState {
        F64 z1 = 0.0;
        F64 z2 = 0.0;
    };

    struct LaneState {
        F64 inputPhase = 0.0;
        F64 outputPhase = 0.0;
        std::array<BiquadState, kBiquadCount> realFilter;
        std::array<BiquadState, kBiquadCount> imagFilter;
    };

    Tensor input;
    Tensor output;

    SignalAxes validatedSignalAxes;
    U64 validatedLaneCount = 0;
    U64 validatedOutputSizeBytes = 0;
    U64 validatedLaneStateSizeBytes = 0;

    SignalAxes signalAxes;
    U64 laneCount = 0;
    F64 inputPhaseIncrement = 0.0;
    F64 outputPhaseIncrement = 0.0;
    std::array<Biquad, kBiquadCount> lowPassFilter;
    std::vector<LaneState> laneStates;

    void updateCoefficients();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_SSB_MODULE_IMPL_HH
