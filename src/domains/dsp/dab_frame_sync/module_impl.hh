#ifndef JETSTREAM_DOMAINS_DSP_DAB_FRAME_SYNC_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_DAB_FRAME_SYNC_MODULE_IMPL_HH

#include <atomic>
#include <memory>

#include <jetstream/domains/dsp/dab_frame_sync/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct DabFrameState {
    std::atomic<F64> phaseIncrement{0.0};
};

struct DabFrameSyncImpl : public Module::Impl, public DynamicConfig<DabFrameSync> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr F64 kSampleRate = 2048000.0;
    static constexpr U64 kFftSize = 2048;
    static constexpr U64 kGuardInterval = 504;
    static constexpr U64 kSymbolSamples = kFftSize + kGuardInterval;
    static constexpr U64 kNullSamples = 2656;
    static constexpr U64 kSymbols = 76;
    static constexpr U64 kFrameSamples = kSymbols * kSymbolSamples;
    static constexpr U64 kTransmissionSamples = kNullSamples + kFrameSamples;

    Tensor signal;
    Tensor frame;

    std::shared_ptr<DabFrameState> frameState;
    Tools::Snapshot<bool> locked{false};
    Tools::Snapshot<F32> carrierOffset{0.0f};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DAB_FRAME_SYNC_MODULE_IMPL_HH
