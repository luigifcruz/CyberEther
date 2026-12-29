#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_FRAME_SYNC_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_FRAME_SYNC_MODULE_IMPL_HH

#include <atomic>
#include <memory>
#include <optional>

#include <jetstream/domains/dsp/atsc3_frame_sync/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/memory/axis.hh>
#include <jetstream/parser.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct Atsc3FrameState {
    std::atomic<F64> phaseIncrement{0.0};
    std::atomic<U64> restartCount{0};
};

struct Atsc3FrameSyncImpl : public Module::Impl, public DynamicConfig<Atsc3FrameSync> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr F64 kBootstrapRate = 6144000.0;
    static constexpr U64 kBootstrapFftSize = 2048;
    static constexpr U64 kBootstrapCyclicPrefix = 520;
    static constexpr U64 kBootstrapSymbolSamples = 3072;
    static constexpr U64 kBootstrapSymbols = 4;
    static constexpr U64 kRateStep = 768000;

    std::optional<Parser::Map> publishPreamble(U64 structure);
    Result notifyLayout(const std::optional<Parser::Map>& layout);

    Tensor signal;
    Tensor frame;

    U64 validatedRateSteps = 0;
    Index validatedSampleAxis = 0;
    std::optional<Index> validatedBatchAxis;

    U64 rateSteps = 0;
    Index sampleAxis = 0;
    std::optional<Index> batchAxis;
    U64 frameSamples = 0;
    U64 symbolSamples = 0;

    std::shared_ptr<Atsc3FrameState> frameState;
    Tools::Snapshot<bool> locked{false};
    Tools::Snapshot<F32> carrierOffset{0.0f};
    Tools::Snapshot<U64> preambleFftSize{0};
    Tools::Snapshot<U64> preambleGuardInterval{0};
    Tools::Snapshot<U64> preamblePilotSpacing{0};
    Tools::Snapshot<U64> l1BasicMode{0};
    Tools::Snapshot<bool> reservedPreamble{false};

 private:
    Parser::Map layoutCandidate;
    U64 layoutFrames = 0;
    Parser::Map layoutNotified;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_FRAME_SYNC_MODULE_IMPL_HH
