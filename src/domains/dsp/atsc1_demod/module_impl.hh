#ifndef JETSTREAM_DOMAINS_DSP_ATSC1_DEMOD_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC1_DEMOD_MODULE_IMPL_HH

#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <vector>

#include <jetstream/domains/dsp/atsc1_demod/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct Atsc1SegmentState {
    std::atomic<U64> segmentCount{0};
    std::atomic<I64> firstFieldSegment{-1};
};

struct Atsc1DemodImpl : public Module::Impl, public DynamicConfig<Atsc1Demod> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kSegmentSymbols = 832;
    static constexpr U64 kSegmentSyncSymbols = 4;
    static constexpr F64 kSymbolRate = 4500000.0 * 684.0 / 286.0;
    static constexpr F64 kMaxTimingDrift = 5e-4;
    static constexpr F64 kMaxTimingNudge = 2e-4;
    static constexpr U64 kHistorySamples = 8;
    static constexpr F64 kPilotOffsetFraction = 0.25;
    static constexpr U64 kPilotFftSize = 8192;

    static constexpr std::array<U8, 511> kPn511 = {
        0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1,1,1,0,0,1,0,1,0,1,0,1,0,1,1,1,0,0,1,1,0,0,1,1,0,1,0,0,0,1,0,0,0,1,0,0,1,1,1,1,0,0,0,0,1,1,1,0,1,
        0,1,1,1,1,1,0,1,0,0,1,1,0,1,0,1,0,0,1,1,1,0,1,1,0,0,1,1,1,0,1,0,0,1,0,0,0,1,0,1,1,0,0,0,1,1,1,1,0,0,1,0,0,0,0,1,0,1,0,0,0,1,1,1,
        1,1,0,0,1,1,1,1,0,1,0,1,0,0,0,1,0,1,0,0,1,1,0,0,0,0,1,1,0,0,0,1,0,0,0,0,0,1,0,0,0,0,1,1,1,1,1,1,0,0,0,0,0,1,0,1,0,1,0,0,0,0,0,0,
        1,1,0,0,1,1,1,1,1,1,1,0,1,1,1,0,1,0,1,0,1,0,0,1,0,1,1,0,0,1,1,0,0,0,1,1,0,1,1,1,0,1,1,1,1,0,1,1,0,1,0,0,1,0,1,0,0,1,0,0,1,1,1,0,
        0,1,1,1,0,0,0,1,0,1,1,1,0,1,0,0,0,0,1,1,0,1,0,0,1,1,1,1,1,0,1,1,0,0,0,1,0,1,0,1,1,0,1,1,1,1,0,0,1,1,0,1,1,0,1,0,1,1,1,0,1,1,0,1,
        1,0,0,1,0,1,1,0,1,1,0,1,1,1,0,0,1,0,0,1,0,0,1,0,1,1,1,0,0,0,1,1,1,0,0,1,0,1,1,1,1,0,1,0,0,0,1,1,0,1,0,1,1,0,0,0,0,1,0,0,1,1,0,1,
        1,1,1,1,0,0,0,1,0,0,1,0,1,0,1,1,1,1,0,0,0,1,1,0,0,1,0,1,0,0,0,0,1,0,0,0,1,1,0,0,0,0,0,1,1,1,1,0,1,1,1,1,1,1,0,1,0,1,1,0,1,0,1,0,
        1,1,0,0,1,0,0,1,1,0,0,1,0,0,0,1,1,1,0,1,1,1,0,0,0,0,1,0,1,1,0,1,0,0,0,0,0,1,1,0,1,1,0,0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,1,1,1,0,
    };

    static constexpr std::array<U8, 63> kPn63 = {
        1,1,1,0,0,1,0,0,1,0,1,1,0,1,1,1,0,1,1,0,0,1,1,0,1,0,1,0,1,1,1,1,
        1,1,0,0,0,0,0,1,0,0,0,0,1,1,0,0,0,1,0,1,0,0,1,1,1,1,0,1,0,0,0,
    };

    static constexpr U64 kTrainingSymbols = kSegmentSyncSymbols + kPn511.size() + 3 * kPn63.size();

    std::optional<I64> findPilot(const CF32* samples, U64 sampleCount);

    Tensor signal;
    Tensor segments;
    Tensor constellation;

    U64 validatedSegmentRows = 0;
    U64 validatedMaxSymbols = 0;
    Index validatedSampleAxis = 0;
    std::optional<Index> validatedBatchAxis;

    U64 segmentRows = 0;
    U64 maxSymbolsPerTick = 0;
    Index sampleAxis = 0;
    std::optional<Index> batchAxis;

    std::shared_ptr<Atsc1SegmentState> segmentState;
    Tools::Snapshot<bool> locked{false};
    Tools::Snapshot<F32> snr{0.0f};

 private:
    std::vector<CF32> pilotBlock;
    std::vector<CF32> acquisitionSamples;
    std::vector<F64> pilotSpectrum;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC1_DEMOD_MODULE_IMPL_HH
