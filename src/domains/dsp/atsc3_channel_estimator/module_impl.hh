#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_CHANNEL_ESTIMATOR_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_CHANNEL_ESTIMATOR_MODULE_IMPL_HH

#include <optional>
#include <vector>

#include <jetstream/domains/dsp/atsc3_channel_estimator/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct Atsc3ChannelEstimatorImpl : public Module::Impl, public DynamicConfig<Atsc3ChannelEstimator> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kCorrectionFields = 4;
    static constexpr U32 kCarrierBits = 16;
    static constexpr F64 kPreambleWindowLead = 1.0 / 16.0;
    static constexpr F64 kPreambleWindowSpan = 1.0 / 2.0;
    static constexpr F64 kPayloadWindowLead = 1.0 / 8.0;
    static constexpr F64 kPayloadWindowSpan = 3.0 / 4.0;
    static constexpr F64 kPayloadWindowWeight = 0.6;
    static constexpr U64 kFitPoints = 512;
    static constexpr U64 kMinimumFitPoints = 32;
    static constexpr U64 kRobustIterations = 3;
    static constexpr F64 kMedianDeviationScale = 1.4826;
    static constexpr F64 kMinimumDeviation = 0.01;
    static constexpr F64 kHuberThreshold = 2.5;
    static constexpr F64 kMinimumResponse = 1e-6;
    static constexpr F64 kMinimumWeight = 1e-30;
    static constexpr F64 kMinimumResidual = 1e-12;

    struct Layout {
        U64 fftSize = 0;
        U64 guardInterval = 0;
        U64 maximumCarriers = 0;
        U64 preambleSymbols = 0;
        U64 firstPreambleCarriers = 0;
        U64 preambleCarriers = 0;
        U64 preamblePilotSpacing = 0;
        F64 preamblePilotAmplitude = 0.0;
        U64 payloadSymbols = 0;
        U64 payloadCarriers = 0;
        U64 pilotSpacing = 0;
        U64 pilotPeriod = 0;
        F64 pilotAmplitude = 0.0;
        bool boundaryFirst = false;
        bool boundaryLast = false;
        U64 boundaryNullCells = 0;
        std::vector<U32> commonContinualPilots;
        std::optional<U32> additionalContinualPilot;
    };

    struct SymbolPlan {
        std::vector<U32> pilotCarriers;
        std::vector<F64> pilotValues;
        std::vector<F64> pilotAmplitudes;
        std::vector<U32> dataCarriers;
    };

    static SymbolPlan BuildSymbolPlan(const Layout& layout, U64 row);

    void writeCellMaps(U32* preambleEntries, U32* payloadEntries) const;

    Tensor spectra;
    Tensor preambleChannel;
    Tensor preambleCellMap;
    Tensor payloadChannel;
    Tensor payloadCellMap;
    Tensor symbolCorrection;

    Layout validatedLayout;
    std::vector<SymbolPlan> validatedPlans;

    Layout layout;
    std::vector<SymbolPlan> plans;
    U64 activeStart = 0;
    U64 preambleStart = 0;
    U64 preambleEnd = 0;
    U64 payloadStart = 0;
    U64 payloadEnd = 0;
    I64 preambleWindowStart = 0;
    U64 preambleWindowLength = 0;
    I64 payloadWindowStart = 0;
    U64 payloadWindowLength = 0;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_CHANNEL_ESTIMATOR_MODULE_IMPL_HH
