#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_SIGNALING_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_SIGNALING_MODULE_IMPL_HH

#include <atomic>
#include <memory>
#include <string>

#include <jetstream/domains/dsp/atsc3_signaling/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <optional>

#include <jetstream/parser.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct Atsc3SignalingState {
    std::atomic<U64> signalingBits{0};
    std::atomic<U64> signalingCells{0};
    std::atomic<U64> timeInfo{0};
    std::atomic<U64> subframeCount{0};
    std::atomic<bool> firstSubframeMimo{false};
    std::atomic<bool> firstSubframeBoundary{false};
    std::atomic<U64> plpStart{0};
    std::atomic<U64> plpSize{0};
    std::atomic<U64> plpFecType{0};
    std::atomic<U64> plpModulation{0};
    std::atomic<U64> plpCodeRate{0};
    std::atomic<U64> plpTimeInterleaving{0};
    std::atomic<U64> plpFecBlockStart{0};
    std::atomic<U64> plpId{0};
    std::atomic<U64> corePlpId{0};
    std::atomic<U64> plpInterleaverDepth{0};
    std::atomic<U64> plpInterleaverStartRow{0};
    std::atomic<U64> plpLayer{0};
    std::atomic<U64> plpLdmInjectionLevel{0};
    std::atomic<U64> corePlpStart{0};
    std::atomic<U64> corePlpSize{0};
    std::atomic<U64> corePlpFecType{0};
    std::atomic<U64> corePlpModulation{0};
    std::atomic<U64> corePlpCodeRate{0};
    std::atomic<U64> corePlpFecBlockStart{0};
};

struct Atsc3SignalingLayout {
    U64 fftSize = 0;
    U64 guardInterval = 0;
    U64 payloadSymbols = 0;
    std::string pilotPattern;
    U64 pilotBoost = 0;
    U64 reducedCarriers = 0;
    bool boundaryFirst = false;
    bool boundaryLast = false;
    U64 preambleSymbols = 0;
    U64 preambleReducedCarriers = 0;
    U64 subframes = 0;
    U64 peakReduction = 0;
    bool mimo = false;
    U64 detailMode = 0;
    U64 detailBytes = 0;
};

struct Atsc3SignalingImpl : public Module::Impl, public DynamicConfig<Atsc3Signaling> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kBasicBytes = 21;
    static constexpr U64 kCrcBits = 32;
    static constexpr U64 kMaximumPlp = 63;

    Tensor cells;
    Tensor signaling;
    Tensor valid;
    Tensor detailCells;
    Tensor detail;

    bool validatedBasic = false;
    U64 validatedBasicCells = 0;
    std::optional<U64> validatedPlp;

    bool basic = false;
    U64 basicCells = 0;
    std::optional<U64> fixedPlp;

    std::shared_ptr<Atsc3SignalingState> state;
    Tools::Snapshot<bool> signalingValid{false};
    Tools::Snapshot<Atsc3SignalingLayout> layout{Atsc3SignalingLayout{}};
    Tools::Snapshot<bool> frequencyInterleaver{false};
    Tools::Snapshot<U64> boundaryNullCells{0};
    Tools::Snapshot<Parser::Map> plpTable{Parser::Map{}};
    Tools::Snapshot<U64> selectedPlp{0};
    Tools::Snapshot<std::string> plpModulation{std::string()};
    Tools::Snapshot<std::string> plpCodeRate{std::string()};
    Tools::Snapshot<std::string> plpFecType{std::string()};
    Tools::Snapshot<std::string> plpInterleaving{std::string()};
    Tools::Snapshot<U64> plpLayer{0};
    Tools::Snapshot<U64> plpLdmInjectionLevel{0};
    Tools::Snapshot<std::string> corePlpModulation{std::string()};
    Tools::Snapshot<std::string> corePlpCodeRate{std::string()};
    Tools::Snapshot<std::string> corePlpFecType{std::string()};
    Tools::Snapshot<bool> fillsCorePlp{false};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_SIGNALING_MODULE_IMPL_HH
