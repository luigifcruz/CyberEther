#include "module_impl.hh"

#include <any>
#include <array>
#include <charconv>

namespace Jetstream::Modules {

namespace {

constexpr std::array<U64, 7> kBasicCells = {3820, 934, 484, 259, 163, 112, 69};

}  // namespace

Result Atsc3SignalingImpl::validate() {
    validatedBasic = false;
    validatedBasicCells = 0;
    validatedPlp.reset();

    const auto& config = *candidate();

    if (config.mode != "basic" && config.mode != "detail") {
        JST_ERROR("[MODULE_ATSC3_SIGNALING] Unsupported mode '{}'. Expected 'basic' or 'detail'.", config.mode);
        return Result::ERROR;
    }

    if (config.signalingMode == 0 || config.signalingMode > kBasicCells.size()) {
        JST_ERROR("[MODULE_ATSC3_SIGNALING] Signaling mode ({}) must be between 1 and {}.",
                  config.signalingMode, kBasicCells.size());
        return Result::ERROR;
    }

    if (config.plp != "auto") {
        U64 id = 0;
        const char* end = config.plp.data() + config.plp.size();
        const auto [ptr, ec] = std::from_chars(config.plp.data(), end, id);
        if (ec != std::errc{} || ptr != end || id > kMaximumPlp) {
            JST_ERROR("[MODULE_ATSC3_SIGNALING] PLP '{}' must be 'auto' or between 0 and {}.",
                      config.plp, kMaximumPlp);
            return Result::ERROR;
        }
        validatedPlp = id;
    }

    validatedBasic = config.mode == "basic";
    validatedBasicCells = kBasicCells[config.signalingMode - 1];

    if (validatedBasic && inputs().contains("cells")) {
        const Tensor& cellsTensor = inputs().at("cells").tensor;
        if (cellsTensor.validShape() && cellsTensor.size() > 0) {
            if (cellsTensor.rank() != 1) {
                JST_ERROR("[MODULE_ATSC3_SIGNALING] Input 'cells' must have rank 1 ({}).", cellsTensor.rank());
                return Result::ERROR;
            }
            if (cellsTensor.size() <= validatedBasicCells) {
                JST_ERROR("[MODULE_ATSC3_SIGNALING] Input 'cells' ({}) must hold more than the {} L1-Basic cells.",
                          cellsTensor.size(), validatedBasicCells);
                return Result::ERROR;
            }
        }
    }

    if (inputs().contains("signaling")) {
        const Tensor& signalingTensor = inputs().at("signaling").tensor;
        if (signalingTensor.validShape() && signalingTensor.size() > 0) {
            if (signalingTensor.rank() != 1) {
                JST_ERROR("[MODULE_ATSC3_SIGNALING] Input 'signaling' must have rank 1 ({}).",
                          signalingTensor.rank());
                return Result::ERROR;
            }
            if (signalingTensor.size() < kBasicBytes) {
                JST_ERROR("[MODULE_ATSC3_SIGNALING] Input 'signaling' ({} bytes) must hold at least {} bytes.",
                          signalingTensor.size(), kBasicBytes);
                return Result::ERROR;
            }
        }
    }

    if (inputs().contains("valid")) {
        const Tensor& validTensor = inputs().at("valid").tensor;
        if (validTensor.validShape() && validTensor.size() == 0) {
            JST_ERROR("[MODULE_ATSC3_SIGNALING] Input 'valid' cannot be empty.");
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc3SignalingImpl::define() {
    if (mode == "basic") {
        JST_CHECK(defineInterfaceInput("cells"));
    }
    JST_CHECK(defineInterfaceInput("signaling"));
    JST_CHECK(defineInterfaceInput("valid"));

    if (mode == "basic") {
        JST_CHECK(defineInterfaceOutput("detailCells"));
    } else {
        JST_CHECK(defineInterfaceOutput("detail"));
    }

    JST_CHECK(defineReadout("valid", [this]() -> std::any { return signalingValid.get(); }));
    if (mode == "basic") {
        JST_CHECK(defineReadout("fftSize", [this]() -> std::any { return layout.get().fftSize; }));
        JST_CHECK(defineReadout("guardInterval", [this]() -> std::any { return layout.get().guardInterval; }));
        JST_CHECK(defineReadout("payloadSymbols", [this]() -> std::any { return layout.get().payloadSymbols; }));
        JST_CHECK(defineReadout("pilotPattern", [this]() -> std::any { return layout.get().pilotPattern; }));
        JST_CHECK(defineReadout("pilotBoost", [this]() -> std::any { return layout.get().pilotBoost; }));
        JST_CHECK(defineReadout("reducedCarriers", [this]() -> std::any { return layout.get().reducedCarriers; }));
        JST_CHECK(defineReadout("boundaryFirst", [this]() -> std::any { return layout.get().boundaryFirst; }));
        JST_CHECK(defineReadout("boundaryLast", [this]() -> std::any { return layout.get().boundaryLast; }));
        JST_CHECK(defineReadout("preambleSymbols", [this]() -> std::any { return layout.get().preambleSymbols; }));
        JST_CHECK(defineReadout("preambleReducedCarriers", [this]() -> std::any {
            return layout.get().preambleReducedCarriers;
        }));
        JST_CHECK(defineReadout("subframes", [this]() -> std::any { return layout.get().subframes; }));
        JST_CHECK(defineReadout("peakReduction", [this]() -> std::any { return layout.get().peakReduction; }));
        JST_CHECK(defineReadout("mimo", [this]() -> std::any { return layout.get().mimo; }));
        JST_CHECK(defineReadout("detailMode", [this]() -> std::any { return layout.get().detailMode; }));
        JST_CHECK(defineReadout("detailBytes", [this]() -> std::any { return layout.get().detailBytes; }));
    } else {
        JST_CHECK(defineReadout("frequencyInterleaver", [this]() -> std::any { return frequencyInterleaver.get(); }));
        JST_CHECK(defineReadout("boundaryNullCells", [this]() -> std::any { return boundaryNullCells.get(); }));
        JST_CHECK(defineReadout("plpTable", [this]() -> std::any { return plpTable.get(); }));
        JST_CHECK(defineReadout("plp", [this]() -> std::any { return selectedPlp.get(); }));
        JST_CHECK(defineReadout("plpModulation", [this]() -> std::any { return plpModulation.get(); }));
        JST_CHECK(defineReadout("plpCodeRate", [this]() -> std::any { return plpCodeRate.get(); }));
        JST_CHECK(defineReadout("plpFecType", [this]() -> std::any { return plpFecType.get(); }));
        JST_CHECK(defineReadout("plpInterleaving", [this]() -> std::any { return plpInterleaving.get(); }));
        JST_CHECK(defineReadout("plpLayer", [this]() -> std::any { return plpLayer.get(); }));
        JST_CHECK(defineReadout("plpLdmInjectionLevel", [this]() -> std::any { return plpLdmInjectionLevel.get(); }));
        JST_CHECK(defineReadout("corePlpModulation", [this]() -> std::any { return corePlpModulation.get(); }));
        JST_CHECK(defineReadout("corePlpCodeRate", [this]() -> std::any { return corePlpCodeRate.get(); }));
        JST_CHECK(defineReadout("corePlpFecType", [this]() -> std::any { return corePlpFecType.get(); }));
        JST_CHECK(defineReadout("fillsCorePlp", [this]() -> std::any { return fillsCorePlp.get(); }));
    }

    return Result::SUCCESS;
}

Result Atsc3SignalingImpl::create() {
    basic = validatedBasic;
    basicCells = validatedBasicCells;
    fixedPlp = validatedPlp;
    signaling = inputs().at("signaling").tensor;
    valid = inputs().at("valid").tensor;
    state = std::make_shared<Atsc3SignalingState>();

    const auto attribute = [this](Tensor& tensor, const std::string& key, auto member) -> Result {
        return tensor.setDerivedAttribute(key, [state = state, member]() -> std::any {
            return ((*state).*member).load(std::memory_order_relaxed);
        });
    };

    if (basic) {
        cells = inputs().at("cells").tensor;
        JST_CHECK(detailCells.create(device(), DataType::CF32, {cells.size() - basicCells}));
        JST_CHECK(detailCells.propagateAttributes(cells));
        JST_CHECK(attribute(detailCells, "signalingBits", &Atsc3SignalingState::signalingBits));
        JST_CHECK(attribute(detailCells, "signalingCells", &Atsc3SignalingState::signalingCells));
        JST_CHECK(attribute(detailCells, "timeInfo", &Atsc3SignalingState::timeInfo));
        JST_CHECK(attribute(detailCells, "subframeCount", &Atsc3SignalingState::subframeCount));
        JST_CHECK(attribute(detailCells, "firstSubframeMimo", &Atsc3SignalingState::firstSubframeMimo));
        JST_CHECK(attribute(detailCells, "firstSubframeBoundary", &Atsc3SignalingState::firstSubframeBoundary));
        outputs()["detailCells"].produced(name(), "detailCells", detailCells);
    } else {
        JST_CHECK(detail.create(device(), DataType::U8, {signaling.size()}));
        JST_CHECK(detail.propagateAttributes(signaling));
        JST_CHECK(attribute(detail, "plpStart", &Atsc3SignalingState::plpStart));
        JST_CHECK(attribute(detail, "plpSize", &Atsc3SignalingState::plpSize));
        JST_CHECK(attribute(detail, "plpFecType", &Atsc3SignalingState::plpFecType));
        JST_CHECK(attribute(detail, "plpModulation", &Atsc3SignalingState::plpModulation));
        JST_CHECK(attribute(detail, "plpCodeRate", &Atsc3SignalingState::plpCodeRate));
        JST_CHECK(attribute(detail, "plpTimeInterleaving", &Atsc3SignalingState::plpTimeInterleaving));
        JST_CHECK(attribute(detail, "plpFecBlockStart", &Atsc3SignalingState::plpFecBlockStart));
        JST_CHECK(attribute(detail, "plpId", &Atsc3SignalingState::plpId));
        JST_CHECK(attribute(detail, "corePlpId", &Atsc3SignalingState::corePlpId));
        JST_CHECK(attribute(detail, "plpInterleaverDepth", &Atsc3SignalingState::plpInterleaverDepth));
        JST_CHECK(attribute(detail, "plpInterleaverStartRow", &Atsc3SignalingState::plpInterleaverStartRow));
        JST_CHECK(attribute(detail, "plpLayer", &Atsc3SignalingState::plpLayer));
        JST_CHECK(attribute(detail, "plpLdmInjectionLevel", &Atsc3SignalingState::plpLdmInjectionLevel));
        JST_CHECK(attribute(detail, "corePlpStart", &Atsc3SignalingState::corePlpStart));
        JST_CHECK(attribute(detail, "corePlpSize", &Atsc3SignalingState::corePlpSize));
        JST_CHECK(attribute(detail, "corePlpFecType", &Atsc3SignalingState::corePlpFecType));
        JST_CHECK(attribute(detail, "corePlpModulation", &Atsc3SignalingState::corePlpModulation));
        JST_CHECK(attribute(detail, "corePlpCodeRate", &Atsc3SignalingState::corePlpCodeRate));
        JST_CHECK(attribute(detail, "corePlpFecBlockStart", &Atsc3SignalingState::corePlpFecBlockStart));
        outputs()["detail"].produced(name(), "detail", detail);
    }

    signalingValid.publish(false);
    layout.publish(Atsc3SignalingLayout{});
    frequencyInterleaver.publish(false);
    boundaryNullCells.publish(0);
    plpTable.publish(Parser::Map{});
    selectedPlp.publish(fixedPlp.value_or(0));
    plpModulation.publish(std::string());
    plpCodeRate.publish(std::string());
    plpFecType.publish(std::string());
    plpInterleaving.publish(std::string());
    plpLayer.publish(0);
    plpLdmInjectionLevel.publish(0);
    corePlpModulation.publish(std::string());
    corePlpCodeRate.publish(std::string());
    corePlpFecType.publish(std::string());
    fillsCorePlp.publish(false);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
