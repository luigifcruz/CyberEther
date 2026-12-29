#include "module_impl.hh"

#include <any>
#include <array>
#include <bit>
#include <cmath>

namespace Jetstream::Modules {

namespace {

constexpr F64 kMinimumSampleRate = 6144000.0;
constexpr F64 kMaximumSampleRate = 36864000.0;
constexpr F64 kMaximumSampleRateTolerance = 1.0e-4;
constexpr U64 kMinimumFftSize = 8192;
constexpr U64 kMaximumFftSize = 32768;
constexpr U64 kBasicModes = 5;
constexpr U64 kStableFrames = 3;

struct PreambleStructure {
    U64 fftSize;
    U64 guardInterval;
    U64 pilotSpacing;
};

constexpr std::array<PreambleStructure, 32> kPreambleStructures = {{
    {8192, 192, 16},   {8192, 384, 8},    {8192, 512, 6},    {8192, 768, 4},    {8192, 1024, 3},
    {8192, 1536, 4},   {8192, 2048, 3},   {16384, 192, 32},  {16384, 384, 16},  {16384, 512, 12},
    {16384, 768, 8},   {16384, 1024, 6},  {16384, 1536, 4},  {16384, 2048, 3},  {16384, 2432, 3},
    {16384, 3072, 4},  {16384, 3648, 4},  {16384, 4096, 3},  {32768, 192, 32},  {32768, 384, 32},
    {32768, 512, 24},  {32768, 768, 16},  {32768, 1024, 12}, {32768, 1536, 8},  {32768, 2048, 6},
    {32768, 2432, 6},  {32768, 3072, 8},  {32768, 3072, 3},  {32768, 3648, 8},  {32768, 3648, 3},
    {32768, 4096, 3},  {32768, 4864, 3},
}};

}  // namespace

Result Atsc3FrameSyncImpl::validate() {
    validatedRateSteps = 0;
    validatedSampleAxis = 0;
    validatedBatchAxis.reset();

    const auto& config = *candidate();

    if (!std::isfinite(config.sampleRate)) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Sample rate ({}) must be between {} and {} Hz.",
                  config.sampleRate, kMinimumSampleRate, kMaximumSampleRate);
        return Result::ERROR;
    }

    const F64 roundedSteps = std::round(config.sampleRate / static_cast<F64>(kRateStep));
    const F64 nominalRate = roundedSteps * static_cast<F64>(kRateStep);
    if (nominalRate < kMinimumSampleRate || nominalRate > kMaximumSampleRate) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Sample rate ({}) must be between {} and {} Hz.",
                  config.sampleRate, kMinimumSampleRate, kMaximumSampleRate);
        return Result::ERROR;
    }

    if (std::abs(config.sampleRate - nominalRate) > nominalRate * kMaximumSampleRateTolerance) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Sample rate ({}) must be a multiple of {} Hz.",
                  config.sampleRate, kRateStep);
        return Result::ERROR;
    }

    validatedRateSteps = static_cast<U64>(roundedSteps);

    if (!std::has_single_bit(config.fftSize) || config.fftSize < kMinimumFftSize || config.fftSize > kMaximumFftSize) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] FFT size ({}) must be 8192, 16384 or 32768.", config.fftSize);
        return Result::ERROR;
    }

    if (config.guardInterval == 0 || config.guardInterval >= config.fftSize) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Guard interval ({}) must be above zero and below the FFT size.",
                  config.guardInterval);
        return Result::ERROR;
    }

    if (config.preambleSymbols == 0) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Preamble symbols cannot be zero.");
        return Result::ERROR;
    }

    if (config.payloadSymbols == 0) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Payload symbols cannot be zero.");
        return Result::ERROR;
    }

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& signalTensor = inputs().at("signal").tensor;
    if (!signalTensor.validShape() || signalTensor.size() == 0) {
        return Result::SUCCESS;
    }

    SignalAxes axes;
    if (ResolveSignalAxes(signalTensor, axes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Input 'signal' must contain valid signal axis metadata.");
        return Result::ERROR;
    }

    if (axes.channel) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Input 'signal' cannot have a channel axis.");
        return Result::ERROR;
    }

    const Index expectedRank = axes.batch ? 2 : 1;
    if (signalTensor.rank() != expectedRank) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Input 'signal' must have only a sample axis and an optional batch axis ({}).",
                  signalTensor.rank());
        return Result::ERROR;
    }

    validatedSampleAxis = *axes.sample;
    validatedBatchAxis = axes.batch;

    return Result::SUCCESS;
}

Result Atsc3FrameSyncImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::BUFFERED));

    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("frame"));

    JST_CHECK(defineReadout("locked", [this]() -> std::any { return locked.get(); }));
    JST_CHECK(defineReadout("carrierOffset", [this]() -> std::any { return carrierOffset.get(); }));
    JST_CHECK(defineReadout("preambleFftSize", [this]() -> std::any { return preambleFftSize.get(); }));
    JST_CHECK(defineReadout("preambleGuardInterval", [this]() -> std::any { return preambleGuardInterval.get(); }));
    JST_CHECK(defineReadout("preamblePilotSpacing", [this]() -> std::any { return preamblePilotSpacing.get(); }));
    JST_CHECK(defineReadout("l1BasicMode", [this]() -> std::any { return l1BasicMode.get(); }));
    JST_CHECK(defineReadout("reservedPreamble", [this]() -> std::any { return reservedPreamble.get(); }));

    return Result::SUCCESS;
}

Result Atsc3FrameSyncImpl::create() {
    signal = inputs().at("signal").tensor;
    rateSteps = validatedRateSteps;
    sampleAxis = validatedSampleAxis;
    batchAxis = validatedBatchAxis;
    symbolSamples = fftSize + guardInterval;
    frameSamples = (preambleSymbols + payloadSymbols) * symbolSamples;

    JST_CHECK(frame.create(device(), DataType::CF32, {frameSamples}));
    JST_CHECK(frame.setAttribute("sampleRate", static_cast<F32>(sampleRate)));
    JST_CHECK(SetSignalAxes(frame, {.sample = Index{0}}));

    frameState = std::make_shared<Atsc3FrameState>();
    JST_CHECK(frame.setDerivedAttribute("phaseIncrement", [state = frameState]() -> std::any {
        return state->phaseIncrement.load(std::memory_order_relaxed);
    }));
    JST_CHECK(frame.setDerivedAttribute("restartCount", [state = frameState]() -> std::any {
        return state->restartCount.load(std::memory_order_relaxed);
    }));
    outputs()["frame"].produced(name(), "frame", frame);

    locked.publish(false);
    carrierOffset.publish(0.0f);
    preambleFftSize.publish(0);
    preambleGuardInterval.publish(0);
    preamblePilotSpacing.publish(0);
    l1BasicMode.publish(0);
    reservedPreamble.publish(false);

    return Result::SUCCESS;
}

std::optional<Parser::Map> Atsc3FrameSyncImpl::publishPreamble(const U64 structure) {
    if (structure >= kPreambleStructures.size() * kBasicModes) {
        preambleFftSize.publish(0);
        preambleGuardInterval.publish(0);
        preamblePilotSpacing.publish(0);
        l1BasicMode.publish(0);
        reservedPreamble.publish(true);
        return std::nullopt;
    }

    const PreambleStructure& preamble = kPreambleStructures[structure / kBasicModes];
    const U64 mode = structure % kBasicModes + 1;
    preambleFftSize.publish(preamble.fftSize);
    preambleGuardInterval.publish(preamble.guardInterval);
    preamblePilotSpacing.publish(preamble.pilotSpacing);
    l1BasicMode.publish(mode);
    reservedPreamble.publish(false);

    return Parser::Map{
        {"preambleFftSize", preamble.fftSize},
        {"preambleGuardInterval", preamble.guardInterval},
        {"preamblePilotSpacing", preamble.pilotSpacing},
        {"l1BasicMode", mode},
    };
}

Result Atsc3FrameSyncImpl::notifyLayout(const std::optional<Parser::Map>& layout) {
    if (!layout) {
        layoutCandidate.clear();
        layoutFrames = 0;
        return Result::SUCCESS;
    }

    layoutFrames = (*layout == layoutCandidate) ? layoutFrames + 1 : 1;
    layoutCandidate = *layout;
    if (layoutFrames < kStableFrames || layoutCandidate == layoutNotified) {
        return Result::SUCCESS;
    }

    for (const auto& [key, value] : layoutCandidate) {
        JST_CHECK(notifyBlock(key, value));
    }
    layoutNotified = layoutCandidate;

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
