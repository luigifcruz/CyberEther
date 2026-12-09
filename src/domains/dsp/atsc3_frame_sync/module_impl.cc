#include "module_impl.hh"

#include <any>
#include <bit>
#include <cmath>

namespace Jetstream::Modules {

namespace {

constexpr F64 kMinimumSampleRate = 6144000.0;
constexpr F64 kMaximumSampleRate = 36864000.0;
constexpr U64 kMinimumFftSize = 8192;
constexpr U64 kMaximumFftSize = 32768;

}  // namespace

Result Atsc3FrameSyncImpl::validate() {
    const auto& config = *candidate();

    if (!std::isfinite(config.sampleRate) || config.sampleRate < kMinimumSampleRate ||
        config.sampleRate > kMaximumSampleRate) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Sample rate ({}) must be between {} and {} Hz.",
                  config.sampleRate, kMinimumSampleRate, kMaximumSampleRate);
        return Result::ERROR;
    }

    if (std::fmod(config.sampleRate, static_cast<F64>(kRateStep)) != 0.0) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Sample rate ({}) must be a multiple of {} Hz.",
                  config.sampleRate, kRateStep);
        return Result::ERROR;
    }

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

    if (signalTensor.rank() != 1) {
        JST_ERROR("[MODULE_ATSC3_FRAME_SYNC] Input 'signal' must have rank 1 ({}).", signalTensor.rank());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result Atsc3FrameSyncImpl::define() {
    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("frame"));

    JST_CHECK(defineReadout("locked", [this]() -> std::any { return locked.get(); }));
    JST_CHECK(defineReadout("carrierOffset", [this]() -> std::any { return carrierOffset.get(); }));
    JST_CHECK(defineReadout("preambleFftSize", [this]() -> std::any { return preambleFftSize.get(); }));
    JST_CHECK(defineReadout("preambleGuardInterval", [this]() -> std::any { return preambleGuardInterval.get(); }));
    JST_CHECK(defineReadout("preamblePilotSpacing", [this]() -> std::any { return preamblePilotSpacing.get(); }));
    JST_CHECK(defineReadout("l1BasicMode", [this]() -> std::any { return l1BasicMode.get(); }));

    return Result::SUCCESS;
}

Result Atsc3FrameSyncImpl::create() {
    signal = inputs().at("signal").tensor;
    symbolSamples = fftSize + guardInterval;
    frameSamples = (preambleSymbols + payloadSymbols) * symbolSamples;

    JST_CHECK(frame.create(device(), DataType::CF32, {frameSamples}));
    JST_CHECK(frame.propagateAttributes(signal));

    frameState = std::make_shared<Atsc3FrameState>();
    JST_CHECK(frame.setDerivedAttribute("phaseIncrement", [state = frameState]() -> std::any {
        return state->phaseIncrement.load(std::memory_order_relaxed);
    }));
    outputs()["frame"].produced(name(), "frame", frame);

    locked.publish(false);
    carrierOffset.publish(0.0f);
    preambleFftSize.publish(0);
    preambleGuardInterval.publish(0);
    preamblePilotSpacing.publish(0);
    l1BasicMode.publish(0);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
