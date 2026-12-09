#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <cmath>
#include <numbers>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr F64 kTwoPi = 2.0 * std::numbers::pi;

CF32 Rotation(const F64 phase) {
    return {static_cast<F32>(std::cos(phase)), static_cast<F32>(std::sin(phase))};
}

}  // namespace

struct OfdmSyncImplNativeCpu : public OfdmSyncImpl,
                               public NativeCpuRuntimeContext,
                               public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    std::vector<CF32> sampleRotations;
};

Result OfdmSyncImplNativeCpu::validate() {
    JST_CHECK(OfdmSyncImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& signalTensor = inputs().at("signal").tensor;
    if (signalTensor.validShape() && signalTensor.size() > 0 && signalTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_OFDM_SYNC_NATIVE_CPU] Unsupported 'signal' data type: {}.", signalTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result OfdmSyncImplNativeCpu::create() {
    JST_CHECK(OfdmSyncImpl::create());

    sampleRotations.resize(fftSize);

    return Result::SUCCESS;
}

Result OfdmSyncImplNativeCpu::computeSubmit() {
    Phases phases;
    JST_CHECK(readPhases(phases));

    for (U64 sample = 0; sample < fftSize; ++sample) {
        const F32 sign = (fftShift && (sample & 1u)) ? -1.0f : 1.0f;
        sampleRotations[sample] = sign * Rotation(phases.sampleStep * static_cast<F64>(sample));
    }

    const CF32* samples = signal.data<CF32>();
    CF32* allSymbols = symbols.data<CF32>();
    for (U64 symbol = 0; symbol < symbolCount; ++symbol) {
        const CF32 symbolRotation = Rotation(std::remainder(phases.base + static_cast<F64>(symbol) * phases.symbolStep,
                                                            kTwoPi));
        const CF32* body = samples + startOffset + symbol * symbolStride + guardInterval;
        CF32* output = allSymbols + symbol * fftSize;
        for (U64 sample = 0; sample < fftSize; ++sample) {
            output[sample] = body[sample] * (sampleRotations[sample] * symbolRotation);
        }
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(OfdmSyncImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
