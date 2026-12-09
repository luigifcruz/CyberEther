#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <cmath>
#include <complex>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct DabDemodImplNativeCpu : public DabDemodImpl,
                               public NativeCpuRuntimeContext,
                               public Scheduler::Context {
 public:
    Result validate() final;

    Result computeSubmit() override;
};

Result DabDemodImplNativeCpu::validate() {
    JST_CHECK(DabDemodImpl::validate());

    if (!inputs().contains("spectra")) {
        return Result::SUCCESS;
    }

    const Tensor& spectraTensor = inputs().at("spectra").tensor;
    if (spectraTensor.validShape() && spectraTensor.size() > 0 && spectraTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_DAB_DEMOD_NATIVE_CPU] Unsupported 'spectra' data type: {}.", spectraTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DabDemodImplNativeCpu::computeSubmit() {
    CF32* output = symbols.data<CF32>();
    F64 energy = 0.0;
    for (U64 symbol = 0; symbol + 1 < kSymbols; ++symbol) {
        for (U64 carrier = 0; carrier < kCarriers; ++carrier) {
            const U64 bin = carrier + kLowestBin + carrier / kHalfCarriers;
            const CF32 difference = spectra.at<CF32>(symbol + 1, bin) * std::conj(spectra.at<CF32>(symbol, bin));
            const F32 scale = 1.0f / (std::sqrt(std::abs(difference) + kMagnitudeFloor) + kScaleFloor);
            const CF32 value = difference * scale;
            output[symbol * kCarriers + carrier] = value;
            energy += std::norm(value);
        }
    }

    if (!std::isfinite(energy)) {
        energy = 0.0;
        for (U64 index = 0; index < symbols.size(); ++index) {
            const F64 power = std::norm(output[index]);
            if (std::isfinite(power)) {
                energy += power;
            }
        }
    }

    const F32 gain = 1.0f / (static_cast<F32>(std::sqrt(energy / static_cast<F64>(symbols.size()))) + kScaleFloor);
    for (U64 index = 0; index < symbols.size(); ++index) {
        output[index] *= gain;
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(DabDemodImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
