#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <string>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kAmplitudeField = 0;
constexpr U64 kInterceptField = 1;
constexpr U64 kSlopeField = 2;
constexpr U64 kGainField = 3;
constexpr F32 kMinimumPower = 1e-30f;

Result RequireDataType(const TensorMap& inputs, const std::string& name, const DataType expected) {
    if (!inputs.contains(name)) {
        return Result::SUCCESS;
    }

    const Tensor& tensor = inputs.at(name).tensor;
    if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != expected) {
        JST_ERROR("[MODULE_PILOT_EQUALIZER_NATIVE_CPU] Unsupported '{}' data type: {}.", name, tensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

}  // namespace

struct PilotEqualizerImplNativeCpu : public PilotEqualizerImpl,
                                     public NativeCpuRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result validate() final;

    Result computeSubmit() override;
};

Result PilotEqualizerImplNativeCpu::validate() {
    JST_CHECK(PilotEqualizerImpl::validate());

    JST_CHECK(RequireDataType(inputs(), "spectra", DataType::CF32));
    JST_CHECK(RequireDataType(inputs(), "channel", DataType::CF32));
    JST_CHECK(RequireDataType(inputs(), "cellMap", DataType::U32));
    JST_CHECK(RequireDataType(inputs(), "symbolCorrection", DataType::F32));

    return Result::SUCCESS;
}

Result PilotEqualizerImplNativeCpu::computeSubmit() {
    const CF32* allSpectra = spectra.data<CF32>();
    const CF32* responses = channel.data<CF32>();
    const U32* entries = cellMap.data<U32>();
    const F32* corrections = hasSymbolCorrection ? symbolCorrection.data<F32>() : nullptr;
    CF32* allCells = cells.data<CF32>();
    F32* allReliability = reliability.data<F32>();

    const F32 halfSpan = 0.5f * static_cast<F32>(activeCarriers - 1);
    const F32 inverseCarriers = 1.0f / static_cast<F32>(activeCarriers);

    for (U64 cell = 0; cell < cellCount; ++cell) {
        const U64 symbol = entries[cell] >> kCarrierBits;
        const U64 carrier = entries[cell] & kCarrierMask;
        if (symbol >= symbolCount || carrier >= activeCarriers) {
            allCells[cell] = {0.0f, 0.0f};
            allReliability[cell] = 0.0f;
            continue;
        }

        const CF32 value = allSpectra[symbol * fftSize + activeStart + carrier];
        const CF32 response = responses[carrier];
        CF32 divisor = response;
        F32 gain = 1.0f;

        if (corrections != nullptr) {
            const F32* row = corrections + symbol * kCorrectionFields;
            const F32 position = (static_cast<F32>(carrier) - halfSpan) * inverseCarriers;
            const F32 phase = row[kInterceptField] + row[kSlopeField] * position;
            divisor *= row[kAmplitudeField] * CF32(std::cos(phase), std::sin(phase));
            gain = row[kGainField];
        }

        const F32 power = std::norm(divisor);
        const F32 reliability = std::norm(response) * gain;
        if (!std::isfinite(power) || power < kMinimumPower || !std::isfinite(reliability)) {
            allCells[cell] = {0.0f, 0.0f};
            allReliability[cell] = 0.0f;
            continue;
        }

        allCells[cell] = value * std::conj(divisor) / power;
        allReliability[cell] = reliability;
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(PilotEqualizerImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
