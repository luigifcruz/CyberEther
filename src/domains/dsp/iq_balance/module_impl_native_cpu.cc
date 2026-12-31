#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

void BalanceLane(const CF32* samples,
                 CF32* output,
                 const U64 count,
                 const U64 inputStride,
                 const U64 outputStride,
                 const CF64 image) {
    if (image == CF64{}) {
        if (inputStride == 1 && outputStride == 1) {
            std::copy_n(samples, count, output);
        } else {
            for (U64 index = 0; index < count; ++index) {
                output[index * outputStride] = samples[index * inputStride];
            }
        }
        return;
    }

    const F64 scale = 1.0 / (1.0 - std::norm(image));
    const F32 iGain = static_cast<F32>((1.0 - image.real()) * scale);
    const F32 qGain = static_cast<F32>((1.0 + image.real()) * scale);
    const F32 crossGain = static_cast<F32>(-image.imag() * scale);
    for (U64 index = 0; index < count; ++index) {
        const F32 i = samples[index * inputStride].real();
        const F32 q = samples[index * inputStride].imag();
        output[index * outputStride] = {iGain * i + crossGain * q, qGain * q + crossGain * i};
    }
}

}  // namespace

struct IqBalanceImplNativeCpu : public IqBalanceImpl,
                                public NativeCpuRuntimeContext,
                                public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result computeSubmit() override;

 private:
    struct ImageHistory {
        CF64 mean{};
        U64 weight = 0;
    };

    CF64 estimateImage(const CF32* samples, ImageHistory& history) const;

    std::vector<ImageHistory> histories;
};

Result IqBalanceImplNativeCpu::validate() {
    JST_CHECK(IqBalanceImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (inputTensor.validShape() && inputTensor.size() > 0 && inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_IQ_BALANCE_NATIVE_CPU] Unsupported 'signal' data type: {}.", inputTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result IqBalanceImplNativeCpu::create() {
    JST_CHECK(IqBalanceImpl::create());
    histories.assign(laneCount, {});

    return Result::SUCCESS;
}

Result IqBalanceImplNativeCpu::computeSubmit() {
    const CF32* samples = input.data<CF32>();
    CF32* balanced = output.data<CF32>();

    for (U64 lane = 0; lane < laneCount; ++lane) {
        U64 coordinates = lane;
        U64 inputOffset = 0;
        U64 outputOffset = 0;
        for (Index axis = input.rank(); axis-- > 0;) {
            if (axis == sampleAxis) {
                continue;
            }
            const U64 coordinate = coordinates % input.shape(axis);
            coordinates /= input.shape(axis);
            inputOffset += coordinate * input.stride(axis);
            outputOffset += coordinate * output.stride(axis);
        }

        CF64 image{};
        if (detectionThreshold < kMaximumCircularity) {
            image = estimateImage(samples + inputOffset, histories[lane]);
        }
        BalanceLane(samples + inputOffset,
                    balanced + outputOffset,
                    sampleCount,
                    input.stride(sampleAxis),
                    output.stride(sampleAxis),
                    image);
    }

    return Result::SUCCESS;
}

CF64 IqBalanceImplNativeCpu::estimateImage(const CF32* samples, ImageHistory& history) const {
    const U64 stride = input.stride(sampleAxis);
    const F64 referenceI = samples[0].real();
    const F64 referenceQ = samples[0].imag();
    F64 sumI = 0.0;
    F64 sumQ = 0.0;
    F64 ii = 0.0;
    F64 qq = 0.0;
    F64 iq = 0.0;
    for (U64 index = 0; index < sampleCount; ++index) {
        const F64 i = samples[index * stride].real() - referenceI;
        const F64 q = samples[index * stride].imag() - referenceQ;
        sumI += i;
        sumQ += q;
        ii += i * i;
        qq += q * q;
        iq += i * q;
    }

    const F64 size = static_cast<F64>(sampleCount);
    ii -= sumI * sumI / size;
    qq -= sumQ * sumQ / size;
    iq -= sumI * sumQ / size;

    F64 threshold = detectionThreshold;
    F64 power = ii + qq;
    CF64 moment{ii - qq, 2.0 * iq};
    F64 circularity = std::abs(moment) / std::max(power, kTinyPower);
    if (historyLimit > 1 && power > kTinyPower && circularity > 0.0 && circularity <= threshold) {
        const CF64 current = moment / power;
        if ((current * std::conj(history.mean)).real() <= 0.0) {
            history = {};
        }
        history.weight = std::min(history.weight + 1, historyLimit);
        history.mean += (current - history.mean) / static_cast<F64>(history.weight);
        if (history.weight == 1 || std::norm(current - history.mean) >= std::norm(current)) {
            return {};
        }
        moment = history.mean;
        power = 1.0;
        circularity = std::abs(moment);
        threshold /= std::sqrt(static_cast<F64>(history.weight));
    } else {
        history = {};
    }

    if (!(power > kTinyPower && circularity > threshold && circularity < kMaximumCircularity)) {
        return {};
    }

    return moment / (power * (1.0 + std::sqrt(1.0 - circularity * circularity)));
}

JST_REGISTER_MODULE(IqBalanceImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
