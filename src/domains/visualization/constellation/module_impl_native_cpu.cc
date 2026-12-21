#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/memory/attributes.hh>

#include <algorithm>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr Extent2D<F32> kClippedPoint{2.0f, 2.0f};

}  // namespace

struct ConstellationImplNativeCpu : public ConstellationImpl,
                                    public NativeCpuRuntimeContext,
                                    public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result presentInitialize() override;
    Result presentCapture() override;
    Result presentSubmit() override;
    Result computeSubmit() override;
};

Result ConstellationImplNativeCpu::validate() {
    JST_CHECK(ConstellationImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_CONSTELLATION_NATIVE_CPU] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result ConstellationImplNativeCpu::create() {
    // Create parent.

    JST_CHECK(ConstellationImpl::create());
    return Result::SUCCESS;
}

Result ConstellationImplNativeCpu::presentInitialize() {
    return createPresent();
}

Result ConstellationImplNativeCpu::presentCapture() {
    return capture();
}

Result ConstellationImplNativeCpu::presentSubmit() {
    return present();
}

Result ConstellationImplNativeCpu::computeSubmit() {
    U64 validPointCount = numberOfPoints;
    if (input.rank() == 2) {
        std::optional<U64> packetCount;
        JST_CHECK(ReadAttribute(input, "packetCount", packetCount));
        if (packetCount) {
            validPointCount = std::min(*packetCount, input.shape(0)) * input.shape(1);
        }
    }
    if (validPointCount == 0) {
        return Result::SUCCESS;
    }

    const CF32* inputData = input.data<CF32>();
    samples.assign(inputData, inputData + validPointCount);
    updateSamplesFlag = true;

    return Result::SUCCESS;
}

Result ConstellationImpl::updatePointPositions() {
    if (!shapes) {
        return Result::SUCCESS;
    }

    std::span<Extent2D<F32>> positions;
    JST_CHECK(shapes->getPositions("constellation_points", positions));

    const auto paddingScale = axis ? axis->paddingScale() : Extent2D<F32>{1.0f, 1.0f};
    const Extent2D<F32> pointMargin = {
        kConstellationPointSize * ((2.0f * interaction.scale) / interaction.viewSize.x),
        kConstellationPointSize * ((2.0f * interaction.scale) / interaction.viewSize.y),
    };
    const Extent2D<F32> safeScale = {
        std::max(0.0f, paddingScale.x - pointMargin.x),
        std::max(0.0f, paddingScale.y - pointMargin.y),
    };
    for (U64 i = 0; i < displayedSamples.size(); i++) {
        positions[i] = {
            displayedSamples[i].real() * safeScale.x * interaction.zoom,
            displayedSamples[i].imag() * safeScale.y * interaction.zoom,
        };
    }
    std::ranges::fill(positions.subspan(displayedSamples.size()), kClippedPoint);

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(ConstellationImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
