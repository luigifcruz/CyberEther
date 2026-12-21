#include <algorithm>
#include <cmath>
#include <limits>

#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct FrameImplNativeCpu : public FrameImpl,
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

Result FrameImplNativeCpu::validate() {
    JST_CHECK(FrameImpl::validate());

    for (const auto& [port, link] : inputs()) {
        const Tensor& tensor = link.tensor;
        if (!tensor.validShape() || tensor.size() == 0) {
            continue;
        }
        if (tensor.dtype() != DataType::F32) {
            JST_ERROR("[MODULE_FRAME_NATIVE_CPU] Unsupported input data type on '{}': {}.", port, tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result FrameImplNativeCpu::create() {
    JST_CHECK(FrameImpl::create());
    return Result::SUCCESS;
}

Result FrameImplNativeCpu::presentInitialize() {
    return createPresent();
}

Result FrameImplNativeCpu::presentCapture() {
    return capture();
}

Result FrameImplNativeCpu::presentSubmit() {
    return present();
}

Result FrameImplNativeCpu::computeSubmit() {
    updateFrameFlag = true;
    stageAnnotations();

    for (auto& layer : layers) {
        std::copy_n(layer.input.data<F32>(), layer.pendingPixels.size(), layer.pendingPixels.begin());
    }

    if (!autoRange) {
        return Result::SUCCESS;
    }

    const auto& base = layers.front();
    const F32* data = base.pendingPixels.data();
    const U64 count = base.pendingPixels.size();
    const U64 channels = base.channels;
    const U64 colorChannels = (channels == 4) ? 3 : channels;

    F32 lower = std::numeric_limits<F32>::infinity();
    F32 upper = -std::numeric_limits<F32>::infinity();

    for (U64 i = 0; i + channels <= count; i += channels) {
        for (U64 c = 0; c < colorChannels; ++c) {
            const F32 value = data[i + c];
            if (!std::isfinite(value)) {
                continue;
            }
            lower = std::min(lower, value);
            upper = std::max(upper, value);
        }
    }

    if (lower <= upper) {
        pendingRange = {lower, upper};
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(FrameImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
