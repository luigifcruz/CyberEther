#include <algorithm>
#include <limits>

#include <jetstream/memory/macros.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct OnesTensorImplNativeCpu : public OnesTensorImpl,
                                 public NativeCpuRuntimeContext,
                                 public Scheduler::Context {
 public:
    Result validate() final;
    Result computeSubmit() override;

 protected:
    Result fillOutput() override;
};

Result OnesTensorImplNativeCpu::validate() {
    JST_CHECK(OnesTensorImpl::validate());

    U64 alignedOutputSize = 0;
    if (!detail::CheckedPageAlignedSize(validatedOutputSizeBytes, alignedOutputSize) ||
        alignedOutputSize > std::numeric_limits<std::size_t>::max()) {
        JST_ERROR("[MODULE_ONES_TENSOR_NATIVE_CPU] Output allocation size is too large.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result OnesTensorImplNativeCpu::fillOutput() {
    if (output.dtype() == DataType::F32) {
        std::fill(output.data<F32>(), output.data<F32>() + output.size(), 1.0f);
    } else if (output.dtype() == DataType::CF32) {
        std::fill(output.data<CF32>(), output.data<CF32>() + output.size(), CF32(1.0f, 0.0f));
    } else if (output.dtype() == DataType::F64) {
        std::fill(output.data<F64>(), output.data<F64>() + output.size(), 1.0);
    } else if (output.dtype() == DataType::CF64) {
        std::fill(output.data<CF64>(), output.data<CF64>() + output.size(), CF64(1.0, 0.0));
    } else {
        JST_ERROR("[MODULE_ONES_TENSOR_NATIVE_CPU] Unsupported data type '{}'.", output.dtype());
        return Result::ERROR;
    }
    return Result::SUCCESS;
}

Result OnesTensorImplNativeCpu::computeSubmit() {
    return fillOutput();
}

JST_REGISTER_MODULE(OnesTensorImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
