#include <jetstream/memory/macros.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <limits>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kOnesTensorKernelName = "ones_tensor_kernel";
constexpr const char* kOnesTensorKernelSource = R"samurai(
(kernel ones_tensor_kernel
  (workgroup 256 1 1)
  (spec (N U64) (T Type))
  (params
    (output (MutBuf T)))
  (let ((idx gid.x))
    (when (< idx N)
      (store output idx (cast T 1.0f)))))
)samurai";

}  // namespace

template<DeviceType D>
struct OnesTensorImplSamurai : public OnesTensorImpl,
                               public SamuraiRuntimeContext<D>,
                               public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result OnesTensorImplSamurai<D>::validate() {
    JST_CHECK(OnesTensorImpl::validate());

    U64 alignedOutputSize = 0;
    if (!detail::CheckedPageAlignedSize(validatedOutputSizeBytes, alignedOutputSize)) {
        JST_ERROR("[MODULE_ONES_TENSOR_SAMURAI] Output allocation size is too large.");
        return Result::ERROR;
    }

    const U64 blockCount = validatedElementCount / kThreadsPerBlock +
                           (validatedElementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_ONES_TENSOR_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result OnesTensorImplSamurai<D>::create() {
    JST_CHECK(OnesTensorImpl::create());
    specs = {
        {"N", output.size()},
        {"T", output.dtype()},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result OnesTensorImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kOnesTensorKernelName, kOnesTensorKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result OnesTensorImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kOnesTensorKernelName, handle, grid, {&output});
}

template<DeviceType D>
Result OnesTensorImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kOnesTensorKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(OnesTensorImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(OnesTensorImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(OnesTensorImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
