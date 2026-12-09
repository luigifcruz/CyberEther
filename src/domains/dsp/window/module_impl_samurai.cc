#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kWindowKernelName = "window_kernel";
constexpr const char* kWindowKernelSource = R"samurai(
(kernel window_kernel
  (workgroup 256 1 1)
  (spec (N U64) (INV_DENOM F64))
  (params
    (output (MutBuf CF32)))
  (let ((idx gid.x))
    (when (< idx N)
      (when-const (== N 1)
        (store output idx (cf32 1.0f 0.0f)))
      (when-const (> N 1)
        (let ((angle (* (cast F32 idx) (cast F32 INV_DENOM)))
              (tap (+ (- 0.42f (* 0.50f (cos angle)))
                      (* 0.08f (cos (* 2.0f angle))))))
          (store output idx (cf32 tap 0.0f)))))))
)samurai";

}  // namespace

template<DeviceType D>
struct WindowImplSamurai : public WindowImpl,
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
Result WindowImplSamurai<D>::validate() {
    JST_CHECK(WindowImpl::validate());

    const U64 size = candidate()->size;
    const U64 blockCount = size / kThreadsPerBlock + (size % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_WINDOW_SAMURAI] Window size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result WindowImplSamurai<D>::create() {
    JST_CHECK(WindowImpl::create());
    const U64 n = output.size();
    const F64 invDenom = (n > 1) ? (2.0 * JST_PI / static_cast<F64>(n - 1)) : 0.0;
    specs = {
        {"N", n},
        {"INV_DENOM", invDenom},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result WindowImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kWindowKernelName, kWindowKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result WindowImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 n = output.size();
    if (n == 0) {
        return Result::SUCCESS;
    }
    const Extent3D<U64> grid = {
        (n + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kWindowKernelName, handle, grid, {&output});
}

template<DeviceType D>
Result WindowImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kWindowKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(WindowImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(WindowImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(WindowImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
