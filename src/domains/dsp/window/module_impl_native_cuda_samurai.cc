#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kWindowKernelName = "window_samurai";
constexpr const char* kWindowKernelSource = R"samurai(
(kernel window_samurai
  (workgroup 256 1 1)
  (spec (N U64) (INV_DENOM F64))
  (params
    (output (MutBuf CF32)))
  (let ((idx gid.x))
    (when (< idx N)
      (when-const (== N 1)
        (store output idx (cf32 1.0f 0.0f)))
      (when-const (> N 1)
        (let ((angle (* (cast F32 idx) INV_DENOM))
              (tap (+ (- 0.42f (* 0.50f (cos angle)))
                      (* 0.08f (cos (* 2.0f angle))))))
          (store output idx (cf32 tap 0.0f)))))))
)samurai";

}  // namespace

struct WindowImplNativeCudaSamurai : public WindowImpl,
                                     public NativeCudaRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result create() final;
    Result computeInitialize() override;
    Result computeSubmit(const cudaStream_t& stream) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Samurai::SpecMap specs;
};

Result WindowImplNativeCudaSamurai::create() {
    JST_CHECK(WindowImpl::create());
    const U64 n = output.size();
    const F64 invDenom = (n > 1) ? (2.0 * JST_PI / static_cast<F64>(n - 1)) : 0.0;
    specs = {
        {"N", n},
        {"INV_DENOM", invDenom},
    };
    return Result::SUCCESS;
}

Result WindowImplNativeCudaSamurai::computeInitialize() {
    JST_CHECK(createKernelFromSamurai(kWindowKernelName, kWindowKernelSource, specs));
    kernelCreated = true;
    return Result::SUCCESS;
}

Result WindowImplNativeCudaSamurai::computeSubmit(const cudaStream_t& stream) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    auto* outputBase = static_cast<std::uint8_t*>(output.buffer().data());
    if (!outputBase) {
        JST_ERROR("[MODULE_WINDOW_SAMURAI] Missing output device buffer.");
        return Result::ERROR;
    }

    void* outputData = outputBase + output.offsetBytes();
    void* arguments[] = {&outputData};

    const Extent3D<U64> block = {kThreadsPerBlock, 1, 1};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return scheduleKernel(kWindowKernelName, stream, grid, block, arguments);
}

Result WindowImplNativeCudaSamurai::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(destroyKernel(kWindowKernelName));
    }
    kernelCreated = false;
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(WindowImplNativeCudaSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");

}  // namespace Jetstream::Modules
