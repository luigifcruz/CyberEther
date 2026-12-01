#include <jetstream/module_context.hh>
#include <jetstream/memory/macros.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <limits>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kOnesTensorKernelName = "ones_tensor_samurai";
constexpr const char* kOnesTensorKernelSource = R"samurai(
(kernel ones_tensor_samurai
  (workgroup 256 1 1)
  (spec (N U64) (T Type))
  (params
    (output (MutBuf T)))
  (let ((idx gid.x))
    (when (< idx N)
      (store output idx (cast T 1.0f)))))
)samurai";

}  // namespace

struct OnesTensorImplNativeCudaSamurai : public OnesTensorImpl,
                                         public NativeCudaRuntimeContext,
                                         public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    Result computeSubmit(const cudaStream_t& stream) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Samurai::SpecMap specs;
};

Result OnesTensorImplNativeCudaSamurai::validate() {
    JST_CHECK(OnesTensorImpl::validate());

    U64 alignedOutputSize = 0;
    if (!detail::CheckedPageAlignedSize(validatedOutputSizeBytes, alignedOutputSize)) {
        JST_ERROR("[MODULE_ONES_TENSOR_SAMURAI] Output allocation size is too large.");
        return Result::ERROR;
    }

    const U64 blockCount = validatedElementCount / kThreadsPerBlock +
                           (validatedElementCount % kThreadsPerBlock != 0);
    if (blockCount > kMaxGridSizeX) {
        JST_ERROR("[MODULE_ONES_TENSOR_SAMURAI] Tensor size exceeds CUDA grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result OnesTensorImplNativeCudaSamurai::create() {
    JST_CHECK(OnesTensorImpl::create());
    specs = {
        {"N", output.size()},
        {"T", output.dtype()},
    };
    return Result::SUCCESS;
}

Result OnesTensorImplNativeCudaSamurai::computeInitialize() {
    JST_CHECK(createKernelFromSamurai(kOnesTensorKernelName, kOnesTensorKernelSource, specs));
    kernelCreated = true;
    return Result::SUCCESS;
}

Result OnesTensorImplNativeCudaSamurai::computeSubmit(const cudaStream_t& stream) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    auto* outputBase = static_cast<std::uint8_t*>(output.buffer().data());
    if (!outputBase) {
        JST_ERROR("[MODULE_ONES_TENSOR_SAMURAI] Missing output device buffer.");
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
    return scheduleKernel(kOnesTensorKernelName, stream, grid, block, arguments);
}

Result OnesTensorImplNativeCudaSamurai::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(destroyKernel(kOnesTensorKernelName));
    }
    kernelCreated = false;
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(OnesTensorImplNativeCudaSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");

}  // namespace Jetstream::Modules
