#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kMultiplyConstantKernelName = "multiply_constant_kernel";
constexpr const char* kMultiplyConstantKernelSource = R"samurai(
(kernel multiply_constant_kernel
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool) (T Type)
        (SHAPE (Array U64)) (STRIDE (Array U64)))
  (params
    (input       (Buf T))
    (output      (MutBuf T))
    (inputOffset U64)
    (factor      F32))
  (let ((idx gid.x))
    (when (< idx N)
      (when-const (== CONTIGUOUS 1)
        (store output idx (* (load input (+ inputOffset idx)) factor)))
      (when-const (== CONTIGUOUS 0)
        (let ((rem idx)
              (inIdx inputOffset))
          (unroll (axis (- RANK 1) -1 -1)
            (let ((dim (at SHAPE axis))
                  (coord (% rem dim)))
              (set! rem (/ rem dim))
              (+= inIdx (* coord (at STRIDE axis)))))
          (store output idx (* (load input inIdx) factor)))))))
)samurai";

struct MultiplyConstantScalars {
    U64 inputOffset;
    F32 factor;
};

}  // namespace

template<DeviceType D>
struct MultiplyConstantImplSamurai : public MultiplyConstantImpl,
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
Result MultiplyConstantImplSamurai<D>::validate() {
    JST_CHECK(MultiplyConstantImpl::validate());

    if (!inputs().contains("factor")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("factor").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32 &&
        inputTensor.dtype() != DataType::F64 &&
        inputTensor.dtype() != DataType::CF64) {
        JST_ERROR("[MODULE_MULTIPLY_CONSTANT_SAMURAI] Unsupported data type '{}'.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const U64 blockCount = inputTensor.size() / kThreadsPerBlock +
                           (inputTensor.size() % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_MULTIPLY_CONSTANT_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result MultiplyConstantImplSamurai<D>::create() {
    JST_CHECK(MultiplyConstantImpl::create());

    specs = {
        {"N", input.size()},
        {"RANK", static_cast<U64>(input.rank())},
        {"CONTIGUOUS", input.contiguous()},
        {"T", input.dtype()},
        {"SHAPE", std::vector<U64>(input.shape().begin(), input.shape().end())},
        {"STRIDE", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result MultiplyConstantImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kMultiplyConstantKernelName, kMultiplyConstantKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result MultiplyConstantImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const MultiplyConstantScalars scalars{input.offset(), constant};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kMultiplyConstantKernelName, handle, grid, {&input, &output},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result MultiplyConstantImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kMultiplyConstantKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(MultiplyConstantImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(MultiplyConstantImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(MultiplyConstantImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
