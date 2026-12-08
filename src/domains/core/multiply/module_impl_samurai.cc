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
constexpr const char* kMultiplyKernelName = "multiply_kernel";
constexpr const char* kMultiplyKernelSource = R"samurai(
(kernel multiply_kernel
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool) (T Type)
        (SHAPE (Array U64)) (STRIDE_A (Array U64)) (STRIDE_B (Array U64)))
  (params
    (a       (Buf T))
    (b       (Buf T))
    (out     (MutBuf T))
    (offsetA U64)
    (offsetB U64))
  (let ((idx gid.x))
    (when (< idx N)
      (when-const (== CONTIGUOUS 1)
        (store out idx (* (load a (+ offsetA idx)) (load b (+ offsetB idx)))))
      (when-const (== CONTIGUOUS 0)
        (let ((rem idx)
              (ia offsetA)
              (ib offsetB))
          (unroll (axis (- RANK 1) -1 -1)
            (let ((dim (at SHAPE axis))
                  (coord (% rem dim)))
              (set! rem (/ rem dim))
              (+= ia (* coord (at STRIDE_A axis)))
              (+= ib (* coord (at STRIDE_B axis)))))
          (store out idx (* (load a ia) (load b ib))))))))
)samurai";

struct MultiplyScalars {
    U64 offsetA;
    U64 offsetB;
};

}  // namespace

template<DeviceType D>
struct MultiplyImplSamurai : public MultiplyImpl,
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
Result MultiplyImplSamurai<D>::validate() {
    JST_CHECK(MultiplyImpl::validate());

    if (!validatedA.validShape() || !validatedB.validShape() || validatedOutputElementCount == 0) {
        return Result::SUCCESS;
    }

    if (validatedA.dtype() != validatedB.dtype()) {
        JST_ERROR("[MODULE_MULTIPLY_SAMURAI] Input data types '{}' and '{}' do not match.",
                  validatedA.dtype(), validatedB.dtype());
        return Result::ERROR;
    }

    if (validatedA.dtype() != DataType::F32 &&
        validatedA.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_MULTIPLY_SAMURAI] Unsupported data type '{}'.",
                  validatedA.dtype());
        return Result::ERROR;
    }

    const U64 blockCount = validatedOutputElementCount / kThreadsPerBlock +
                           (validatedOutputElementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_MULTIPLY_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result MultiplyImplSamurai<D>::create() {
    JST_CHECK(MultiplyImpl::create());

    const bool bothContiguous = a.contiguous() && b.contiguous() &&
                                a.shape() == c.shape() && b.shape() == c.shape();
    specs = {
        {"N", c.size()},
        {"RANK", static_cast<U64>(c.rank())},
        {"CONTIGUOUS", bothContiguous},
        {"T", c.dtype()},
        {"SHAPE", std::vector<U64>(c.shape().begin(), c.shape().end())},
        {"STRIDE_A", std::vector<U64>(a.stride().begin(), a.stride().end())},
        {"STRIDE_B", std::vector<U64>(b.stride().begin(), b.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result MultiplyImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kMultiplyKernelName, kMultiplyKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result MultiplyImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = c.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const MultiplyScalars scalars{a.offset(), b.offset()};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kMultiplyKernelName, handle, grid, {&a, &b, &c},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result MultiplyImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kMultiplyKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(MultiplyImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(MultiplyImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(MultiplyImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
