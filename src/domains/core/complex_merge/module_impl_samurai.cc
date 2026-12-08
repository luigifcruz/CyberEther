#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kComplexMergeKernelName = "complex_merge_kernel";
constexpr const char* kComplexMergeKernelSource = R"samurai(
(kernel complex_merge_kernel
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool) (POLAR Bool)
        (SHAPE (Array U64)) (STRIDE_A (Array U64)) (STRIDE_B (Array U64)))
  (params
    (a       (Buf F32))
    (b       (Buf F32))
    (out     (MutBuf CF32))
    (offsetA U64)
    (offsetB U64))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((va 0.0f)
            (vb 0.0f))
        (when-const (== CONTIGUOUS 1)
          (set! va (load a (+ offsetA idx)))
          (set! vb (load b (+ offsetB idx))))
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
            (set! va (load a ia))
            (set! vb (load b ib))))
        (when-const (== POLAR 0)
          (store out idx (cf32 va vb)))
        (when-const (== POLAR 1)
          (let ((phase (- vb (* (rint (* vb 0.15915494309189535f)) 6.283185307179586f))))
            (store out idx (cf32 (* va (cos phase)) (* va (sin phase))))))))))
)samurai";

struct ComplexMergeScalars {
    U64 offsetA;
    U64 offsetB;
};

}  // namespace

template<DeviceType D>
struct ComplexMergeImplSamurai : public ComplexMergeImpl,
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
Result ComplexMergeImplSamurai<D>::validate() {
    JST_CHECK(ComplexMergeImpl::validate());

    if (!inputs().contains("a") || !inputs().contains("b")) {
        return Result::SUCCESS;
    }

    const Tensor& candidateA = inputs().at("a").tensor;
    if (!candidateA.validShape() || candidateA.size() == 0) {
        return Result::SUCCESS;
    }

    const U64 elementCount = candidateA.size();
    const U64 blockCount = elementCount / kThreadsPerBlock +
                           (elementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_COMPLEX_MERGE_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result ComplexMergeImplSamurai<D>::create() {
    JST_CHECK(ComplexMergeImpl::create());

    const bool bothContiguous = inputA.contiguous() && inputB.contiguous();
    specs = {
        {"N", output.size()},
        {"RANK", static_cast<U64>(output.rank())},
        {"CONTIGUOUS", bothContiguous},
        {"POLAR", polar},
        {"SHAPE", std::vector<U64>(output.shape().begin(), output.shape().end())},
        {"STRIDE_A", std::vector<U64>(inputA.stride().begin(), inputA.stride().end())},
        {"STRIDE_B", std::vector<U64>(inputB.stride().begin(), inputB.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result ComplexMergeImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kComplexMergeKernelName, kComplexMergeKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result ComplexMergeImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const ComplexMergeScalars scalars{inputA.offset(), inputB.offset()};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kComplexMergeKernelName, handle, grid, {&inputA, &inputB, &output},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result ComplexMergeImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kComplexMergeKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(ComplexMergeImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(ComplexMergeImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(ComplexMergeImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
