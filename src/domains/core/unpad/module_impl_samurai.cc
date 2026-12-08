#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <limits>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kUnpadKernelName = "unpad_kernel";
constexpr const char* kUnpadKernelSource = R"samurai(
(kernel unpad_kernel
  (workgroup 256 1 1)
  (spec (N U64) (IN_AXIS U64) (UNPAD_AXIS U64) (PAD_AXIS U64) (INNER U64) (T Type))
  (params
    (in       (Buf T))
    (outUnpad (MutBuf T))
    (outPad   (MutBuf T))
    (offsetIn U64))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((inner (% idx INNER))
            (tmp (/ idx INNER))
            (ax (% tmp IN_AXIS))
            (outer (/ tmp IN_AXIS))
            (val (load in (+ offsetIn idx))))
        (if (< ax UNPAD_AXIS)
          (when-const (> UNPAD_AXIS 0)
            (let ((dstIdx (+ (* (+ (* outer UNPAD_AXIS) ax) INNER) inner)))
              (store outUnpad dstIdx val)))
          (when-const (> PAD_AXIS 0)
            (let ((padAx (- ax UNPAD_AXIS))
                  (dstIdx (+ (* (+ (* outer PAD_AXIS) padAx) INNER) inner)))
              (store outPad dstIdx val))))))))
)samurai";

struct UnpadScalars {
    U64 offsetIn;
};

}  // namespace

template<DeviceType D>
struct UnpadImplSamurai : public UnpadImpl,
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
Result UnpadImplSamurai<D>::validate() {
    JST_CHECK(UnpadImpl::validate());

    if (!inputs().contains("padded")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("padded").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_UNPAD_SAMURAI] Unsupported data type '{}'.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const U64 elementCount = inputTensor.size();
    const U64 blockCount = elementCount / kThreadsPerBlock +
                           (elementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_UNPAD_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result UnpadImplSamurai<D>::create() {
    JST_CHECK(UnpadImpl::create());

    U64 innerSize = 1;
    for (U64 d = resolvedAxis + 1; d < input.rank(); ++d) {
        innerSize *= input.shape(d);
    }

    specs = {
        {"N", input.size()},
        {"IN_AXIS", inputAxisSize},
        {"UNPAD_AXIS", unpadAxisSize},
        {"PAD_AXIS", size},
        {"INNER", innerSize},
        {"T", input.dtype()},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result UnpadImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kUnpadKernelName, kUnpadKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result UnpadImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = input.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    // unpadAxisSize + size == inputAxisSize > 0, so at least one output is non-empty and offset-0.
    const Tensor* unpadArg = outputUnpadded.size() > 0 ? &outputUnpadded : &outputPad;
    const Tensor* padArg = outputPad.size() > 0 ? &outputPad : &outputUnpadded;
    const UnpadScalars scalars{input.offset()};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kUnpadKernelName, handle, grid,
                                {&input, unpadArg, padArg},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result UnpadImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kUnpadKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(UnpadImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(UnpadImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(UnpadImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
