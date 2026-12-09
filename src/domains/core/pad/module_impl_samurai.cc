#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <limits>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kPadKernelName = "pad_kernel";
constexpr const char* kPadKernelSource = R"samurai(
(kernel pad_kernel
  (workgroup 256 1 1)
  (spec (N U64) (IN_AXIS U64) (OUT_AXIS U64) (INNER U64) (IS_COMPLEX Bool) (T Type))
  (params
    (in       (Buf T))
    (out      (MutBuf T))
    (offsetIn U64))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((inner (% idx INNER))
            (tmp (/ idx INNER))
            (ax (% tmp OUT_AXIS))
            (outer (/ tmp OUT_AXIS)))
        (when (< ax IN_AXIS)
          (let ((inIdx (+ offsetIn (+ (* (+ (* outer IN_AXIS) ax) INNER) inner))))
            (store out idx (load in inIdx))))
        (when (>= ax IN_AXIS)
          (when-const (== IS_COMPLEX 0)
            (store out idx 0.0f))
          (when-const (== IS_COMPLEX 1)
            (store out idx (cf32 0.0f 0.0f))))))))
)samurai";

struct PadScalars {
    U64 offsetIn;
};

}  // namespace

template<DeviceType D>
struct PadImplSamurai : public PadImpl,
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
Result PadImplSamurai<D>::validate() {
    JST_CHECK(PadImpl::validate());

    if (!inputs().contains("unpadded")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("unpadded").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_PAD_SAMURAI] Unsupported data type '{}'.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const U64 outputElementCount =
        validatedOutputSizeBytes / static_cast<U64>(DataTypeSize(inputTensor.dtype()));
    const U64 blockCount = outputElementCount / kThreadsPerBlock +
                           (outputElementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_PAD_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result PadImplSamurai<D>::create() {
    JST_CHECK(PadImpl::create());

    U64 innerSize = 1;
    for (U64 d = resolvedAxis + 1; d < input.rank(); ++d) {
        innerSize *= input.shape(d);
    }

    specs = {
        {"N", output.size()},
        {"IN_AXIS", inputAxisSize},
        {"OUT_AXIS", outputAxisSize},
        {"INNER", innerSize},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result PadImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kPadKernelName, kPadKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result PadImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const PadScalars scalars{input.offset()};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kPadKernelName, handle, grid, {&input, &output},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result PadImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kPadKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(PadImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(PadImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(PadImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
