#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <limits>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kKernelName = "unpad_samurai";
constexpr const char* kKernelSource = R"samurai(
(kernel unpad_samurai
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

struct UnpadImplNativeSamurai : public UnpadImpl,
                                public SamuraiRuntimeContext,
                                public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    Result computeSubmit(void* submitContext) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Samurai::SpecMap specs;
};

Result UnpadImplNativeSamurai::validate() {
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
    if (blockCount > kMaxGridSizeX) {
        JST_ERROR("[MODULE_UNPAD_SAMURAI] Tensor size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result UnpadImplNativeSamurai::create() {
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

Result UnpadImplNativeSamurai::computeInitialize() {
    JST_CHECK(createKernel(kKernelName, kKernelSource, specs));
    kernelCreated = true;
    return Result::SUCCESS;
}

Result UnpadImplNativeSamurai::computeSubmit(void* submitContext) {
    const U64 elementCount = input.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const Tensor& liveInput = inputs().at("padded").tensor;
    // unpadAxisSize + size == inputAxisSize > 0, so at least one output is non-empty and offset-0.
    const Tensor* unpadArg = outputUnpadded.size() > 0 ? &outputUnpadded : &outputPad;
    const Tensor* padArg = outputPad.size() > 0 ? &outputPad : &outputUnpadded;
    const UnpadScalars scalars{liveInput.offset()};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return scheduleKernel(kKernelName, submitContext, grid,
                          {&liveInput, unpadArg, padArg},
                          &scalars, sizeof(scalars));
}

Result UnpadImplNativeSamurai::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(destroyKernel(kKernelName));
    }
    kernelCreated = false;
    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(UnpadImplNativeSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(UnpadImplNativeSamurai, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
