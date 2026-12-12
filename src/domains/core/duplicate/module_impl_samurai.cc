#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <string>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kDuplicateStridedKernelName = "duplicate_strided";

U64 SelectWordSize(const Tensor& input) {
    const U64 candidate = std::min(input.elementSize(), static_cast<U64>(sizeof(U64)));
    if (candidate > 1 && (input.elementSize() % candidate == 0) &&
        (input.offsetBytes() % candidate == 0)) {
        return candidate;
    }
    return 1;
}

DataType WordType(const U64 wordSize) {
    switch (wordSize) {
        case 1: return DataType::U8;
        case 2: return DataType::U16;
        case 4: return DataType::U32;
        default: return DataType::U64;
    }
}

constexpr const char* kDuplicateStridedKernelSource = R"samurai(
(kernel duplicate_strided
  (workgroup 256 1 1)
  (spec (W Type))
  (params
    (input           (Buf W))
    (output          (MutBuf W))
    (elementCount    U64)
    (wordsPerElement U64)
    (offsetWords     U64)
    (rank            I32)
    (shape           (Buf U64))
    (stride          (Buf U64)))
  (let ((idx gid.x))
    (when (< idx elementCount)
      (let ((remaining idx)
            (sourceIndex 0u64))
        (for (k 0 rank)
          (let ((axis (- (- rank 1) k))
                (dim (load shape axis))
                (coord (% remaining dim)))
            (set! remaining (/ remaining dim))
            (+= sourceIndex (* coord (load stride axis)))))
        (let ((srcBase (+ offsetWords (* sourceIndex wordsPerElement)))
              (dstBase (* idx wordsPerElement)))
          (for (w 0u64 wordsPerElement)
            (store output (+ dstBase w) (load input (+ srcBase w)))))))))
)samurai";

struct DuplicateScalars {
    U64 elementCount;
    U64 wordsPerElement;
    U64 offsetWords;
    I32 rank;
};

}  // namespace

template<DeviceType D>
struct DuplicateImplSamurai : public DuplicateImpl,
                              public SamuraiRuntimeContext<D>,
                              public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    void computePlan(Samurai::Plan& plan) const override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    bool requiresKernel = false;
    bool kernelCreated = false;
    U64 wordSize = 1;
    Tensor shapeTensor;
    Tensor strideTensor;
    Samurai::SpecMap specs;

    bool requiresKernelFor(const Tensor& tensor) const;
    Result createTables();
};

template<DeviceType D>
bool DuplicateImplSamurai<D>::requiresKernelFor(const Tensor& tensor) const {
    const U64 alignment = this->copyAlignment();
    return !tensor.contiguous() ||
           tensor.sizeBytes() != tensor.buffer().sizeBytes() ||
           (alignment > 1 && (tensor.sizeBytes() % alignment != 0));
}

template<DeviceType D>
Result DuplicateImplSamurai<D>::validate() {
    const auto previousTargetDevice = validatedTargetDevice;
    JST_CHECK(DuplicateImpl::validate());

    if (inputs().contains("buffer")) {
        const Tensor& inputTensor = inputs().at("buffer").tensor;
        const bool needsKernel = inputTensor.validShape() && inputTensor.size() > 0 &&
                                 requiresKernelFor(inputTensor);
        const U64 blockCount = inputTensor.size() / kThreadsPerBlock +
                               (inputTensor.size() % kThreadsPerBlock != 0);
        if (needsKernel && blockCount > this->maxGridSize().x) {
            JST_ERROR("[MODULE_DUPLICATE_SAMURAI] Tensor size exceeds device grid limit.");
            validatedTargetDevice = previousTargetDevice;
            return Result::ERROR;
        }
    }

    if (validatedTargetDevice == DeviceType::CPU ||
        validatedTargetDevice == device()) {
        return Result::SUCCESS;
    }

#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) && !defined(JST_OS_WINDOWS)
    if (device() == DeviceType::CUDA && validatedTargetDevice == DeviceType::Vulkan) {
        return Result::SUCCESS;
    }
#endif
#if defined(JETSTREAM_BACKEND_CUDA_AVAILABLE) && !defined(JST_OS_WINDOWS)
    if (device() == DeviceType::Vulkan && validatedTargetDevice == DeviceType::CUDA) {
        if (StringToResidency(candidate()->residency) == Residency::Device) {
            return Result::SUCCESS;
        }
        JST_ERROR("[MODULE_DUPLICATE_SAMURAI] Vulkan-to-CUDA duplicate requires residency='device' (got '{}').",
                  candidate()->residency);
        validatedTargetDevice = previousTargetDevice;
        return Result::ERROR;
    }
#endif

    JST_ERROR("[MODULE_DUPLICATE_SAMURAI] Cannot map {} output to a {} input.",
              validatedTargetDevice, device());
    validatedTargetDevice = previousTargetDevice;

    return Result::ERROR;
}

template<DeviceType D>
Result DuplicateImplSamurai<D>::create() {
    if (device() == DeviceType::Vulkan && validatedTargetDevice == DeviceType::CPU) {
        input = inputs().at("buffer").tensor;

        Buffer::Config stagingConfig{};
        stagingConfig.residency = Residency::Shared;
        Tensor newStaging;
        JST_CHECK(newStaging.create(device(), input.dtype(), input.shape(), stagingConfig));
        JST_CHECK(newStaging.propagateAttributes(input));

        Tensor newOutput;
        JST_CHECK(newOutput.create(DeviceType::CPU, newStaging));
        JST_CHECK(newOutput.propagateAttributes(input));

        staging = std::move(newStaging);
        output = std::move(newOutput);

        outputs()["buffer"].produced(name(), "buffer", output);
        return createTables();
    }

    JST_CHECK(DuplicateImpl::create());

    return createTables();
}

template<DeviceType D>
Result DuplicateImplSamurai<D>::createTables() {
    requiresKernel = requiresKernelFor(input);

    if (!requiresKernel) {
        return Result::SUCCESS;
    }

    const Shape metadataShape = {static_cast<U64>(input.rank())};
    Tensor shapeCpu;
    Tensor strideCpu;
    JST_CHECK(shapeCpu.create(DeviceType::CPU, DataType::U64, metadataShape));
    JST_CHECK(strideCpu.create(DeviceType::CPU, DataType::U64, metadataShape));

    auto* shapeData = shapeCpu.data<U64>();
    auto* strideData = strideCpu.data<U64>();
    for (Index axis = 0; axis < input.rank(); ++axis) {
        shapeData[axis] = input.shape(axis);
        strideData[axis] = input.stride(axis);
    }

    Buffer::Config metadataConfig{};
    metadataConfig.residency = Residency::Shared;
    JST_CHECK(shapeTensor.create(device(), DataType::U64, metadataShape, metadataConfig));
    JST_CHECK(strideTensor.create(device(), DataType::U64, metadataShape, metadataConfig));
    JST_CHECK(shapeTensor.copyFrom(shapeCpu));
    JST_CHECK(strideTensor.copyFrom(strideCpu));

    wordSize = SelectWordSize(input);
    specs = {
        {"W", WordType(wordSize)},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result DuplicateImplSamurai<D>::computeInitialize() {
    if (!requiresKernel) {
        return Result::SUCCESS;
    }

    JST_CHECK(this->createKernel(kDuplicateStridedKernelName, kDuplicateStridedKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
void DuplicateImplSamurai<D>::computePlan(Samurai::Plan& plan) const {
    if (!requiresKernel || input.size() == 0) {
        return;
    }

    const DuplicateScalars scalars{
        input.size(),
        input.elementSize() / wordSize,
        input.offsetBytes() / wordSize,
        static_cast<I32>(input.rank()),
    };

    const Extent3D<U64> grid = {
        (input.size() + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    plan.dispatch(kDuplicateStridedKernelName, grid, {&input, &staging, &shapeTensor, &strideTensor}, scalars);
}

template<DeviceType D>
Result DuplicateImplSamurai<D>::computeSubmit(const Handle& handle) {
    if (input.size() == 0) {
        return Result::SUCCESS;
    }

    return staging.copyFrom(input, handle);
}

template<DeviceType D>
Result DuplicateImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kDuplicateStridedKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(DuplicateImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(DuplicateImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(DuplicateImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
