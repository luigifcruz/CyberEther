#include <algorithm>
#include <string>

#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/scheduler_context.hh>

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

const char* WordTypeName(const U64 wordSize) {
    switch (wordSize) {
        case 1: return "U8";
        case 2: return "U16";
        case 4: return "U32";
        default: return "U64";
    }
}

std::string BuildDuplicateSamuraiSource(const U64 wordSize) {
    const char* wordType = WordTypeName(wordSize);
    return jst::fmt::format(R"samurai(
(kernel duplicate_strided
  (workgroup 256 1 1)
  (params
    (input           (Buf {0}))
    (output          (MutBuf {0}))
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
)samurai", wordType);
}

}  // namespace

struct DuplicateImplNativeCudaSamurai : public DuplicateImpl,
                                        public NativeCudaRuntimeContext,
                                        public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeInitialize() override;
    Result computeSubmit(const cudaStream_t& stream) override;
    Result computeDeinitialize() override;

 private:
    bool requiresKernel = false;
    bool kernelCreated = false;
    U64 wordSize = 1;
    Tensor shapeTensor;
    Tensor strideTensor;
};

Result DuplicateImplNativeCudaSamurai::validate() {
    const auto previousTargetDevice = validatedTargetDevice;
    JST_CHECK(DuplicateImpl::validate());

    if (validatedTargetDevice == DeviceType::CPU ||
        validatedTargetDevice == DeviceType::CUDA) {
        return Result::SUCCESS;
    }

#if defined(JETSTREAM_BACKEND_VULKAN_AVAILABLE) && !defined(JST_OS_WINDOWS)
    if (validatedTargetDevice == DeviceType::Vulkan) {
        return Result::SUCCESS;
    }
#endif

    JST_ERROR("[DUPLICATE_SAMURAI] Cannot map {} output to a CUDA input.",
              validatedTargetDevice);
    validatedTargetDevice = previousTargetDevice;
    return Result::ERROR;
}

Result DuplicateImplNativeCudaSamurai::create() {
    return DuplicateImpl::create();
}

Result DuplicateImplNativeCudaSamurai::computeInitialize() {
    requiresKernel = !(input.contiguous() && input.sizeBytes() == input.buffer().sizeBytes());

    if (!requiresKernel) {
        return Result::SUCCESS;
    }

    Buffer::Config metadataConfig{};
    metadataConfig.residency = Residency::Shared;

    const Shape metadataShape = {static_cast<U64>(input.rank())};
    JST_CHECK(shapeTensor.create(device(), DataType::U64, metadataShape, metadataConfig));
    JST_CHECK(strideTensor.create(device(), DataType::U64, metadataShape, metadataConfig));

    auto* shapeData = shapeTensor.data<U64>();
    auto* strideData = strideTensor.data<U64>();

    for (Index axis = 0; axis < input.rank(); ++axis) {
        shapeData[axis] = input.shape(axis);
        strideData[axis] = input.stride(axis);
    }

    wordSize = SelectWordSize(input);
    JST_CHECK(createKernelFromSamurai(kDuplicateStridedKernelName,
                                      BuildDuplicateSamuraiSource(wordSize)));
    kernelCreated = true;

    return Result::SUCCESS;
}

Result DuplicateImplNativeCudaSamurai::computeSubmit(const cudaStream_t& stream) {
    if (!requiresKernel) {
        return staging.copyFrom(input, stream);
    }

    const void* inputData = input.buffer().data();
    void* stagingData = staging.buffer().data();

    void* inputArgument = const_cast<void*>(inputData);
    U64 elementCount = input.size();
    U64 wordsPerElement = input.elementSize() / wordSize;
    U64 offsetWords = input.offsetBytes() / wordSize;
    I32 rank = static_cast<I32>(input.rank());
    void* shapeData = shapeTensor.data();
    void* strideData = strideTensor.data();

    void* arguments[] = {
        &inputArgument,
        &stagingData,
        &elementCount,
        &wordsPerElement,
        &offsetWords,
        &rank,
        &shapeData,
        &strideData,
    };

    const Extent3D<U64> block = {kThreadsPerBlock, 1, 1};
    const Extent3D<U64> grid = {(elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock, 1, 1};

    return scheduleKernel(kDuplicateStridedKernelName, stream, grid, block, arguments);
}

Result DuplicateImplNativeCudaSamurai::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(destroyKernel(kDuplicateStridedKernelName));
    }

    kernelCreated = false;
    requiresKernel = false;
    wordSize = 1;
    shapeTensor = {};
    strideTensor = {};

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(DuplicateImplNativeCudaSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");

}  // namespace Jetstream::Modules
