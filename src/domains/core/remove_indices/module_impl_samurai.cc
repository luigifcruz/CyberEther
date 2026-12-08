#include <jetstream/memory/macros.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <limits>
#include <string>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kRemoveIndicesKernelName = "remove_indices_kernel";

U64 CopyWordSize(const Tensor& tensor) {
    return std::min(tensor.elementSize(), static_cast<U64>(sizeof(U64)));
}

DataType WordType(const U64 wordSize) {
    switch (wordSize) {
        case 1: return DataType::U8;
        case 2: return DataType::U16;
        case 4: return DataType::U32;
        default: return DataType::U64;
    }
}

constexpr const char* kRemoveIndicesKernelSource = R"samurai(
(kernel remove_indices_kernel
  (workgroup 256 1 1)
  (spec (N U64) (W Type) (CONTIGUOUS Bool) (RANK U64) (AXIS U64)
        (WORDS_PER_ELEMENT U64) (INNER_WORDS U64) (INPUT_AXIS_SIZE U64)
        (OUTPUT_AXIS_SIZE U64) (OUTER_STRIDE U64)
        (SHAPE (Array U64)) (STRIDE_IN (Array U64)))
  (params
    (input            (Buf W))
    (output           (MutBuf W))
    (keptIndices      (Buf U64))
    (inputOffsetWords U64))
  (let ((idx gid.x))
    (when (< idx N)
      (when-const (== CONTIGUOUS 1)
        (let ((inner (% idx INNER_WORDS))
              (axisIdx (% (/ idx INNER_WORDS) OUTPUT_AXIS_SIZE))
              (outer (/ idx OUTER_STRIDE))
              (row (+ (* outer INPUT_AXIS_SIZE) (load keptIndices axisIdx)))
              (srcIdx (+ inputOffsetWords (+ (* row INNER_WORDS) inner))))
          (store output idx (load input srcIdx))))
      (when-const (== CONTIGUOUS 0)
        (let ((remaining (/ idx WORDS_PER_ELEMENT))
              (sourceElem 0u64))
          (unroll (axis (- RANK 1) -1 -1)
            (let ((dim (at SHAPE axis))
                  (coord (% remaining dim)))
              (set! remaining (/ remaining dim))
              (when-const (== axis AXIS)
                (+= sourceElem (* (load keptIndices coord) (at STRIDE_IN axis))))
              (when-const (!= axis AXIS)
                (+= sourceElem (* coord (at STRIDE_IN axis))))))
          (let ((srcIdx (+ inputOffsetWords
                           (+ (* sourceElem WORDS_PER_ELEMENT) (% idx WORDS_PER_ELEMENT)))))
            (store output idx (load input srcIdx))))))))
)samurai";

}  // namespace

template<DeviceType D>
struct RemoveIndicesImplSamurai : public RemoveIndicesImpl,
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
    Tensor indicesTensor;
    U64 wordCount = 0;
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result RemoveIndicesImplSamurai<D>::validate() {
    JST_CHECK(RemoveIndicesImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }
    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.rank() > static_cast<Index>(std::numeric_limits<I32>::max())) {
        JST_ERROR("[MODULE_REMOVE_INDICES_SAMURAI] Tensor rank exceeds kernel limit.");
        return Result::ERROR;
    }

    const U64 axisSize = inputTensor.shape(validatedResolvedAxis);
    const U64 keptCount = axisSize - validatedRemovedIndices.size();
    const U64 outputElements = (inputTensor.size() / axisSize) * keptCount;
    const U64 candidateWordCount = outputElements *
                                   (inputTensor.elementSize() / CopyWordSize(inputTensor));
    const U64 blockCount = candidateWordCount / kThreadsPerBlock +
                           (candidateWordCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_REMOVE_INDICES_SAMURAI] Output size exceeds device grid limit.");
        return Result::ERROR;
    }

    U64 metadataBytes = 0;
    U64 alignedBytes = 0;
    if (!detail::CheckedMultiply(keptCount, static_cast<U64>(sizeof(U64)), metadataBytes) ||
        !detail::CheckedPageAlignedSize(metadataBytes, alignedBytes) ||
        !detail::CheckedPageAlignedSize(outputElements * inputTensor.elementSize(), alignedBytes)) {
        JST_ERROR("[MODULE_REMOVE_INDICES_SAMURAI] Allocation size is too large.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result RemoveIndicesImplSamurai<D>::create() {
    JST_CHECK(RemoveIndicesImpl::create());

    const U64 wordSize = CopyWordSize(input);
    const U64 wordsPerElement = input.elementSize() / wordSize;
    const U64 innerWords = output.stride(resolvedAxis) * wordsPerElement;
    wordCount = output.sizeBytes() / wordSize;

    Tensor indicesCpu;
    JST_CHECK(indicesCpu.create(DeviceType::CPU, DataType::U64,
                                {static_cast<U64>(keptIndices.size())}));
    std::copy(keptIndices.begin(), keptIndices.end(), indicesCpu.data<U64>());

    Buffer::Config metadataConfig{};
    metadataConfig.residency = Residency::Shared;
    JST_CHECK(indicesTensor.create(device(), DataType::U64,
                                   {static_cast<U64>(keptIndices.size())}, metadataConfig));
    JST_CHECK(indicesTensor.copyFrom(indicesCpu));

    specs = {
        {"N", wordCount},
        {"W", WordType(wordSize)},
        {"CONTIGUOUS", input.contiguous()},
        {"RANK", static_cast<U64>(input.rank())},
        {"AXIS", static_cast<U64>(resolvedAxis)},
        {"WORDS_PER_ELEMENT", wordsPerElement},
        {"INNER_WORDS", innerWords},
        {"INPUT_AXIS_SIZE", input.shape(resolvedAxis)},
        {"OUTPUT_AXIS_SIZE", output.shape(resolvedAxis)},
        {"OUTER_STRIDE", innerWords * output.shape(resolvedAxis)},
        {"SHAPE", std::vector<U64>(output.shape().begin(), output.shape().end())},
        {"STRIDE_IN", std::vector<U64>(input.stride().begin(), input.stride().end())},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result RemoveIndicesImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kRemoveIndicesKernelName, kRemoveIndicesKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result RemoveIndicesImplSamurai<D>::computeSubmit(const Handle& handle) {
    if (wordCount == 0) {
        return Result::SUCCESS;
    }

    const U64 inputOffsetWords = input.offsetBytes() / CopyWordSize(input);
    const Extent3D<U64> grid = {
        wordCount / kThreadsPerBlock + (wordCount % kThreadsPerBlock != 0),
        1,
        1,
    };
    return this->scheduleKernel(kRemoveIndicesKernelName, handle, grid, {&input, &output, &indicesTensor},
                                &inputOffsetWords, sizeof(inputOffsetWords));
}

template<DeviceType D>
Result RemoveIndicesImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kRemoveIndicesKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(RemoveIndicesImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(RemoveIndicesImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(RemoveIndicesImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
