#include <algorithm>
#include <limits>
#include <string>

#include <jetstream/memory/macros.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/scheduler_context.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kRemoveIndicesKernelName = "remove_indices_kernel";

U64 CopyWordSize(const Tensor& tensor) {
    return std::min(tensor.elementSize(), static_cast<U64>(sizeof(U64)));
}

const char* WordTypeName(const U64 wordSize) {
    switch (wordSize) {
        case 1: return "U8";
        case 2: return "U16";
        case 4: return "U32";
        default: return "U64";
    }
}

std::string BuildRemoveIndicesSamuraiSource(const Tensor& input,
                                            const Tensor& output,
                                            const Index axis) {
    const U64 wordSize = CopyWordSize(input);
    const char* wordType = WordTypeName(wordSize);
    const U64 wordCount = output.sizeBytes() / wordSize;
    const U64 wordsPerElement = input.elementSize() / wordSize;

    std::string body;
    if (input.contiguous()) {
        const U64 innerWords = output.stride(axis) * wordsPerElement;
        const U64 inputAxisSize = input.shape(axis);
        const U64 outputAxisSize = output.shape(axis);
        const U64 outerStride = innerWords * outputAxisSize;
        body = jst::fmt::format(
            "      (let ((inner (% idx {0}u64))\n"
            "            (axisIdx (% (/ idx {0}u64) {1}u64))\n"
            "            (outer (/ idx {2}u64))\n"
            "            (srcIdx (+ inputOffsetWords (+ (* (+ (* outer {3}u64) (load keptIndices axisIdx)) {0}u64) inner))))\n"
            "        (store output idx (load input srcIdx)))\n",
            innerWords, outputAxisSize, outerStride, inputAxisSize
        );
    } else {
        body += jst::fmt::format(
            "      (let ((remaining (/ idx {0}u64))\n"
            "            (sourceElem 0u64))\n",
            wordsPerElement
        );
        for (Index ax = input.rank(); ax > 0; --ax) {
            const Index cur = ax - 1;
            const U64 dim = output.shape(cur);
            const U64 inStride = input.stride(cur);
            if (cur == axis) {
                body += jst::fmt::format(
                    "        (let ((coord (% remaining {0}u64)))\n"
                    "          (set! remaining (/ remaining {0}u64))\n"
                    "          (+= sourceElem (* (load keptIndices coord) {1}u64)))\n",
                    dim, inStride
                );
            } else {
                body += jst::fmt::format(
                    "        (let ((coord (% remaining {0}u64)))\n"
                    "          (set! remaining (/ remaining {0}u64))\n"
                    "          (+= sourceElem (* coord {1}u64)))\n",
                    dim, inStride
                );
            }
        }
        body += jst::fmt::format(
            "        (let ((srcIdx (+ inputOffsetWords (+ (* sourceElem {0}u64) (% idx {0}u64)))))\n"
            "          (store output idx (load input srcIdx))))\n",
            wordsPerElement
        );
    }

    return jst::fmt::format(
        "(kernel remove_indices_kernel\n"
        "  (workgroup 256 1 1)\n"
        "  (params\n"
        "    (input            (Buf {0}))\n"
        "    (output           (MutBuf {0}))\n"
        "    (keptIndices      (Buf U64))\n"
        "    (inputOffsetWords U64))\n"
        "  (let ((idx gid.x))\n"
        "    (when (< idx {1}u64)\n"
        "{2}"
        "    )))\n",
        wordType, wordCount, body
    );
}

}  // namespace

struct RemoveIndicesImplNativeCudaSamurai : public RemoveIndicesImpl,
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
    Tensor indicesTensor;
    U64 wordCount = 0;
    std::string kernelSource;
};

Result RemoveIndicesImplNativeCudaSamurai::validate() {
    JST_CHECK(RemoveIndicesImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }
    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.rank() > static_cast<Index>(std::numeric_limits<I32>::max())) {
        JST_ERROR("[MODULE_REMOVE_INDICES_NATIVE_CUDA_SAMURAI] Tensor rank exceeds the CUDA kernel limit.");
        return Result::ERROR;
    }

    const U64 axisSize = inputTensor.shape(validatedResolvedAxis);
    const U64 keptCount = axisSize - validatedRemovedIndices.size();
    const U64 outputElements = (inputTensor.size() / axisSize) * keptCount;
    const U64 candidateWordCount = outputElements *
                                    (inputTensor.elementSize() / CopyWordSize(inputTensor));
    const U64 blockCount = candidateWordCount / kThreadsPerBlock +
                           (candidateWordCount % kThreadsPerBlock != 0);
    if (blockCount > kMaxGridSizeX) {
        JST_ERROR("[MODULE_REMOVE_INDICES_NATIVE_CUDA_SAMURAI] Output size exceeds the CUDA grid limit.");
        return Result::ERROR;
    }

    U64 metadataBytes = 0;
    U64 alignedBytes = 0;
    if (!detail::CheckedMultiply(keptCount, static_cast<U64>(sizeof(U64)), metadataBytes) ||
        !detail::CheckedPageAlignedSize(metadataBytes, alignedBytes) ||
        !detail::CheckedPageAlignedSize(outputElements * inputTensor.elementSize(), alignedBytes)) {
        JST_ERROR("[MODULE_REMOVE_INDICES_NATIVE_CUDA_SAMURAI] Allocation size is too large.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result RemoveIndicesImplNativeCudaSamurai::create() {
    JST_CHECK(RemoveIndicesImpl::create());
    wordCount = output.sizeBytes() / CopyWordSize(input);
    kernelSource = BuildRemoveIndicesSamuraiSource(input, output, resolvedAxis);
    return Result::SUCCESS;
}

Result RemoveIndicesImplNativeCudaSamurai::computeInitialize() {
    Buffer::Config metadataConfig{};
    metadataConfig.residency = Residency::Shared;
    JST_CHECK(indicesTensor.create(device(), DataType::U64,
                                    {static_cast<U64>(keptIndices.size())}, metadataConfig));
    std::copy(keptIndices.begin(), keptIndices.end(), indicesTensor.data<U64>());

    JST_CHECK(createKernelFromSamurai(kRemoveIndicesKernelName, kernelSource));
    kernelCreated = true;
    return Result::SUCCESS;
}

Result RemoveIndicesImplNativeCudaSamurai::computeSubmit(const cudaStream_t& stream) {
    const auto* inputBase = static_cast<const U8*>(input.buffer().data());
    auto* outputBase = static_cast<U8*>(output.buffer().data());
    void* indicesData = indicesTensor.data();
    if (!inputBase || !outputBase || !indicesData) {
        JST_ERROR("[MODULE_REMOVE_INDICES_NATIVE_CUDA_SAMURAI] Missing device buffer.");
        return Result::ERROR;
    }

    const void* inputData = inputBase;
    void* inputArgument = const_cast<void*>(inputData);
    void* outputData = outputBase + output.offsetBytes();
    U64 inputOffsetWords = input.offsetBytes() / CopyWordSize(input);
    void* arguments[] = {&inputArgument, &outputData, &indicesData, &inputOffsetWords};

    const Extent3D<U64> block = {kThreadsPerBlock, 1, 1};
    const Extent3D<U64> grid = {
        wordCount / kThreadsPerBlock + (wordCount % kThreadsPerBlock != 0),
        1,
        1,
    };
    return scheduleKernel(kRemoveIndicesKernelName, stream, grid, block, arguments);
}

Result RemoveIndicesImplNativeCudaSamurai::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(destroyKernel(kRemoveIndicesKernelName));
    }
    kernelCreated = false;
    indicesTensor = {};
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(RemoveIndicesImplNativeCudaSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");

}  // namespace Jetstream::Modules
