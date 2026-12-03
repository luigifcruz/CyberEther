#include <cstring>
#include <limits>

#include <jetstream/backend/devices/cpu/helpers.hh>
#include <jetstream/memory/macros.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct OverlapAddImplNativeCpu : public OverlapAddImpl,
                                 public NativeCpuRuntimeContext,
                                 public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    Result kernelCF32();
    Result kernelF32();

    std::function<Result()> kernel;

    // Precomputed strides for coordinate conversion.
    std::vector<U64> bufferStrides;
    std::vector<U64> overlapStrides;
    std::vector<U64> prevOverlapStrides;
};

Result OverlapAddImplNativeCpu::validate() {
    JST_CHECK(OverlapAddImpl::validate());

    if (!inputs().contains("buffer") || !inputs().contains("overlap")) {
        return Result::SUCCESS;
    }

    const Tensor& bufferTensor = inputs().at("buffer").tensor;
    const Tensor& overlapTensor = inputs().at("overlap").tensor;
    if (!bufferTensor.validShape() || !overlapTensor.validShape() ||
        bufferTensor.size() == 0 || overlapTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (bufferTensor.dtype() != overlapTensor.dtype()) {
        JST_ERROR("[MODULE_OVERLAP_ADD_NATIVE_CPU] Input dtype mismatch: "
                  "buffer is {}, overlap is {}.",
                  bufferTensor.dtype(),
                  overlapTensor.dtype());
        return Result::ERROR;
    }

    if (bufferTensor.dtype() != DataType::F32 &&
        bufferTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_OVERLAP_ADD_NATIVE_CPU] Unsupported input "
                  "data type: {}.",
                  bufferTensor.dtype());
        return Result::ERROR;
    }

    U64 alignedOutputSize = 0;
    U64 alignedPreviousOverlapSize = 0;
    if (!detail::CheckedPageAlignedSize(validatedOutputSizeBytes,
                                        alignedOutputSize) ||
        alignedOutputSize > std::numeric_limits<std::size_t>::max() ||
        !detail::CheckedPageAlignedSize(validatedPreviousOverlapSizeBytes,
                                        alignedPreviousOverlapSize) ||
        alignedPreviousOverlapSize > std::numeric_limits<std::size_t>::max()) {
        JST_ERROR("[MODULE_OVERLAP_ADD_NATIVE_CPU] Output or previous-state "
                  "allocation size is too large.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result OverlapAddImplNativeCpu::create() {
    // Create parent.

    JST_CHECK(OverlapAddImpl::create());

    // Start from silence. GPU implementations track the first run in the kernel instead.

    std::memset(previousOverlap.data(), 0, previousOverlap.sizeBytes());

    // Precompute row-major strides.

    const U64 rank = inputBuffer.rank();

    bufferStrides.resize(rank);
    overlapStrides.resize(rank);
    prevOverlapStrides.resize(rank);

    bufferStrides[rank - 1] = 1;
    overlapStrides[rank - 1] = 1;
    prevOverlapStrides[rank - 1] = 1;

    for (U64 d = rank - 1; d > 0; --d) {
        bufferStrides[d - 1] = bufferStrides[d] * inputBuffer.shape(d);
        overlapStrides[d - 1] = overlapStrides[d] * inputOverlap.shape(d);
        prevOverlapStrides[d - 1] = prevOverlapStrides[d] * previousOverlap.shape(d);
    }

    // Register compute kernel.

    if (inputBuffer.dtype() == DataType::CF32) {
        kernel = [this]() { return kernelCF32(); };
    } else {
        kernel = [this]() { return kernelF32(); };
    }

    return Result::SUCCESS;
}

Result OverlapAddImplNativeCpu::computeSubmit() {
    return kernel();
}

template<typename T>
static Result overlapAddKernel(const Tensor& inputBuffer,
                               const Tensor& inputOverlap,
                               Tensor& output,
                               Tensor& previousOverlap,
                               const std::optional<Index> batchAxis,
                               const std::vector<U64>& bufStrides,
                               const std::vector<U64>& ovlStrides,
                               const std::vector<U64>& prevOvlStrides) {
    const U64 rank = inputBuffer.rank();
    const U64 totalBuf = inputBuffer.size();
    const U64 totalOvl = inputOverlap.size();
    const U64 totalPrev = previousOverlap.size();

    const T* bufPtr = inputBuffer.data<T>();
    const T* ovlPtr = inputOverlap.data<T>();
    T* outPtr = output.data<T>();
    T* prevPtr = previousOverlap.data<T>();

    // 1. Copy input buffer to output.
    std::memcpy(outPtr, bufPtr, totalBuf * sizeof(T));

    // 2. Add overlap to output buffer.
    std::vector<U64> coords(rank);

    for (U64 i = 0; i < totalOvl; ++i) {
        // Convert linear overlap index to coordinates.
        U64 rem = i;
        for (U64 d = 0; d < rank; ++d) {
            coords[d] = rem / ovlStrides[d];
            rem %= ovlStrides[d];
        }

        // Compute output linear index from overlap coords.
        U64 outIdx = 0;
        for (U64 d = 0; d < rank; ++d) {
            outIdx += coords[d] * bufStrides[d];
        }

        if (!batchAxis || coords[*batchAxis] == 0) {
            // First batch: add stored previous overlap.
            U64 prevIdx = 0;
            for (U64 d = 0; d < rank; ++d) {
                prevIdx += coords[d] * prevOvlStrides[d];
            }
            outPtr[outIdx] += prevPtr[prevIdx];
        } else {
            // Other batches: add overlap from previous batch.
            coords[*batchAxis] -= 1;
            U64 srcIdx = 0;
            for (U64 d = 0; d < rank; ++d) {
                srcIdx += coords[d] * ovlStrides[d];
            }
            outPtr[outIdx] += ovlPtr[srcIdx];
        }
    }

    // 3. Store last batch of overlap for next invocation.
    if (!batchAxis) {
        std::memcpy(prevPtr, ovlPtr, totalPrev * sizeof(T));
    } else {
        const U64 lastBatch = inputOverlap.shape(*batchAxis) - 1;

        for (U64 i = 0; i < totalPrev; ++i) {
            // Convert linear previousOverlap index to coords.
            U64 rem = i;
            for (U64 d = 0; d < rank; ++d) {
                coords[d] = rem / prevOvlStrides[d];
                rem %= prevOvlStrides[d];
            }

            // Read from last batch of overlap.
            coords[*batchAxis] = lastBatch;
            U64 srcIdx = 0;
            for (U64 d = 0; d < rank; ++d) {
                srcIdx += coords[d] * ovlStrides[d];
            }
            prevPtr[i] = ovlPtr[srcIdx];
        }
    }

    return Result::SUCCESS;
}

Result OverlapAddImplNativeCpu::kernelCF32() {
    return overlapAddKernel<CF32>(inputBuffer,
                                  inputOverlap,
                                  output,
                                  previousOverlap,
                                  batchAxis,
                                  bufferStrides,
                                  overlapStrides,
                                  prevOverlapStrides);
}

Result OverlapAddImplNativeCpu::kernelF32() {
    return overlapAddKernel<F32>(inputBuffer,
                                  inputOverlap,
                                  output,
                                  previousOverlap,
                                  batchAxis,
                                  bufferStrides,
                                 overlapStrides,
                                 prevOverlapStrides);
}

JST_REGISTER_MODULE(OverlapAddImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
