#include <jetstream/backend/devices/cuda/helpers.hh>
#include <jetstream/memory/macros.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/numeric.hh>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string_view>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kLayoutKernelName = "fft_layout";

static_assert(sizeof(CF32) == sizeof(cufftComplex));
static_assert(sizeof(CF64) == sizeof(cufftDoubleComplex));

constexpr const char* kLayoutKernelSource = R"(
<<<REAL_TYPE>>>
struct alignas(2 * sizeof(Real)) KernelComplex {
    Real real;
    Real imag;
};

extern "C" __global__ void fft_layout(const unsigned char* input,
                                      unsigned char* output,
                                      unsigned long long elementCount,
                                      unsigned long long elementSize,
                                      unsigned long long offset,
                                      unsigned long long transformLength,
                                      unsigned long long spectrumLength,
                                      int rank,
                                      int transformAxis,
                                      const unsigned long long* shape,
                                      const unsigned long long* stride,
                                      int mode) {
    const unsigned long long index =
        (static_cast<unsigned long long>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (index >= elementCount) {
        return;
    }

    if (mode == 0 || mode == 5) {
        const unsigned long long axisLength = mode == 5 ? spectrumLength : transformLength;
        const unsigned long long axisCoordinate = index % axisLength;
        unsigned long long remaining = index / axisLength;
        unsigned long long sourceIndex =
            offset + (axisCoordinate * stride[transformAxis]);
        for (int axis = rank - 1; axis >= 0; --axis) {
            if (axis == transformAxis) {
                continue;
            }
            const unsigned long long coordinate = remaining % shape[axis];
            remaining /= shape[axis];
            sourceIndex += coordinate * stride[axis];
        }

        if (mode == 5) {
            KernelComplex value = reinterpret_cast<const KernelComplex*>(input)[sourceIndex];
            if (axisCoordinate == 0 || (axisCoordinate * 2ULL) == transformLength) {
                value.imag = 0;
            }
            reinterpret_cast<KernelComplex*>(output)[index] = value;
            return;
        }

        const unsigned char* source = input + (sourceIndex * elementSize);
        unsigned char* destination = output + (index * elementSize);
        for (unsigned long long byte = 0; byte < elementSize; ++byte) {
            destination[byte] = source[byte];
        }
        return;
    }

    if (mode == 2 || mode == 4) {
        unsigned long long remaining = index;
        unsigned long long line = 0;
        unsigned long long lineStride = 1;
        unsigned long long axisCoordinate = 0;
        for (int axis = rank - 1; axis >= 0; --axis) {
            const unsigned long long extent =
                mode == 4 && axis == transformAxis ? spectrumLength : shape[axis];
            const unsigned long long coordinate = remaining % extent;
            remaining /= extent;
            if (axis == transformAxis) {
                axisCoordinate = coordinate;
            } else {
                line += coordinate * lineStride;
                lineStride *= shape[axis];
            }
        }

        const unsigned long long sourceIndex =
            (line * (mode == 4 ? spectrumLength : transformLength)) +
            axisCoordinate;
        const unsigned char* source = input + (sourceIndex * elementSize);
        unsigned char* destination = output + (index * elementSize);
        for (unsigned long long byte = 0; byte < elementSize; ++byte) {
            destination[byte] = source[byte];
        }
        return;
    }

    const unsigned long long batch = index / transformLength;
    const unsigned long long outputIndex = index % transformLength;

    if (mode == 3) {
        if (outputIndex >= spectrumLength) {
            return;
        }

        const Real* packed = reinterpret_cast<const Real*>(input);
        const unsigned long long batchOffset = batch * transformLength;
        KernelComplex value = {packed[batchOffset], 0};
        if (outputIndex > 0) {
            const unsigned long long realIndex = (2 * outputIndex) - 1;
            const unsigned long long imaginaryIndex = realIndex + 1;
            value.real = packed[batchOffset + realIndex];
            if (imaginaryIndex < transformLength) {
                value.imag = packed[batchOffset + imaginaryIndex];
            }
        }

        reinterpret_cast<KernelComplex*>(output)[(batch * spectrumLength) + outputIndex] = value;
        return;
    }

    if (mode == 1) {
        const KernelComplex* spectrum = reinterpret_cast<const KernelComplex*>(input);
        Real value;
        if (outputIndex == 0) {
            value = spectrum[batch * spectrumLength].real;
        } else if ((outputIndex & 1ULL) != 0) {
            const unsigned long long frequency = (outputIndex + 1) / 2;
            value = spectrum[(batch * spectrumLength) + frequency].real;
        } else {
            const unsigned long long frequency = outputIndex / 2;
            value = spectrum[(batch * spectrumLength) + frequency].imag;
        }

        reinterpret_cast<Real*>(output)[index] = value;
        return;
    }

}
)";

enum class TransformType {
    C2C,
    R2C,
    C2R,
    R2R,
};

enum class LayoutMode : I32 {
    Gather = 0,
    PackReal = 1,
    Scatter = 2,
    UnpackReal = 3,
    ScatterSpectrum = 4,
    GatherSpectrum = 5,
};

Result CheckCufft(const cufftResult status, const std::string_view operation, const Result failure = Result::ERROR) {
    if (status == CUFFT_SUCCESS) {
        return Result::SUCCESS;
    }

    JST_ERROR("[MODULE_FFT_NATIVE_CUDA] {} failed: {}",
              operation,
              cufftGetErrorString(status));

    return failure;
}

}  // namespace

struct FftImplNativeCuda : public FftImpl,
                           public NativeCudaRuntimeContext,
                           public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeInitialize() override;
    Result computeSubmit(const cudaStream_t& stream) override;
    Result computeDeinitialize() override;

 private:
    Result execute(void* source, void* destination);
    Result scheduleLayout(const cudaStream_t& stream,
                          const void* source,
                          void* destination,
                          LayoutMode mode);

    TransformType transformType = TransformType::C2C;
    cufftHandle plan = 0;
    bool planCreated = false;
    bool doublePrecision = false;
    bool kernelCreated = false;
    bool useDirectC2C = false;
    bool useOutputC2C = false;
    bool useDirectR2C = false;
    bool useDirectR2R = false;
    bool useOutputC2R = false;

    U64 transformLength = 0;
    U64 spectrumLength = 0;
    U64 batchSize = 0;

    Tensor staging;
    Tensor spectrum;
    Tensor shapeTensor;
    Tensor strideTensor;
};

Result FftImplNativeCuda::validate() {
    JST_CHECK(FftImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32 &&
        inputTensor.dtype() != DataType::F64 &&
        inputTensor.dtype() != DataType::CF64) {
        JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const bool isComplexToReal = IsDataTypeComplex(inputTensor.dtype()) &&
                                 !IsDataTypeComplex(validatedOutputDataType);
    const U64 candidateTransformLength = isComplexToReal
        ? validatedOutputShape[validatedResolvedAxis]
        : inputTensor.shape(validatedResolvedAxis);
    const U64 candidateBatchSize =
        validatedOutputElementCount / validatedOutputShape[validatedResolvedAxis];
    if (inputTensor.rank() > std::numeric_limits<I32>::max() ||
        candidateTransformLength >
            static_cast<U64>(std::numeric_limits<long long>::max()) ||
        candidateBatchSize >
            static_cast<U64>(std::numeric_limits<long long>::max())) {
        JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Transform dimensions exceed cuFFT limits.");
        return Result::ERROR;
    }

    U64 alignedOutputSize = 0;
    if (!detail::CheckedPageAlignedSize(validatedOutputSizeBytes,
                                        alignedOutputSize)) {
        JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Output allocation size is too large.");
        return Result::ERROR;
    }

    if (!IsDataTypeComplex(inputTensor.dtype()) || isComplexToReal) {
        const U64 candidateSpectrumLength = (candidateTransformLength / 2) + 1;
        const U64 complexElementSize = isComplexToReal
            ? inputTensor.elementSize()
            : 2 * inputTensor.elementSize();
        U64 candidateSpectrumElementCount = 0;
        U64 candidateSpectrumSizeBytes = 0;
        U64 alignedSpectrumSize = 0;
        if (!detail::CheckedMultiply(candidateBatchSize,
                                     candidateSpectrumLength,
                                     candidateSpectrumElementCount) ||
            !detail::CheckedMultiply(candidateSpectrumElementCount,
                                     complexElementSize,
                                     candidateSpectrumSizeBytes) ||
            !detail::CheckedPageAlignedSize(candidateSpectrumSizeBytes,
                                            alignedSpectrumSize)) {
            JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Spectrum dimensions exceed CUDA limits.");
            return Result::ERROR;
        }
    }

    const bool requiresInputLayout =
        !IsDataTypeComplex(inputTensor.dtype()) || isComplexToReal || !inputTensor.contiguous() ||
        validatedResolvedAxis != inputTensor.rank() - 1;
    if (requiresInputLayout) {
        const U64 inputBlockCount = inputTensor.size() / kThreadsPerBlock +
                                    (inputTensor.size() % kThreadsPerBlock != 0);
        if (inputBlockCount > kMaxGridSizeX) {
            JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Input size ({} elements) exceeds the CUDA grid limit ({} blocks).",
                      inputTensor.size(),
                      kMaxGridSizeX);
            return Result::ERROR;
        }
    }

    const bool requiresOutputLayout =
        validatedResolvedAxis != inputTensor.rank() - 1;
    if (requiresOutputLayout) {
        const U64 outputBlockCount = validatedOutputElementCount / kThreadsPerBlock +
                                     (validatedOutputElementCount % kThreadsPerBlock != 0);
        if (outputBlockCount > kMaxGridSizeX) {
            JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Output size ({} elements) exceeds the CUDA grid limit ({} blocks).",
                      validatedOutputElementCount,
                      kMaxGridSizeX);
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result FftImplNativeCuda::create() {
    JST_CHECK(FftImpl::create());

    useDirectC2C = false;
    useOutputC2C = false;
    useDirectR2C = false;
    useDirectR2R = false;
    useOutputC2R = false;

    const bool isComplexToReal = IsDataTypeComplex(input.dtype()) &&
                                 !IsDataTypeComplex(output.dtype());
    transformLength = isComplexToReal ? output.shape(resolvedAxis) : input.shape(resolvedAxis);
    spectrumLength = (transformLength / 2) + 1;
    batchSize = output.size() / output.shape(resolvedAxis);

    doublePrecision = input.dtype() == DataType::CF64 || input.dtype() == DataType::F64;
    const bool contiguousLines = input.contiguous() && resolvedAxis == input.rank() - 1;
    const U64 complexAlignment = doublePrecision ? alignof(cufftDoubleComplex) : alignof(cufftComplex);
    const bool alignedInput = input.offsetBytes() % complexAlignment == 0;
    if (isComplexToReal) {
        transformType = TransformType::C2R;
        useOutputC2R = resolvedAxis == input.rank() - 1;
    } else if (IsDataTypeComplex(input.dtype())) {
        transformType = TransformType::C2C;
        useDirectC2C = contiguousLines;
        useOutputC2C = !useDirectC2C && resolvedAxis == input.rank() - 1;
    } else if (IsDataTypeComplex(output.dtype())) {
        transformType = TransformType::R2C;
        useDirectR2C = contiguousLines && alignedInput;
    } else {
        transformType = TransformType::R2R;
        useDirectR2R = contiguousLines && (!forward || alignedInput);
    }

    return Result::SUCCESS;
}

Result FftImplNativeCuda::computeInitialize() {
    JST_CHECK(CheckCufft(cufftCreate(&plan), "cufftCreate"));
    planCreated = true;

    long long dimensions[] = {static_cast<long long>(transformLength)};
    const auto cufftBatchSize = static_cast<long long>(batchSize);
    cufftType cufftTransformType = doublePrecision ? CUFFT_D2Z : CUFFT_R2C;
    if (transformType == TransformType::C2C) {
        cufftTransformType = doublePrecision ? CUFFT_Z2Z : CUFFT_C2C;
    } else if (transformType == TransformType::C2R ||
               (transformType == TransformType::R2R && !forward)) {
        cufftTransformType = doublePrecision ? CUFFT_Z2D : CUFFT_C2R;
    }
    std::size_t workSize = 0;

    JST_CHECK(CheckCufft(cufftMakePlanMany64(plan,
                                             1,
                                             dimensions,
                                             nullptr,
                                             1,
                                             0,
                                             nullptr,
                                             1,
                                             0,
                                             cufftTransformType,
                                             cufftBatchSize,
                                             &workSize),
                         "cufftMakePlanMany64"));

    if (useDirectC2C) {
        return Result::SUCCESS;
    }

    if (transformType == TransformType::R2R ||
        transformType == TransformType::C2R ||
        (transformType == TransformType::R2C && !useDirectR2C)) {
        JST_CHECK(spectrum.create(device(),
                                  doublePrecision ? DataType::CF64 : DataType::CF32,
                                  {batchSize, spectrumLength}));
    }

    if (useDirectR2C) {
        return Result::SUCCESS;
    }

    JST_CHECK(createKernel(kLayoutKernelName,
                           kLayoutKernelSource,
                           {{"REAL_TYPE", doublePrecision ? "using Real = double;" : "using Real = float;"}}));
    kernelCreated = true;
    if (useDirectR2R) {
        return Result::SUCCESS;
    }

    if (!useOutputC2C && !useOutputC2R) {
        const DataType stagingType = transformType == TransformType::C2R ? output.dtype() : input.dtype();
        JST_CHECK(staging.create(device(), stagingType, {batchSize, transformLength}));
    }

    Buffer::Config metadataConfig{};
    metadataConfig.residency = Residency::Shared;

    const Shape metadataShape = {static_cast<U64>(input.rank())};
    JST_CHECK(shapeTensor.create(device(), DataType::U64, metadataShape, metadataConfig));
    JST_CHECK(strideTensor.create(device(), DataType::U64, metadataShape, metadataConfig));

    auto* shapeData = shapeTensor.data<U64>();
    auto* strideData = strideTensor.data<U64>();
    for (Index axis = 0; axis < input.rank(); ++axis) {
        shapeData[axis] = axis == resolvedAxis ? transformLength : input.shape(axis);
        strideData[axis] = input.stride(axis);
    }

    return Result::SUCCESS;
}

Result FftImplNativeCuda::scheduleLayout(const cudaStream_t& stream,
                                         const void* source,
                                         void* destination,
                                         const LayoutMode mode) {
    void* sourceArgument = const_cast<void*>(source);
    const bool useOutputLayout = mode == LayoutMode::ScatterSpectrum ||
                                 (transformType == TransformType::C2R && mode == LayoutMode::Scatter);
    U64 elementCount = useOutputLayout ? output.size() : input.size();
    U64 elementSize = useOutputLayout ? output.elementSize() : input.elementSize();
    U64 offset = input.offset();
    I32 rank = static_cast<I32>(input.rank());
    I32 transformAxis = static_cast<I32>(resolvedAxis);
    void* shapeData = shapeTensor.data();
    void* strideData = strideTensor.data();
    I32 modeValue = static_cast<I32>(mode);

    void* arguments[] = {
        &sourceArgument,
        &destination,
        &elementCount,
        &elementSize,
        &offset,
        &transformLength,
        &spectrumLength,
        &rank,
        &transformAxis,
        &shapeData,
        &strideData,
        &modeValue,
    };

    const Extent3D<U64> block = {kThreadsPerBlock, 1, 1};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };

    return scheduleKernel(kLayoutKernelName, stream, grid, block, arguments);
}

Result FftImplNativeCuda::execute(void* source, void* destination) {
    const I32 direction = forward ? CUFFT_FORWARD : CUFFT_INVERSE;
    if (doublePrecision) {
        auto* complexInput = static_cast<cufftDoubleComplex*>(source);
        auto* complexOutput = static_cast<cufftDoubleComplex*>(destination);
        if (transformType == TransformType::C2C) {
            return CheckCufft(cufftExecZ2Z(plan, complexInput, complexOutput, direction),
                              "cufftExecZ2Z",
                              Result::DEVICE_ERROR);
        }
        if (forward) {
            return CheckCufft(cufftExecD2Z(plan,
                                           static_cast<cufftDoubleReal*>(source),
                                           complexOutput),
                              "cufftExecD2Z",
                              Result::DEVICE_ERROR);
        }

        return CheckCufft(cufftExecZ2D(plan,
                                       complexInput,
                                       static_cast<cufftDoubleReal*>(destination)),
                          "cufftExecZ2D",
                          Result::DEVICE_ERROR);
    }

    auto* complexInput = static_cast<cufftComplex*>(source);
    auto* complexOutput = static_cast<cufftComplex*>(destination);
    if (transformType == TransformType::C2C) {
        return CheckCufft(cufftExecC2C(plan, complexInput, complexOutput, direction),
                          "cufftExecC2C",
                          Result::DEVICE_ERROR);
    }
    if (forward) {
        return CheckCufft(cufftExecR2C(plan,
                                       static_cast<cufftReal*>(source),
                                       complexOutput),
                          "cufftExecR2C",
                          Result::DEVICE_ERROR);
    }

    return CheckCufft(cufftExecC2R(plan,
                                   complexInput,
                                   static_cast<cufftReal*>(destination)),
                      "cufftExecC2R",
                      Result::DEVICE_ERROR);
}

Result FftImplNativeCuda::computeSubmit(const cudaStream_t& stream) {
    JST_CHECK(CheckCufft(cufftSetStream(plan, stream), "cufftSetStream"));

    const auto* inputBase = static_cast<const std::uint8_t*>(input.buffer().data());
    void* outputData = output.buffer().data();
    if (!inputBase || !outputData) {
        JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Missing input or output device buffer.");
        return Result::ERROR;
    }

    void* inputData = const_cast<std::uint8_t*>(inputBase + input.offsetBytes());
    if (useDirectC2C || useDirectR2C) {
        return execute(inputData, outputData);
    }

    if (transformType == TransformType::C2R) {
        void* spectrumData = spectrum.buffer().data();
        if (!spectrumData) {
            JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Missing cuFFT spectrum buffer.");
            return Result::ERROR;
        }

        JST_CHECK(scheduleLayout(stream, inputBase, spectrumData, LayoutMode::GatherSpectrum));
        if (useOutputC2R) {
            return execute(spectrumData, outputData);
        }

        void* stagingData = staging.buffer().data();
        if (!stagingData) {
            JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Missing cuFFT staging buffer.");
            return Result::ERROR;
        }

        JST_CHECK(execute(spectrumData, stagingData));
        return scheduleLayout(stream, stagingData, outputData, LayoutMode::Scatter);
    }

    if (useOutputC2C) {
        JST_CHECK(scheduleLayout(stream, inputBase, outputData, LayoutMode::Gather));
        return execute(outputData, outputData);
    }

    if (useDirectR2R) {
        void* spectrumData = spectrum.buffer().data();
        if (!spectrumData) {
            JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Missing cuFFT spectrum buffer.");
            return Result::ERROR;
        }

        if (!forward) {
            JST_CHECK(scheduleLayout(stream, inputData, spectrumData, LayoutMode::UnpackReal));
            return execute(spectrumData, outputData);
        }

        JST_CHECK(execute(inputData, spectrumData));
        return scheduleLayout(stream, spectrumData, outputData, LayoutMode::PackReal);
    }

    void* stagingData = staging.buffer().data();
    if (!stagingData) {
        JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Missing cuFFT staging buffer.");
        return Result::ERROR;
    }

    JST_CHECK(scheduleLayout(stream, inputBase, stagingData, LayoutMode::Gather));

    if (transformType == TransformType::C2C) {
        JST_CHECK(execute(stagingData, stagingData));
        return scheduleLayout(stream, stagingData, outputData, LayoutMode::Scatter);
    }

    void* spectrumData = spectrum.buffer().data();
    if (!spectrumData) {
        JST_ERROR("[MODULE_FFT_NATIVE_CUDA] Missing cuFFT spectrum buffer.");
        return Result::ERROR;
    }

    if (!forward) {
        JST_CHECK(scheduleLayout(stream, stagingData, spectrumData, LayoutMode::UnpackReal));
        JST_CHECK(execute(spectrumData, stagingData));
        return scheduleLayout(stream, stagingData, outputData, LayoutMode::Scatter);
    }

    JST_CHECK(execute(stagingData, spectrumData));

    if (transformType == TransformType::R2C) {
        return scheduleLayout(stream,
                              spectrumData,
                              outputData,
                              LayoutMode::ScatterSpectrum);
    }

    JST_CHECK(scheduleLayout(stream, spectrumData, stagingData, LayoutMode::PackReal));
    return scheduleLayout(stream, stagingData, outputData, LayoutMode::Scatter);
}

Result FftImplNativeCuda::computeDeinitialize() {
    Result result = Result::SUCCESS;

    if (kernelCreated) {
        if (destroyKernel(kLayoutKernelName) != Result::SUCCESS) {
            result = Result::ERROR;
        }
        kernelCreated = false;
    }

    if (planCreated) {
        if (CheckCufft(cufftDestroy(plan), "cufftDestroy") != Result::SUCCESS) {
            result = Result::ERROR;
        }
        plan = 0;
        planCreated = false;
    }

    staging = {};
    spectrum = {};
    shapeTensor = {};
    strideTensor = {};

    return result;
}

JST_REGISTER_MODULE(FftImplNativeCuda, DeviceType::CUDA, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
