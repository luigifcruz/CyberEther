#include <jetstream/memory/tensor.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kFoldKernelName = "fold_kernel";
constexpr const char* kFoldKernelSource = R"samurai(
(kernel fold_kernel
  (workgroup 256 1 1)
  (spec (OUT_N U64) (RANK U64) (FOLD_AXIS U64) (CHANNEL_AXIS U64)
        (HAS_CHANNEL_OFFSETS Bool) (SCALAR_OFFSET U64)
        (AXIS_SIZE U64) (FOLD_SIZE U64) (DECIM_FACTOR U64) (FOLD_IN_STRIDE U64)
        (IS_COMPLEX Bool) (T Type)
        (IN_STRIDES (Array U64)) (OUT_STRIDES (Array U64)))
  (params
    (in          (Buf T))
    (chanOffsets (Buf U64))
    (out         (MutBuf T))
    (offsetIn    U64)
    (invDecim    F32))
  (let ((idx gid.x))
    (when (< idx OUT_N)
      (let ((rem idx)
            (inBase offsetIn)
            (coordFold 0)
            (coordChan 0))
        (unroll (d 0 RANK)
          (let ((stride (at OUT_STRIDES d))
                (coord (/ rem stride)))
            (set! rem (% rem stride))
            (when-const (== d FOLD_AXIS)
              (set! coordFold coord))
            (when-const (!= d FOLD_AXIS)
              (+= inBase (* coord (at IN_STRIDES d))))
            (when-const (== HAS_CHANNEL_OFFSETS 1)
              (when-const (== d CHANNEL_AXIS)
                (set! coordChan coord)))))
        (let ((normOff SCALAR_OFFSET))
          (when-const (== HAS_CHANNEL_OFFSETS 1)
            (set! normOff (load chanOffsets coordChan)))
          (when-const (== IS_COMPLEX 0)
            (let ((sum 0.0f)
                  (comp 0.0f))
              (for (group 0 DECIM_FACTOR)
                (let ((shifted (+ coordFold (* group FOLD_SIZE)))
                      (inAxis (select (>= shifted normOff)
                                      (- shifted normOff)
                                      (- AXIS_SIZE (- normOff shifted))))
                      (term (* (load in (+ inBase (* inAxis FOLD_IN_STRIDE))) invDecim))
                      (y (- term comp))
                      (t (+ sum y)))
                  (set! comp (select (isfinite t) (- (- t sum) y) 0.0f))
                  (set! sum t)))
              (store out idx sum)))
          (when-const (== IS_COMPLEX 1)
            (let ((sumRe 0.0f)
                  (compRe 0.0f)
                  (sumIm 0.0f)
                  (compIm 0.0f))
              (for (group 0 DECIM_FACTOR)
                (let ((shifted (+ coordFold (* group FOLD_SIZE)))
                      (inAxis (select (>= shifted normOff)
                                      (- shifted normOff)
                                      (- AXIS_SIZE (- normOff shifted))))
                      (v (load in (+ inBase (* inAxis FOLD_IN_STRIDE))))
                      (termRe (* v.re invDecim))
                      (yRe (- termRe compRe))
                      (tRe (+ sumRe yRe))
                      (termIm (* v.im invDecim))
                      (yIm (- termIm compIm))
                      (tIm (+ sumIm yIm)))
                  (set! compRe (select (isfinite tRe) (- (- tRe sumRe) yRe) 0.0f))
                  (set! sumRe tRe)
                  (set! compIm (select (isfinite tIm) (- (- tIm sumIm) yIm) 0.0f))
                  (set! sumIm tIm)))
              (store out idx (cf32 sumRe sumIm)))))))))
)samurai";

struct FoldScalars {
    U64 offsetIn;
    F32 invDecim;
};

}  // namespace

template<DeviceType D>
struct FoldImplSamurai : public FoldImpl,
                         public SamuraiRuntimeContext<D>,
                         public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result reconfigure() final;
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    Tensor channelOffsetsTensor;
    Samurai::SpecMap specs;

    Result uploadOffsets();
};

template<DeviceType D>
Result FoldImplSamurai<D>::validate() {
    JST_CHECK(FoldImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32 &&
        inputTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_FOLD_SAMURAI] Unsupported data type '{}'.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const U64 outputElementCount =
        validatedOutputSizeBytes / static_cast<U64>(DataTypeSize(inputTensor.dtype()));
    const U64 blockCount = outputElementCount / kThreadsPerBlock +
                           (outputElementCount % kThreadsPerBlock != 0);
    if (blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_FOLD_SAMURAI] Output size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result FoldImplSamurai<D>::create() {
    JST_CHECK(FoldImpl::create());

    const U64 rank = input.rank();
    const U64 axisSize = input.shape(resolvedAxis);

    std::vector<U64> inStrides(rank, 1);
    std::vector<U64> outStrides(rank, 1);
    for (U64 d = rank - 1; d > 0; --d) {
        inStrides[d - 1] = inStrides[d] * input.shape(d);
        outStrides[d - 1] = outStrides[d] * output.shape(d);
    }

    const bool hasChannelOffsets = !channelOffsets.empty();
    Buffer::Config offsetsConfig{};
    offsetsConfig.residency = Residency::Shared;
    JST_CHECK(channelOffsetsTensor.create(input.device(), DataType::U64,
                                          {std::max<U64>(channelOffsets.size(), 1)}, offsetsConfig));
    JST_CHECK(uploadOffsets());

    specs = {
        {"OUT_N", output.size()},
        {"RANK", rank},
        {"FOLD_AXIS", static_cast<U64>(resolvedAxis)},
        {"CHANNEL_AXIS", static_cast<U64>(channelAxis.value_or(0))},
        {"HAS_CHANNEL_OFFSETS", hasChannelOffsets},
        {"SCALAR_OFFSET", offset % axisSize},
        {"AXIS_SIZE", axisSize},
        {"FOLD_SIZE", foldSize},
        {"DECIM_FACTOR", decimationFactor},
        {"FOLD_IN_STRIDE", inStrides[resolvedAxis]},
        {"IS_COMPLEX", input.dtype() == DataType::CF32},
        {"T", input.dtype()},
        {"IN_STRIDES", std::move(inStrides)},
        {"OUT_STRIDES", std::move(outStrides)},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result FoldImplSamurai<D>::reconfigure() {
    JST_CHECK(FoldImpl::reconfigure());

    return uploadOffsets();
}

template<DeviceType D>
Result FoldImplSamurai<D>::uploadOffsets() {
    const U64 axisSize = input.shape(resolvedAxis);
    Tensor hostOffsets;
    JST_CHECK(hostOffsets.create(DeviceType::CPU, DataType::U64, channelOffsetsTensor.shape()));
    if (channelOffsets.empty()) {
        hostOffsets.at<U64>(0) = 0;
    } else {
        for (U64 i = 0; i < channelOffsets.size(); ++i) {
            hostOffsets.at<U64>(i) = channelOffsets[i] % axisSize;
        }
    }
    JST_CHECK(channelOffsetsTensor.copyFrom(hostOffsets));

    return Result::SUCCESS;
}

template<DeviceType D>
Result FoldImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kFoldKernelName, kFoldKernelSource, specs));
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result FoldImplSamurai<D>::computeSubmit(const Handle& handle) {
    const U64 elementCount = output.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const FoldScalars scalars{
        input.offset(),
        1.0f / static_cast<F32>(decimationFactor),
    };
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kFoldKernelName, handle, grid,
                                {&input, &channelOffsetsTensor, &output},
                                &scalars, sizeof(scalars));
}

template<DeviceType D>
Result FoldImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kFoldKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(FoldImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(FoldImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(FoldImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
