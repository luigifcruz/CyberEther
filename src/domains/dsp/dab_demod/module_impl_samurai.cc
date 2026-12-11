#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <array>
#include <utility>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kDifferenceKernelName = "dab_demod_difference_kernel";
constexpr const char* kScaleKernelName = "dab_demod_scale_kernel";

constexpr const char* kDifferenceKernelSource = R"samurai(
(kernel dab_demod_difference_kernel
  (workgroup 256 1 1)
  (spec (TOTAL U64) (CARRIERS U64) (HALF_CARRIERS U64) (LOWEST_BIN U64)
        (SYMBOL_STRIDE U64) (BIN_STRIDE U64))
  (params
    (spectra  (Buf CF32))
    (symbols  (MutBuf CF32))
    (partials (MutBuf F32))
    (offsetIn U64))
  (shared energies (Array F32 256))
  (let ((idx gid.x)
        (tid (cast U32 lid.x))
        (energy 0.0f))
    (when (< idx TOTAL)
      (let ((symbol (/ idx CARRIERS))
            (carrier (% idx CARRIERS))
            (bin (+ carrier LOWEST_BIN (/ carrier HALF_CARRIERS)))
            (previous (load spectra (+ offsetIn (* symbol SYMBOL_STRIDE) (* bin BIN_STRIDE))))
            (current (load spectra (+ offsetIn (* (+ symbol 1) SYMBOL_STRIDE) (* bin BIN_STRIDE))))
            (re (+ (* current.re previous.re) (* current.im previous.im)))
            (im (- (* current.im previous.re) (* current.re previous.im)))
            (power (+ (* re re) (* im im)))
            (scale (/ 1.0f (+ (sqrt (+ (sqrt power) 1e-12f)) 1e-6f))))
        (store symbols idx (cf32 (* re scale) (* im scale)))
        (let ((normalized (* power (* scale scale))))
          (set! energy (select (isfinite normalized) normalized 0.0f)))))
    (set! (at energies tid) energy)
    (barrier)
    (unroll (step 7 -1 -1)
      (let ((stride (<< 1u32 (cast U32 step))))
        (when (< tid stride)
          (set! (at energies tid) (+ (at energies tid) (at energies (+ tid stride)))))
        (barrier)))
    (when (== tid 0u32)
      (store partials wid.x (at energies 0u32)))))
)samurai";

constexpr const char* kScaleKernelSource = R"samurai(
(kernel dab_demod_scale_kernel
  (workgroup 256 1 1)
  (spec (TOTAL U64) (BLOCKS U64) (CHUNKS U64))
  (params
    (symbols  (MutBuf CF32))
    (partials (Buf F32)))
  (shared energies (Array F32 256))
  (let ((idx gid.x)
        (tid (cast U32 lid.x))
        (energy 0.0f))
    (for (chunk 0 CHUNKS)
      (let ((block (+ (* chunk 256) lid.x)))
        (when (< block BLOCKS)
          (+= energy (load partials block)))))
    (set! (at energies tid) energy)
    (barrier)
    (unroll (step 7 -1 -1)
      (let ((stride (<< 1u32 (cast U32 step))))
        (when (< tid stride)
          (set! (at energies tid) (+ (at energies tid) (at energies (+ tid stride)))))
        (barrier)))
    (when (< idx TOTAL)
      (let ((gain (/ 1.0f (+ (sqrt (/ (at energies 0u32) (cast F32 TOTAL))) 1e-6f)))
            (value (load symbols idx)))
        (store symbols idx (cf32 (* value.re gain) (* value.im gain)))))))
)samurai";

constexpr std::array<std::pair<const char*, const char*>, 2> kKernels = {{
    {kDifferenceKernelName, kDifferenceKernelSource},
    {kScaleKernelName, kScaleKernelSource},
}};

struct DabDemodScalars {
    U64 offsetIn;
};

}  // namespace

template<DeviceType D>
struct DabDemodImplSamurai : public DabDemodImpl,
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
    std::array<bool, kKernels.size()> kernelCreated = {};
    std::array<Samurai::SpecMap, kKernels.size()> specs;
    Tensor partials;
    U64 blockCount = 0;
};

template<DeviceType D>
Result DabDemodImplSamurai<D>::validate() {
    JST_CHECK(DabDemodImpl::validate());

    if (!inputs().contains("spectra")) {
        return Result::SUCCESS;
    }

    const Tensor& spectraTensor = inputs().at("spectra").tensor;
    if (spectraTensor.validShape() && spectraTensor.size() > 0 && spectraTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_DAB_DEMOD_SAMURAI] Unsupported 'spectra' data type: {}.", spectraTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result DabDemodImplSamurai<D>::create() {
    JST_CHECK(DabDemodImpl::create());

    const U64 total = symbols.size();
    blockCount = (total + kThreadsPerBlock - 1) / kThreadsPerBlock;
    JST_CHECK(partials.create(this->device(), DataType::F32, {blockCount}));

    specs[0] = {
        {"TOTAL", total},
        {"CARRIERS", kCarriers},
        {"HALF_CARRIERS", kHalfCarriers},
        {"LOWEST_BIN", kLowestBin},
        {"SYMBOL_STRIDE", spectra.stride(0)},
        {"BIN_STRIDE", spectra.stride(1)},
    };
    specs[1] = {
        {"TOTAL", total},
        {"BLOCKS", blockCount},
        {"CHUNKS", (blockCount + kThreadsPerBlock - 1) / kThreadsPerBlock},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result DabDemodImplSamurai<D>::computeInitialize() {
    for (U64 index = 0; index < kKernels.size(); ++index) {
        const Result result = this->createKernel(kKernels[index].first, kKernels[index].second, specs[index]);
        if (result != Result::SUCCESS) {
            JST_CHECK(computeDeinitialize());
            return result;
        }
        kernelCreated[index] = true;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result DabDemodImplSamurai<D>::computeSubmit(const Handle& handle) {
    const DabDemodScalars scalars{spectra.offset()};
    const Extent3D<U64> grid = {blockCount, 1, 1};
    JST_CHECK(this->scheduleKernel(kDifferenceKernelName, handle, grid, {&spectra, &symbols, &partials},
                                   &scalars, sizeof(scalars)));

    return this->scheduleKernel(kScaleKernelName, handle, grid, {&symbols, &partials});
}

template<DeviceType D>
Result DabDemodImplSamurai<D>::computeDeinitialize() {
    for (U64 index = 0; index < kKernels.size(); ++index) {
        if (kernelCreated[index]) {
            JST_CHECK(this->destroyKernel(kKernels[index].first));
        }
        kernelCreated[index] = false;
    }

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(DabDemodImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(DabDemodImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(DabDemodImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
