#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kDeinterleaverKernelName = "deinterleaver_kernel";
constexpr const char* kDeinterleaverKernelSource = R"samurai(
(kernel deinterleaver_kernel
  (workgroup 256 1 1)
  (spec (N U64) (ROW_LENGTH U64) (T Type))
  (params
    (in          (Buf T))
    (permutation (Buf U32))
    (out         (MutBuf T))
    (offsetIn    U64)
    (firstIndex  U64))
  (let ((idx (+ firstIndex gid.x)))
    (when (< idx N)
      (let ((row (/ idx ROW_LENGTH))
            (column (% idx ROW_LENGTH))
            (source (+ (* row ROW_LENGTH) (cast U64 (load permutation column)))))
        (store out idx (load in (+ offsetIn source)))))))
)samurai";

constexpr const char* kTimeScatterKernelName = "deinterleaver_time_scatter_kernel";
constexpr const char* kTimeScatterKernelSource = R"samurai(
(kernel deinterleaver_time_scatter_kernel
  (workgroup 256 1 1)
  (spec (ROW_LENGTH U64) (RING_BLOCKS U64) (T Type))
  (params
    (in        (Buf T))
    (ring      (MutBuf T))
    (offsetIn  U64)
    (cells     U64)
    (rows      U64)
    (startRow  U64)
    (origin    U64)
    (base      U64)
    (baseBlock U64))
  (let ((idx gid.x))
    (when (< idx cells)
      (let ((row (% (+ startRow idx) rows))
            (absolute (+ origin idx))
            (delay (+ (* rows row) base)))
        (when (>= absolute delay)
          (let ((target (- absolute delay))
                (block (/ target ROW_LENGTH)))
            (when (< block RING_BLOCKS)
              (let ((slot (% (+ baseBlock block) RING_BLOCKS)))
                (store ring (+ (* slot ROW_LENGTH) (% target ROW_LENGTH)) (load in (+ offsetIn idx)))))))))))
)samurai";

constexpr const char* kTimeGatherKernelName = "deinterleaver_time_gather_kernel";
constexpr const char* kTimeGatherKernelSource = R"samurai(
(kernel deinterleaver_time_gather_kernel
  (workgroup 256 1 1)
  (spec (ROW_LENGTH U64) (RING_BLOCKS U64) (T Type))
  (params
    (ring      (Buf T))
    (out       (MutBuf T))
    (count     U64)
    (baseBlock U64))
  (let ((idx gid.x))
    (when (< idx count)
      (let ((slot (% (+ baseBlock (/ idx ROW_LENGTH)) RING_BLOCKS)))
        (store out idx (load ring (+ (* slot ROW_LENGTH) (% idx ROW_LENGTH))))))))
)samurai";

struct DeinterleaverPermuteScalars {
    U64 offsetIn;
    U64 firstIndex;
};

struct DeinterleaverScatterScalars {
    U64 offsetIn;
    U64 cells;
    U64 rows;
    U64 startRow;
    U64 origin;
    U64 base;
    U64 baseBlock;
};

struct DeinterleaverGatherScalars {
    U64 count;
    U64 baseBlock;
};

U64 GroupsFor(const U64 count) {
    return (count + kThreadsPerBlock - 1) / kThreadsPerBlock;
}

}  // namespace

template<DeviceType D>
struct DeinterleaverImplSamurai : public DeinterleaverImpl,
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
    bool kernelCreated = false;
    Tensor permutationTensor;
    Tensor ring;
    Samurai::SpecMap specs;
};

template<DeviceType D>
Result DeinterleaverImplSamurai<D>::validate() {
    JST_CHECK(DeinterleaverImpl::validate());

    if (candidate()->mode == "atsc1_byte" || candidate()->mode == "dab_time") {
        JST_ERROR("[MODULE_DEINTERLEAVER_SAMURAI] Mode '{}' is only available on the CPU.", candidate()->mode);
        return Result::ERROR;
    }

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() == DataType::U8 && !DeinterleaverImpl::AcceptsBytes(candidate()->mode)) {
        JST_ERROR("[MODULE_DEINTERLEAVER_SAMURAI] Mode '{}' does not accept U8 input.", candidate()->mode);
        return Result::ERROR;
    }

    if (candidate()->mode == "atsc3_time") {
        if (inputTensor.dtype() != DataType::CF32 && inputTensor.dtype() != DataType::F32) {
            JST_ERROR("[MODULE_DEINTERLEAVER_SAMURAI] Mode 'atsc3_time' needs CF32 or F32 input ({}).",
                      inputTensor.dtype());
            return Result::ERROR;
        }
    } else if (inputTensor.dtype() != DataType::CF32 && inputTensor.dtype() != DataType::F32 &&
               inputTensor.dtype() != DataType::U8) {
        JST_ERROR("[MODULE_DEINTERLEAVER_SAMURAI] Unsupported input data type: {}.",
                  inputTensor.dtype());
        return Result::ERROR;
    }

    const U64 blockCount = inputTensor.size() / kThreadsPerBlock +
                           (inputTensor.size() % kThreadsPerBlock != 0);
    if (candidate()->mode == "atsc3_time" && blockCount > this->maxGridSize().x) {
        JST_ERROR("[MODULE_DEINTERLEAVER_SAMURAI] Input size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result DeinterleaverImplSamurai<D>::create() {
    JST_CHECK(DeinterleaverImpl::create());

    if (timeInterleaved) {
        JST_CHECK(ring.create(device(), input.dtype(), {ringBlocks * rowLength}));
        specs = {
            {"ROW_LENGTH", rowLength},
            {"RING_BLOCKS", ringBlocks},
            {"T", input.dtype()},
        };
        return Result::SUCCESS;
    }

    Buffer::Config permutationConfig{};
    permutationConfig.residency = Residency::Shared;
    JST_CHECK(permutationTensor.create(device(), DataType::U32, {rowLength}, permutationConfig));
    JST_CHECK(permutationTensor.copyFrom(permutationCpu));

    specs = {
        {"N", output.size()},
        {"ROW_LENGTH", rowLength},
        {"T", input.dtype()},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result DeinterleaverImplSamurai<D>::computeInitialize() {
    if (timeInterleaved) {
        JST_CHECK(this->createKernel(kTimeScatterKernelName, kTimeScatterKernelSource, specs));
        if (this->createKernel(kTimeGatherKernelName, kTimeGatherKernelSource, specs) != Result::SUCCESS) {
            JST_CHECK(this->destroyKernel(kTimeScatterKernelName));
            return Result::ERROR;
        }
    } else {
        JST_CHECK(this->createKernel(kDeinterleaverKernelName, kDeinterleaverKernelSource, specs));
    }
    kernelCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
void DeinterleaverImplSamurai<D>::computePlan(Samurai::Plan& plan) const {
    if (timeInterleaved) {
        return;
    }

    const U64 dispatchElements = this->maxGridSize().x * kThreadsPerBlock;
    for (U64 firstIndex = 0; firstIndex < output.size(); firstIndex += dispatchElements) {
        const DeinterleaverPermuteScalars scalars{input.offset(), firstIndex};
        const Extent3D<U64> grid = {
            GroupsFor(std::min(dispatchElements, output.size() - firstIndex)),
            1,
            1,
        };
        plan.dispatch(kDeinterleaverKernelName, grid, {&input, &permutationTensor, &output}, scalars);
    }
}

template<DeviceType D>
Result DeinterleaverImplSamurai<D>::computeSubmit(const Handle& handle) {
    DeinterleaverTimePlan plan;
    JST_CHECK(planTime(plan));

    if (plan.cells > 0) {
        const DeinterleaverScatterScalars scalars{
            input.offset(), plan.cells, plan.rows, plan.startRow, plan.origin, plan.base, plan.baseBlock,
        };
        JST_CHECK(this->scheduleKernel(kTimeScatterKernelName, handle, {GroupsFor(plan.cells), 1, 1},
                                       {&input, &ring}, &scalars, sizeof(scalars)));
    }

    if (plan.ready > 0) {
        const DeinterleaverGatherScalars scalars{plan.ready * rowLength, plan.baseBlock};
        JST_CHECK(this->scheduleKernel(kTimeGatherKernelName, handle, {GroupsFor(scalars.count), 1, 1},
                                       {&ring, &output}, &scalars, sizeof(scalars)));
    }

    return (plan.ready > 0) ? Result::SUCCESS : Result::SKIP;
}

template<DeviceType D>
Result DeinterleaverImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated && timeInterleaved) {
        JST_CHECK(this->destroyKernel(kTimeScatterKernelName));
        JST_CHECK(this->destroyKernel(kTimeGatherKernelName));
    } else if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kDeinterleaverKernelName));
    }
    kernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(DeinterleaverImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(DeinterleaverImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(DeinterleaverImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
