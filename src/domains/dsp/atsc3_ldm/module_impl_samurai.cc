#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <limits>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxIndex = std::numeric_limits<U32>::max();
constexpr const char* kCancelKernelName = "atsc3_ldm_cancel_kernel";
constexpr const char* kEmitCellsKernelName = "atsc3_ldm_emit_cells_kernel";
constexpr const char* kCarryCellsKernelName = "atsc3_ldm_carry_cells_kernel";
constexpr const char* kEmitReliabilityKernelName = "atsc3_ldm_emit_reliability_kernel";
constexpr const char* kCarryReliabilityKernelName = "atsc3_ldm_carry_reliability_kernel";

constexpr const char* kCancelKernelSource = R"samurai(
(kernel atsc3_ldm_cancel_kernel
  (workgroup 256 1 1)
  (spec (CORE_BITS U64))
  (params
    (cells       (Buf CF32))
    (coreBits    (Buf U8))
    (points      (Buf CF32))
    (cancelled   (MutBuf CF32))
    (count       U32)
    (cellsOffset U32)
    (bitsOffset  U32)
    (cellScale   F32)
    (coreScale   F32))
  (let ((idx (cast U32 gid.x)))
    (when (< idx count)
      (let ((symbol 0u32)
            (bitBase (+ bitsOffset (* idx (cast U32 CORE_BITS)))))
        (unroll (bit 0 CORE_BITS)
          (let ((one (select (!= (load coreBits (+ bitBase (cast U32 bit))) (cast U8 0u32)) 1u32 0u32)))
            (set! symbol (| (<< symbol 1u32) one))))
        (let ((cell (load cells (+ cellsOffset idx)))
              (core (load points symbol)))
          (store cancelled idx (cf32 (- (* cell.re cellScale) (* core.re coreScale))
                                     (- (* cell.im cellScale) (* core.im coreScale)))))))))
)samurai";

constexpr const char* kEmitKernelSource = R"samurai(
(kernel atsc3_ldm_emit_kernel
  (workgroup 256 1 1)
  (spec (T Type))
  (params
    (carry        (Buf T))
    (source       (Buf T))
    (out          (MutBuf T))
    (total        U32)
    (count        U32)
    (oldCarry     U32)
    (skip         U32)
    (sourceOffset U32))
  (let ((idx (cast U32 gid.x)))
    (when (< idx total)
      (if (< idx count)
        (if (< idx oldCarry)
          (store out idx (load carry idx))
          (store out idx (load source (+ sourceOffset (+ skip (- idx oldCarry))))))
        (store out idx (cast T 0.0f))))))
)samurai";

constexpr const char* kCarryKernelSource = R"samurai(
(kernel atsc3_ldm_carry_kernel
  (workgroup 256 1 1)
  (spec (T Type))
  (params
    (source       (Buf T))
    (carry        (MutBuf T))
    (count        U32)
    (sourceOffset U32)
    (writeOffset  U32))
  (let ((idx (cast U32 gid.x)))
    (when (< idx count)
      (store carry (+ writeOffset idx) (load source (+ sourceOffset idx))))))
)samurai";

struct Atsc3LdmCancelScalars {
    U32 count;
    U32 cellsOffset;
    U32 bitsOffset;
    F32 cellScale;
    F32 coreScale;
};

struct Atsc3LdmEmitScalars {
    U32 total;
    U32 count;
    U32 oldCarry;
    U32 skip;
    U32 sourceOffset;
};

struct Atsc3LdmCarryScalars {
    U32 count;
    U32 sourceOffset;
    U32 writeOffset;
};

U64 GroupsFor(const U64 count) {
    return (count + kThreadsPerBlock - 1) / kThreadsPerBlock;
}

}  // namespace

template<DeviceType D>
struct Atsc3LdmImplSamurai : public Atsc3LdmImpl,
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
    bool cancelKernelCreated = false;
    bool emitCellsKernelCreated = false;
    bool carryCellsKernelCreated = false;
    bool emitReliabilityKernelCreated = false;
    bool carryReliabilityKernelCreated = false;
    Tensor constellationTensor;
    Tensor cancelledTensor;
    Tensor carryTensor;
    Tensor carryReliabilityTensor;
    Samurai::SpecMap cancelSpecs;
};

template<DeviceType D>
Result Atsc3LdmImplSamurai<D>::validate() {
    JST_CHECK(Atsc3LdmImpl::validate());

    U64 largestCount = 0;

    if (inputs().contains("cells")) {
        const Tensor& cellsTensor = inputs().at("cells").tensor;
        if (cellsTensor.validShape() && cellsTensor.size() > 0) {
            if (cellsTensor.dtype() != DataType::CF32) {
                JST_ERROR("[MODULE_ATSC3_LDM_SAMURAI] Unsupported 'cells' data type: {}.", cellsTensor.dtype());
                return Result::ERROR;
            }
            if (cellsTensor.size() > kMaxIndex || cellsTensor.offset() > kMaxIndex - cellsTensor.size()) {
                JST_ERROR("[MODULE_ATSC3_LDM_SAMURAI] Input 'cells' exceeds the 32-bit index range.");
                return Result::ERROR;
            }
            largestCount = std::max(largestCount, cellsTensor.size());
        }
    }

    if (inputs().contains("coreBits")) {
        const Tensor& bitsTensor = inputs().at("coreBits").tensor;
        if (bitsTensor.validShape() && bitsTensor.size() > 0) {
            if (bitsTensor.dtype() != DataType::U8) {
                JST_ERROR("[MODULE_ATSC3_LDM_SAMURAI] Unsupported 'coreBits' data type: {}.", bitsTensor.dtype());
                return Result::ERROR;
            }
            if (bitsTensor.size() > kMaxIndex || bitsTensor.offset() > kMaxIndex - bitsTensor.size()) {
                JST_ERROR("[MODULE_ATSC3_LDM_SAMURAI] Input 'coreBits' exceeds the 32-bit index range.");
                return Result::ERROR;
            }
        }
    }

    if (inputs().contains("reliability")) {
        const Tensor& reliabilityTensor = inputs().at("reliability").tensor;
        if (reliabilityTensor.validShape() && reliabilityTensor.size() > 0) {
            if (reliabilityTensor.dtype() != DataType::F32) {
                JST_ERROR("[MODULE_ATSC3_LDM_SAMURAI] Unsupported 'reliability' data type: {}.",
                          reliabilityTensor.dtype());
                return Result::ERROR;
            }
            if (reliabilityTensor.size() > kMaxIndex || reliabilityTensor.offset() > kMaxIndex - reliabilityTensor.size()) {
                JST_ERROR("[MODULE_ATSC3_LDM_SAMURAI] Input 'reliability' exceeds the 32-bit index range.");
                return Result::ERROR;
            }
        }
    }

    if (validatedOutputSize > kMaxIndex) {
        JST_ERROR("[MODULE_ATSC3_LDM_SAMURAI] Output size ({}) exceeds the 32-bit index range.", validatedOutputSize);
        return Result::ERROR;
    }
    largestCount = std::max(largestCount, validatedOutputSize);

    if (GroupsFor(largestCount) > this->maxGridSize().x) {
        JST_ERROR("[MODULE_ATSC3_LDM_SAMURAI] Cell count exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result Atsc3LdmImplSamurai<D>::create() {
    JST_CHECK(Atsc3LdmImpl::create());

    Buffer::Config constellationConfig{};
    constellationConfig.residency = Residency::Shared;
    JST_CHECK(constellationTensor.create(device(), DataType::CF32, constellationCpu.shape(), constellationConfig));
    JST_CHECK(constellationTensor.copyFrom(constellationCpu));

    JST_CHECK(cancelledTensor.create(device(), DataType::CF32, {coreRowCount * coreBlockLength}));
    JST_CHECK(carryTensor.create(device(), DataType::CF32, {enhancedBlockLength}));
    if (hasReliability) {
        JST_CHECK(carryReliabilityTensor.create(device(), DataType::F32, {enhancedBlockLength}));
    }

    cancelSpecs = {
        {"CORE_BITS", coreBitsPerCell},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result Atsc3LdmImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kCancelKernelName, kCancelKernelSource, cancelSpecs));
    cancelKernelCreated = true;

    Result result = this->createKernel(kEmitCellsKernelName, kEmitKernelSource, {{"T", DataType::CF32}});
    if (result != Result::SUCCESS) {
        JST_CHECK(computeDeinitialize());
        return result;
    }
    emitCellsKernelCreated = true;

    result = this->createKernel(kCarryCellsKernelName, kCarryKernelSource, {{"T", DataType::CF32}});
    if (result != Result::SUCCESS) {
        JST_CHECK(computeDeinitialize());
        return result;
    }
    carryCellsKernelCreated = true;

    if (hasReliability) {
        result = this->createKernel(kEmitReliabilityKernelName, kEmitKernelSource, {{"T", DataType::F32}});
        if (result != Result::SUCCESS) {
            JST_CHECK(computeDeinitialize());
            return result;
        }
        emitReliabilityKernelCreated = true;

        result = this->createKernel(kCarryReliabilityKernelName, kCarryKernelSource, {{"T", DataType::F32}});
        if (result != Result::SUCCESS) {
            JST_CHECK(computeDeinitialize());
            return result;
        }
        carryReliabilityKernelCreated = true;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result Atsc3LdmImplSamurai<D>::computeSubmit(const Handle& handle) {
    Atsc3LdmPlan plan;
    JST_CHECK(planCancel(plan));

    if (plan.coreRows == 0) {
        return Result::SKIP;
    }

    if (plan.incomingCells > 0) {
        const Atsc3LdmCancelScalars cancelScalars{
            static_cast<U32>(plan.incomingCells),
            static_cast<U32>(cells.offset()),
            static_cast<U32>(coreBits.offset()),
            plan.cellScale,
            plan.coreScale,
        };
        JST_CHECK(this->scheduleKernel(kCancelKernelName, handle, {GroupsFor(plan.incomingCells), 1, 1},
                                       {&cells, &coreBits, &constellationTensor, &cancelledTensor},
                                       &cancelScalars, sizeof(cancelScalars)));
    }

    const Extent3D<U64> emitGrid = {GroupsFor(output.size()), 1, 1};
    const Atsc3LdmEmitScalars emitScalars{
        static_cast<U32>(output.size()),
        static_cast<U32>(plan.ready * enhancedBlockLength),
        static_cast<U32>(plan.oldCarry),
        static_cast<U32>(plan.skip),
        0u,
    };
    JST_CHECK(this->scheduleKernel(kEmitCellsKernelName, handle, emitGrid,
                                   {&carryTensor, &cancelledTensor, &output},
                                   &emitScalars, sizeof(emitScalars)));
    if (hasReliability) {
        const Atsc3LdmEmitScalars reliabilityScalars{
            static_cast<U32>(outputReliability.size()),
            static_cast<U32>(plan.ready * enhancedBlockLength),
            static_cast<U32>(plan.oldCarry),
            static_cast<U32>(plan.skip),
            static_cast<U32>(reliability.offset()),
        };
        JST_CHECK(this->scheduleKernel(kEmitReliabilityKernelName, handle, emitGrid,
                                       {&carryReliabilityTensor, &reliability, &outputReliability},
                                       &reliabilityScalars, sizeof(reliabilityScalars)));
    }

    if (plan.carryCopyCount > 0) {
        const Atsc3LdmCarryScalars carryScalars{
            static_cast<U32>(plan.carryCopyCount),
            static_cast<U32>(plan.carrySourceOffset),
            static_cast<U32>(plan.carryWriteOffset),
        };
        JST_CHECK(this->scheduleKernel(kCarryCellsKernelName, handle, {GroupsFor(plan.carryCopyCount), 1, 1},
                                       {&cancelledTensor, &carryTensor},
                                       &carryScalars, sizeof(carryScalars)));
        if (hasReliability) {
            const Atsc3LdmCarryScalars reliabilityCarryScalars{
                static_cast<U32>(plan.carryCopyCount),
                static_cast<U32>(reliability.offset() + plan.carrySourceOffset),
                static_cast<U32>(plan.carryWriteOffset),
            };
            JST_CHECK(this->scheduleKernel(kCarryReliabilityKernelName, handle, {GroupsFor(plan.carryCopyCount), 1, 1},
                                           {&reliability, &carryReliabilityTensor},
                                           &reliabilityCarryScalars, sizeof(reliabilityCarryScalars)));
        }
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result Atsc3LdmImplSamurai<D>::computeDeinitialize() {
    if (carryReliabilityKernelCreated) {
        JST_CHECK(this->destroyKernel(kCarryReliabilityKernelName));
    }
    carryReliabilityKernelCreated = false;

    if (emitReliabilityKernelCreated) {
        JST_CHECK(this->destroyKernel(kEmitReliabilityKernelName));
    }
    emitReliabilityKernelCreated = false;

    if (carryCellsKernelCreated) {
        JST_CHECK(this->destroyKernel(kCarryCellsKernelName));
    }
    carryCellsKernelCreated = false;

    if (emitCellsKernelCreated) {
        JST_CHECK(this->destroyKernel(kEmitCellsKernelName));
    }
    emitCellsKernelCreated = false;

    if (cancelKernelCreated) {
        JST_CHECK(this->destroyKernel(kCancelKernelName));
    }
    cancelKernelCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(Atsc3LdmImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(Atsc3LdmImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(Atsc3LdmImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
