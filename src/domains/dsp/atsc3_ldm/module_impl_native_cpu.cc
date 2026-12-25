#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct Atsc3LdmImplNativeCpu : public Atsc3LdmImpl,
                               public NativeCpuRuntimeContext,
                               public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    std::vector<CF32> cancelled;
    std::vector<CF32> carry;
    std::vector<F32> carryReliability;
};

Result Atsc3LdmImplNativeCpu::validate() {
    JST_CHECK(Atsc3LdmImpl::validate());

    if (inputs().contains("cells")) {
        const Tensor& cellsTensor = inputs().at("cells").tensor;
        if (cellsTensor.validShape() && cellsTensor.size() > 0 && cellsTensor.dtype() != DataType::CF32) {
            JST_ERROR("[MODULE_ATSC3_LDM_NATIVE_CPU] Unsupported 'cells' data type: {}.", cellsTensor.dtype());
            return Result::ERROR;
        }
    }

    if (inputs().contains("coreBits")) {
        const Tensor& bitsTensor = inputs().at("coreBits").tensor;
        if (bitsTensor.validShape() && bitsTensor.size() > 0 && bitsTensor.dtype() != DataType::U8) {
            JST_ERROR("[MODULE_ATSC3_LDM_NATIVE_CPU] Unsupported 'coreBits' data type: {}.", bitsTensor.dtype());
            return Result::ERROR;
        }
    }

    if (inputs().contains("reliability")) {
        const Tensor& reliabilityTensor = inputs().at("reliability").tensor;
        if (reliabilityTensor.validShape() && reliabilityTensor.size() > 0 &&
            reliabilityTensor.dtype() != DataType::F32) {
            JST_ERROR("[MODULE_ATSC3_LDM_NATIVE_CPU] Unsupported 'reliability' data type: {}.",
                      reliabilityTensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc3LdmImplNativeCpu::create() {
    JST_CHECK(Atsc3LdmImpl::create());

    cancelled.assign(coreRowCount * coreBlockLength, CF32{});
    carry.assign(enhancedBlockLength, CF32{});
    if (hasReliability) {
        carryReliability.assign(enhancedBlockLength, 0.0f);
    }

    return Result::SUCCESS;
}

Result Atsc3LdmImplNativeCpu::computeSubmit() {
    Atsc3LdmPlan plan;
    JST_CHECK(planCancel(plan));

    if (plan.coreRows == 0) {
        return Result::SKIP;
    }

    const CF32* sourceCells = cells.data<CF32>();
    const U8* bits = coreBits.data<U8>();
    const CF32* points = constellationCpu.data<CF32>();

    for (U64 index = 0; index < plan.incomingCells; ++index) {
        U64 symbol = 0;
        const U64 bitBase = index * coreBitsPerCell;
        for (U64 bit = 0; bit < coreBitsPerCell; ++bit) {
            symbol = (symbol << 1) | static_cast<U64>(bits[bitBase + bit] != 0 ? 1 : 0);
        }
        cancelled[index] = sourceCells[index] * plan.cellScale - points[symbol] * plan.coreScale;
    }

    const U64 outputCells = plan.ready * enhancedBlockLength;
    CF32* destination = output.data<CF32>();
    if (outputCells > 0) {
        const U64 fromCarry = std::min(plan.oldCarry, outputCells);
        std::copy_n(carry.data(), fromCarry, destination);
        std::copy_n(cancelled.data() + plan.skip, outputCells - fromCarry, destination + fromCarry);
    }
    std::fill(destination + outputCells, destination + output.size(), CF32{});

    if (plan.carryCopyCount > 0) {
        std::copy_n(cancelled.data() + plan.carrySourceOffset,
                    plan.carryCopyCount,
                    carry.data() + plan.carryWriteOffset);
    }

    if (hasReliability) {
        const F32* sourceReliability = reliability.data<F32>();
        F32* destinationReliability = outputReliability.data<F32>();
        if (outputCells > 0) {
            const U64 fromCarry = std::min(plan.oldCarry, outputCells);
            std::copy_n(carryReliability.data(), fromCarry, destinationReliability);
            std::copy_n(sourceReliability + plan.skip, outputCells - fromCarry, destinationReliability + fromCarry);
        }
        std::fill(destinationReliability + outputCells, destinationReliability + outputReliability.size(), 0.0f);
        if (plan.carryCopyCount > 0) {
            std::copy_n(sourceReliability + plan.carrySourceOffset,
                        plan.carryCopyCount,
                        carryReliability.data() + plan.carryWriteOffset);
        }
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(Atsc3LdmImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
