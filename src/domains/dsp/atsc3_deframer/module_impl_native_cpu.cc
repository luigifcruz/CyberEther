#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <array>
#include <string>
#include <utility>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct Atsc3DeframerImplNativeCpu : public Atsc3DeframerImpl,
                                    public NativeCpuRuntimeContext,
                                    public Scheduler::Context {
 public:
    Result validate() final;

    Result computeSubmit() override;

 private:
    template<typename T>
    void gather(const T* preamble, const T* payload, U64 preambleStart, U64 start, U64 count, T* output) const;
};

Result Atsc3DeframerImplNativeCpu::validate() {
    JST_CHECK(Atsc3DeframerImpl::validate());

    const std::array<std::pair<const char*, DataType>, 5> expected = {{
        {"preambleCells", DataType::CF32},
        {"payloadCells", DataType::CF32},
        {"detail", DataType::U8},
        {"preambleReliability", DataType::F32},
        {"payloadReliability", DataType::F32},
    }};
    for (const auto& [key, dtype] : expected) {
        if (!inputs().contains(key)) {
            continue;
        }
        const Tensor& tensor = inputs().at(key).tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != dtype) {
            JST_ERROR("[MODULE_ATSC3_DEFRAMER_NATIVE_CPU] Unsupported '{}' data type: {}.", key, tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

template<typename T>
void Atsc3DeframerImplNativeCpu::gather(const T* preamble,
                                        const T* payload,
                                        const U64 preambleStart,
                                        const U64 start,
                                        const U64 count,
                                        T* output) const {
    const U64 preambleCount = preambleCells.size() - preambleStart;
    for (U64 index = 0; index < count; ++index) {
        const U64 address = start + index;
        output[index] = (address < preambleCount) ? preamble[preambleStart + address]
                                                  : payload[address - preambleCount];
    }
    std::fill(output + count, output + cells.size(), T{});
}

Result Atsc3DeframerImplNativeCpu::computeSubmit() {
    Atsc3DeframerPlan plan;
    JST_CHECK(planGather(plan));

    gather(preambleCells.data<CF32>(), payloadCells.data<CF32>(), plan.preambleStart, plan.start, plan.count,
           cells.data<CF32>());
    if (hasReliability) {
        gather(preambleReliability.data<F32>(), payloadReliability.data<F32>(), plan.preambleStart, plan.start,
               plan.count, reliability.data<F32>());
    }

    state->cellCount.store(plan.count, std::memory_order_relaxed);
    plpCells.publish(plan.count);

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(Atsc3DeframerImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
