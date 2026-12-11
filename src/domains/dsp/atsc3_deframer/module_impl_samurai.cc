#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/memory/attributes.hh>

#include <array>
#include <optional>
#include <string>
#include <utility>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr const char* kCellsKernelName = "atsc3_deframer_cells_kernel";
constexpr const char* kReliabilityKernelName = "atsc3_deframer_reliability_kernel";

std::string GatherKernelSource(const std::string& name) {
    return "(kernel " + name + R"samurai(
  (workgroup 256 1 1)
  (spec (N U64) (IS_COMPLEX Bool) (T Type))
  (params
    (preamble       (Buf T))
    (payload        (Buf T))
    (out            (MutBuf T))
    (offsetPreamble U64)
    (offsetPayload  U64)
    (preambleStart  U64)
    (preambleCount  U64)
    (start          U64)
    (count          U64))
  (let ((idx gid.x))
    (when (< idx N)
      (when (< idx count)
        (let ((address (+ start idx)))
          (when (< address preambleCount)
            (store out idx (load preamble (+ offsetPreamble (+ preambleStart address)))))
          (when (>= address preambleCount)
            (store out idx (load payload (+ offsetPayload (- address preambleCount)))))))
      (when (>= idx count)
        (when-const (== IS_COMPLEX 0)
          (store out idx 0.0f))
        (when-const (== IS_COMPLEX 1)
          (store out idx (cf32 0.0f 0.0f)))))))
)samurai";
}

struct GatherScalars {
    U64 offsetPreamble;
    U64 offsetPayload;
    U64 preambleStart;
    U64 preambleCount;
    U64 start;
    U64 count;
};

}  // namespace

template<DeviceType D>
struct Atsc3DeframerImplSamurai : public Atsc3DeframerImpl,
                                  public SamuraiRuntimeContext<D>,
                                  public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    bool kernelsCreated = false;
};

template<DeviceType D>
Result Atsc3DeframerImplSamurai<D>::validate() {
    JST_CHECK(Atsc3DeframerImpl::validate());

    const std::array<std::pair<const char*, DataType>, 5> expected = {{
        {"preambleCells", DataType::CF32},
        {"payloadCells", DataType::CF32},
        {"detail", DataType::U8},
        {"preambleReliability", DataType::F32},
        {"payloadReliability", DataType::F32},
    }};
    U64 capacity = 0;
    for (const auto& [key, dtype] : expected) {
        if (!inputs().contains(key)) {
            continue;
        }
        const Tensor& tensor = inputs().at(key).tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != dtype) {
            JST_ERROR("[MODULE_ATSC3_DEFRAMER_SAMURAI] Unsupported '{}' data type: {}.", key, tensor.dtype());
            return Result::ERROR;
        }
        if (std::string(key) == "preambleCells" || std::string(key) == "payloadCells") {
            capacity += tensor.size();
        }
    }

    if ((capacity + kThreadsPerBlock - 1) / kThreadsPerBlock > this->maxGridSize().x) {
        JST_ERROR("[MODULE_ATSC3_DEFRAMER_SAMURAI] Cell count exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result Atsc3DeframerImplSamurai<D>::computeInitialize() {
    JST_CHECK(this->createKernel(kCellsKernelName, GatherKernelSource(kCellsKernelName), {
        {"N", cells.size()},
        {"IS_COMPLEX", true},
        {"T", DataType::CF32},
    }));
    if (hasReliability) {
        JST_CHECK(this->createKernel(kReliabilityKernelName, GatherKernelSource(kReliabilityKernelName), {
            {"N", reliability.size()},
            {"IS_COMPLEX", false},
            {"T", DataType::F32},
        }));
    }
    kernelsCreated = true;

    return Result::SUCCESS;
}

template<DeviceType D>
Result Atsc3DeframerImplSamurai<D>::computeSubmit(const Handle& handle) {
    std::optional<U64> signalingCells;
    std::optional<U64> plpStart;
    std::optional<U64> plpSize;
    JST_CHECK(ReadAttribute(detail, "signalingCells", signalingCells));
    JST_CHECK(ReadAttribute(detail, "plpStart", plpStart));
    JST_CHECK(ReadAttribute(detail, "plpSize", plpSize));

    const U64 preambleStart = signalingCells.value_or(0);
    const U64 start = plpStart.value_or(0);
    U64 count = plpSize.value_or(0);
    const bool fits = preambleStart > 0 && preambleStart <= preambleCells.size() &&
                      start + count <= preambleCells.size() - preambleStart + payloadCells.size();
    if (!fits) {
        count = 0;
    }

    const U64 preambleCount = fits ? preambleCells.size() - preambleStart : 0;
    const Extent3D<U64> grid = {(cells.size() + kThreadsPerBlock - 1) / kThreadsPerBlock, 1, 1};

    const GatherScalars cellScalars{
        preambleCells.offset(), payloadCells.offset(), preambleStart, preambleCount, start, count,
    };
    JST_CHECK(this->scheduleKernel(kCellsKernelName, handle, grid, {&preambleCells, &payloadCells, &cells},
                                   &cellScalars, sizeof(cellScalars)));

    if (hasReliability) {
        const GatherScalars reliabilityScalars{
            preambleReliability.offset(), payloadReliability.offset(), preambleStart, preambleCount, start, count,
        };
        JST_CHECK(this->scheduleKernel(kReliabilityKernelName, handle, grid,
                                       {&preambleReliability, &payloadReliability, &reliability},
                                       &reliabilityScalars, sizeof(reliabilityScalars)));
    }

    state->cellCount.store(count, std::memory_order_relaxed);
    plpCells.publish(count);

    return Result::SUCCESS;
}

template<DeviceType D>
Result Atsc3DeframerImplSamurai<D>::computeDeinitialize() {
    if (kernelsCreated) {
        JST_CHECK(this->destroyKernel(kCellsKernelName));
        if (hasReliability) {
            JST_CHECK(this->destroyKernel(kReliabilityKernelName));
        }
    }
    kernelsCreated = false;

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(Atsc3DeframerImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(Atsc3DeframerImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(Atsc3DeframerImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
