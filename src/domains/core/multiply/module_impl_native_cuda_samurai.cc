#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <limits>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kMultiplyKernelName = "multiply_samurai";
constexpr const char* kMultiplyKernelSource = R"samurai(
(kernel multiply_samurai
  (workgroup 256 1 1)
  (spec (N U64) (RANK U64) (CONTIGUOUS Bool) (T Type)
        (SHAPE (Array U64)) (STRIDE_A (Array U64)) (STRIDE_B (Array U64)))
  (params
    (a       (Buf T))
    (b       (Buf T))
    (c       (MutBuf T))
    (offsetA U64)
    (offsetB U64))
  (let ((idx gid.x))
    (when (< idx N)
      (when-const (== CONTIGUOUS 1)
        (store c idx (* (load a (+ offsetA idx)) (load b (+ offsetB idx)))))
      (when-const (== CONTIGUOUS 0)
        (let ((rem idx)
              (idxA 0u64)
              (idxB 0u64))
          (unroll (axis (- RANK 1) -1 -1)
            (let ((dim (at SHAPE axis))
                  (coord (% rem dim)))
              (set! rem (/ rem dim))
              (+= idxA (* coord (at STRIDE_A axis)))
              (+= idxB (* coord (at STRIDE_B axis)))))
          (store c idx (* (load a (+ offsetA idxA)) (load b (+ offsetB idxB)))))))))
)samurai";

}  // namespace

struct MultiplyImplNativeCudaSamurai : public MultiplyImpl,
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
    Samurai::SpecMap specs;
};

Result MultiplyImplNativeCudaSamurai::validate() {
    JST_CHECK(MultiplyImpl::validate());

    if (!validatedA.validShape() || !validatedB.validShape() || validatedOutputElementCount == 0) {
        return Result::SUCCESS;
    }

    if (validatedA.dtype() != validatedB.dtype()) {
        JST_ERROR("[MODULE_MULTIPLY_SAMURAI] Input data types '{}' and '{}' do not match.",
                  validatedA.dtype(), validatedB.dtype());
        return Result::ERROR;
    }

    if (validatedA.dtype() != DataType::F32 &&
        validatedA.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_MULTIPLY_SAMURAI] Unsupported data type '{}'.",
                  validatedA.dtype());
        return Result::ERROR;
    }

    const U64 blockCount = validatedOutputElementCount / kThreadsPerBlock +
                           (validatedOutputElementCount % kThreadsPerBlock != 0);
    if (blockCount > kMaxGridSizeX) {
        JST_ERROR("[MODULE_MULTIPLY_SAMURAI] Tensor size exceeds CUDA grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result MultiplyImplNativeCudaSamurai::create() {
    JST_CHECK(MultiplyImpl::create());

    const bool bothContiguous = a.contiguous() && b.contiguous() &&
                                a.shape() == c.shape() && b.shape() == c.shape();
    specs = {
        {"N", c.size()},
        {"RANK", static_cast<U64>(c.rank())},
        {"CONTIGUOUS", bothContiguous},
        {"T", c.dtype()},
        {"SHAPE", std::vector<U64>(c.shape().begin(), c.shape().end())},
        {"STRIDE_A", std::vector<U64>(a.stride().begin(), a.stride().end())},
        {"STRIDE_B", std::vector<U64>(b.stride().begin(), b.stride().end())},
    };
    return Result::SUCCESS;
}

Result MultiplyImplNativeCudaSamurai::computeInitialize() {
    JST_CHECK(createKernelFromSamurai(kMultiplyKernelName, kMultiplyKernelSource, specs));
    kernelCreated = true;
    return Result::SUCCESS;
}

Result MultiplyImplNativeCudaSamurai::computeSubmit(const cudaStream_t& stream) {
    const U64 elementCount = c.size();
    if (elementCount == 0) {
        return Result::SUCCESS;
    }

    const Tensor& liveA = inputs().at("a").tensor;
    const Tensor& liveB = inputs().at("b").tensor;
    const auto* aBase = static_cast<const std::uint8_t*>(liveA.buffer().data());
    const auto* bBase = static_cast<const std::uint8_t*>(liveB.buffer().data());
    auto* cBase = static_cast<std::uint8_t*>(c.buffer().data());
    if (!aBase || !bBase || !cBase) {
        JST_ERROR("[MODULE_MULTIPLY_SAMURAI] Missing device buffer.");
        return Result::ERROR;
    }

    void* aData = const_cast<void*>(static_cast<const void*>(aBase));
    void* bData = const_cast<void*>(static_cast<const void*>(bBase));
    void* cData = cBase + c.offsetBytes();
    U64 offsetA = liveA.offset();
    U64 offsetB = liveB.offset();
    void* arguments[] = {&aData, &bData, &cData, &offsetA, &offsetB};

    const Extent3D<U64> block = {kThreadsPerBlock, 1, 1};
    const Extent3D<U64> grid = {
        (elementCount + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return scheduleKernel(kMultiplyKernelName, stream, grid, block, arguments);
}

Result MultiplyImplNativeCudaSamurai::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(destroyKernel(kMultiplyKernelName));
    }
    kernelCreated = false;
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(MultiplyImplNativeCudaSamurai, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");

}  // namespace Jetstream::Modules
