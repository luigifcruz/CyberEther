#include <catch2/catch_test_macros.hpp>

#include <memory>
#include <thread>

#include <jetstream/backend/base.hh>
#include <jetstream/runtime_context_native_cuda.hh>

#include "runtime/native/cuda/context.hh"

using namespace Jetstream;

namespace {

constexpr U64 kCycles = 4;
constexpr const char* kPtx = R"ptx(
.version 7.0
.target sm_50
.address_size 64
.visible .entry noop() { ret; }
)ptx";

}  // namespace

TEST_CASE("CUDA releases modules on lookup failure, kernel removal, and context teardown", "[core][runtime][cuda]") {
    try {
        if (Backend::Initialize<DeviceType::CUDA>({}) != Result::SUCCESS ||
            !Backend::State<DeviceType::CUDA>()->isAvailable()) {
            SKIP("CUDA backend unavailable on this host.");
        }
    } catch (Result) {
        SKIP("CUDA backend unavailable on this host.");
    }
    REQUIRE(Backend::State<DeviceType::CUDA>()->activate() == Result::SUCCESS);

    const auto before = detail::LoadedCudaModuleCount();
    auto context = std::make_unique<NativeCudaRuntimeContext>();
    REQUIRE(context->createKernel("native", "__global__ void native() {}") == Result::SUCCESS);
    REQUIRE(detail::LoadedCudaModuleCount() == before + 1);

    for (U64 i = 0; i < kCycles; ++i) {
        REQUIRE(context->createKernelFromPtx("test", kPtx, "missing") == Result::ERROR);
        REQUIRE(detail::LoadedCudaModuleCount() == before + 1);
        REQUIRE(context->createKernelFromPtx("test", kPtx, "noop") == Result::SUCCESS);
        REQUIRE(detail::LoadedCudaModuleCount() == before + 2);
        REQUIRE(context->destroyKernel("test") == Result::SUCCESS);
        REQUIRE(detail::LoadedCudaModuleCount() == before + 1);
    }

    REQUIRE(context->createKernelFromPtx("test", kPtx, "noop") == Result::SUCCESS);
    CUcontext current = nullptr;
    CUresult result = CUDA_ERROR_UNKNOWN;
    std::thread teardown([&] {
        context.reset();
        result = cuCtxGetCurrent(&current);
    });
    teardown.join();
    REQUIRE(result == CUDA_SUCCESS);
    REQUIRE(current == nullptr);
    REQUIRE(detail::LoadedCudaModuleCount() == before);
}
