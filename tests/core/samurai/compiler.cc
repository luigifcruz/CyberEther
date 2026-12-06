#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <clocale>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <locale>
#include <string>
#include <vector>

#include <jetstream/config.hh>
#include <jetstream/samurai.hh>

#include "samurai/spirv/constants.hh"

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
#include <cuda.h>
#include <cuda_runtime.h>
#include <jetstream/backend/base.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#endif

using namespace Jetstream;

namespace {

constexpr const char* kScaleKernel = R"samurai(
(kernel scale_cf32
  (workgroup 256 1 1)
  (spec (N U64) (T Type))
  (params
    (in  (Buf T))
    (out (MutBuf F32))
    (gain F32))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((v (load in idx)))
        (store out idx (* (abs v) gain))))))
)samurai";

constexpr const char* kWarpAndIntrinsicsKernel = R"samurai(
(kernel dsp_intrinsics
  (workgroup 32 1 1)
  (params
    (inA (Buf U32))
    (inB (Buf U32))
    (out (MutBuf I32)))
  (shared scratch (Array U32 32))
  (let ((tid (cast U32 lid.x))
        (a (load inA tid))
        (b (load inB tid))
        (p (prmt a b 0x3210u32))
        (d (dp4a p b 0i32))
        (s (shfl d (^ tid 1u32)))
        (mask (ballot (> s 0i32)))
        (cnt (popcount mask)))
    (set! (at scratch tid) cnt)
    (barrier)
    (store out tid (+ s (cast I32 (at scratch tid))))))
)samurai";

constexpr const char* kLiteralKernel = R"samurai(
(kernel literals
  (workgroup 256 1 1)
  (spec (N U64))
  (params
    (out (MutBuf F32)))
  (let ((idx gid.x))
    (when (< idx N)
      (store out idx (+ 0.42f (* 0.08f (cast F32 idx)))))))
)samurai";

struct CommaNumpunct : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};

Samurai::Artifact CompileLiterals(const Samurai::Target target) {
    Samurai::Options options;
    options.target = target;
    options.useCache = false;
    Samurai::Artifact artifact;
    REQUIRE(Samurai::Compile(kLiteralKernel, {{"N", U64{1024}}}, options, artifact) == Result::SUCCESS);
    return artifact;
}

constexpr const char* kAddrFoldKernel = R"samurai(
(kernel addr_fold
  (workgroup 64 1 1)
  (params
    (in  (Buf F32))
    (out (MutBuf F32)))
  (let ((idx gid.x)
        (a (load in idx))
        (b (load in (+ idx 4u64))))
    (store out idx (max a b))))
)samurai";

constexpr const char* kLog2Exp2Kernel = R"samurai(
(kernel log2_exp2
  (workgroup 256 1 1)
  (spec (N U64))
  (params
    (in     (Buf F32))
    (logOut (MutBuf F32))
    (expOut (MutBuf F32)))
  (let ((idx gid.x))
    (when (< idx N)
      (let ((x (load in idx)))
        (store logOut idx (log2 x))
        (store expOut idx (exp2 x))))))
)samurai";

namespace spv = detail::samurai::Spirv::spv;

bool HasGlslExtInst(const std::vector<U32>& spirv, const U32 instruction) {
    constexpr U32 kExtInstWordCount = 6;
    constexpr U32 kExtInstHeader = (kExtInstWordCount << spv::WordCountShift) | spv::OpExtInst;
    for (U64 index = 5; index + 5 < spirv.size(); ++index) {
        if (spirv[index] == kExtInstHeader && spirv[index + 4] == instruction) {
            return true;
        }
    }
    return false;
}

}  // namespace

TEST_CASE("Samurai compiles CF32 and F32 specialized kernels to PTX and SPIR-V",
          "[core][samurai][compiler]") {
    Samurai samurai;

    Samurai::SpecMap specs = {
        {"N", U64(1024)},
        {"T", DataType::CF32},
    };

    SECTION("PTX lowering emits vectorized CF32 loads and correct metadata") {
        Samurai::Options options;
        options.target = Samurai::Target::PTX;
        options.arch = "sm_80";

        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kScaleKernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.kernelName == "scale_cf32");
        REQUIRE(artifact.target == Samurai::Target::PTX);
        REQUIRE(artifact.workgroupSize.x == 256);
        REQUIRE(artifact.params.size() == 3);
        REQUIRE(artifact.params[0].dataType == DataType::CF32);
        REQUIRE(artifact.params[0].isBuffer);
        REQUIRE(artifact.params[1].isMutable);
        REQUIRE_FALSE(artifact.params[2].isBuffer);
        REQUIRE(artifact.ptx.find(".version 8.0") != std::string::npos);
        REQUIRE(artifact.ptx.find(".target sm_80") != std::string::npos);
        REQUIRE(artifact.ptx.find(".reqntid 256, 1, 1") != std::string::npos);
        REQUIRE(artifact.ptx.find("ld.global.v2.f32") != std::string::npos);
        REQUIRE(artifact.ptx.find("sqrt.rn.f32") != std::string::npos);
        REQUIRE(artifact.spirv.empty());
    }

    SECTION("PTX target profile selects PTX 8.8 for sm_121") {
        Samurai::Options options;
        options.target = Samurai::Target::PTX;
        options.arch = "sm_121";

        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kScaleKernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.ptx.find(".version 8.8") != std::string::npos);
        REQUIRE(artifact.ptx.find(".target sm_121") != std::string::npos);
    }

    SECTION("PTX target profile selects PTX 8.8 for sm_103 and 9.0 for sm_110") {
        Samurai::Options options;
        options.target = Samurai::Target::PTX;

        Samurai::Artifact artifact;
        options.arch = "sm_103";
        REQUIRE(samurai.compile(kScaleKernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.ptx.find(".version 8.8") != std::string::npos);
        REQUIRE(artifact.ptx.find(".target sm_103") != std::string::npos);

        options.arch = "sm_110";
        REQUIRE(samurai.compile(kScaleKernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.ptx.find(".version 9.0") != std::string::npos);
        REQUIRE(artifact.ptx.find(".target sm_110") != std::string::npos);
    }

    SECTION("SPIR-V lowering emits valid binary header and metadata") {
        Samurai::Options options;
        options.target = Samurai::Target::SPIRV;

        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kScaleKernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.target == Samurai::Target::SPIRV);
        REQUIRE(artifact.ptx.empty());
        REQUIRE(artifact.spirv.size() > 20);
        REQUIRE(artifact.spirv[0] == 0x07230203u);  // SPIR-V magic
        REQUIRE(artifact.spirv[1] == 0x00010500u);  // SPIR-V 1.5
        REQUIRE(artifact.pushConstantBytes == 4);
    }
}

TEST_CASE("Samurai modular PTX lowering handles warp, intrinsics, shared memory, and address folding",
          "[core][samurai][ptx]") {
    Samurai samurai;
    Samurai::Options options;
    options.target = Samurai::Target::PTX;
    options.arch = "sm_80";

    SECTION("Warp and DSP intrinsics lower to PTX") {
        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kWarpAndIntrinsicsKernel, {}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.usesSubgroupOps);
        REQUIRE(artifact.sharedMemoryBytes == 32 * 4);
        REQUIRE(artifact.ptx.find("prmt.b32") != std::string::npos);
        REQUIRE(artifact.ptx.find("dp4a.s32.s32") != std::string::npos);
        REQUIRE(artifact.ptx.find("shfl.sync.idx.b32") != std::string::npos);
        REQUIRE(artifact.ptx.find("vote.sync.ballot.b32") != std::string::npos);
        REQUIRE(artifact.ptx.find("popc.b32") != std::string::npos);
        REQUIRE(artifact.ptx.find("bar.sync 0;") != std::string::npos);
    }

    SECTION("Constant address offsets fold into the load") {
        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kAddrFoldKernel, {}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.ptx.find("[%td1+16]") != std::string::npos);
        REQUIRE(artifact.ptx.find("max.f32") != std::string::npos);
    }
}

TEST_CASE("Samurai output does not depend on the process locale",
          "[core][samurai][locale]") {
    const auto ptx = CompileLiterals(Samurai::Target::PTX).ptx;
    const auto spirv = CompileLiterals(Samurai::Target::SPIRV).spirv;

    const std::locale previous = std::locale::global(std::locale(std::locale::classic(), new CommaNumpunct));
    const auto ptxComma = CompileLiterals(Samurai::Target::PTX).ptx;
    const auto spirvComma = CompileLiterals(Samurai::Target::SPIRV).spirv;
    std::locale::global(previous);
    REQUIRE(ptxComma == ptx);
    REQUIRE(spirvComma == spirv);

    const std::string previousNumeric = std::setlocale(LC_NUMERIC, nullptr);
    bool commaLocale = false;
    for (const char* name : {"de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "fr_FR.utf8"}) {
        if (std::setlocale(LC_NUMERIC, name) != nullptr) {
            commaLocale = true;
            break;
        }
    }
    if (!commaLocale) {
        SUCCEED("No decimal-comma C locale is installed.");
        return;
    }
    const auto ptxNumeric = CompileLiterals(Samurai::Target::PTX).ptx;
    const auto spirvNumeric = CompileLiterals(Samurai::Target::SPIRV).spirv;
    std::setlocale(LC_NUMERIC, previousNumeric.c_str());
    REQUIRE(ptxNumeric == ptx);
    REQUIRE(spirvNumeric == spirv);
}

TEST_CASE("Samurai lowers log2 and exp2 for PTX and SPIR-V", "[core][samurai][compiler]") {
    Samurai samurai;
    const Samurai::SpecMap specs = {
        {"N", U64(1024)},
    };

    SECTION("PTX uses the approximate base-2 instructions") {
        Samurai::Options options;
        options.target = Samurai::Target::PTX;

        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kLog2Exp2Kernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.ptx.find("lg2.approx.f32") != std::string::npos);
        REQUIRE(artifact.ptx.find("ex2.approx.f32") != std::string::npos);
    }

    SECTION("SPIR-V calls the GLSL Log2 and Exp2 instructions") {
        Samurai::Options options;
        options.target = Samurai::Target::SPIRV;

        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kLog2Exp2Kernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(HasGlslExtInst(artifact.spirv, spv::GLSL_Log2));
        REQUIRE(HasGlslExtInst(artifact.spirv, spv::GLSL_Exp2));
    }
}

TEST_CASE("Samurai cache and file loading work without leaking exceptions",
          "[core][samurai][cache]") {
    Samurai samurai;
    Samurai::Options options;
    options.target = Samurai::Target::PTX;

    Samurai::SpecMap specs = {
        {"N", U64(64)},
        {"T", DataType::F32},
    };

    Samurai::Artifact first;
    Samurai::Artifact second;
    REQUIRE(samurai.compile(kScaleKernel, specs, options, first) == Result::SUCCESS);
    REQUIRE(samurai.compile(kScaleKernel, specs, options, second) == Result::SUCCESS);
    REQUIRE(first.hash == second.hash);
    REQUIRE(first.ptx == second.ptx);

    const auto stats = samurai.cacheStats();
    REQUIRE(stats.misses == 1);
    REQUIRE(stats.hits == 1);
    REQUIRE(stats.entries == 1);

    REQUIRE(samurai.clearCache() == Result::SUCCESS);
    REQUIRE(samurai.cacheStats().entries == 0);

    SECTION("Malformed kernels and missing files return an error") {
        Samurai::Artifact bad;
        REQUIRE(samurai.compile("(kernel broken", {}, options, bad) == Result::ERROR);
        REQUIRE(samurai.compile(kScaleKernel, {}, options, bad) == Result::ERROR);
        REQUIRE(samurai.compile("(kernel a (workgroup))", {}, options, bad) == Result::ERROR);
        REQUIRE(samurai.compile("(kernel a (workgroup (/ 32 0)))", {}, options, bad) == Result::ERROR);
        REQUIRE(samurai.compile("(kernel a (unroll (i 0 4 0)))", {}, options, bad) == Result::ERROR);
        REQUIRE(samurai.compile("(kernel a (params (in (Buf F32))) (store in 0u64 1.0f))", {}, options, bad) == Result::ERROR);
        REQUIRE(samurai.compileFile("/nonexistent/samurai/kernel.smr", {}, options, bad) == Result::ERROR);
    }

    SECTION("Kernel files load from disk") {
        const auto kernelPath = std::filesystem::temp_directory_path() / "samurai_unit_test.smr";
        {
            std::ofstream file(kernelPath);
            file << kScaleKernel;
        }
        Samurai::Artifact fromFile;
        const Result result = samurai.compileFile(kernelPath.string(), specs, options, fromFile);
        std::filesystem::remove(kernelPath);
        REQUIRE(result == Result::SUCCESS);
        REQUIRE(fromFile.kernelName == "scale_cf32");
    }
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
TEST_CASE("Samurai PTX kernels run on the native CUDA runtime context",
          "[core][samurai][cuda]") {
    try {
        if (Backend::Initialize<DeviceType::CUDA>({}) != Result::SUCCESS) {
            SKIP("CUDA backend unavailable on this host");
        }
    } catch (...) {
        SKIP("CUDA backend unavailable on this host");
    }

    constexpr U64 kElementCount = 1024;
    std::vector<CF32> hostInput(kElementCount);
    for (U64 i = 0; i < kElementCount; ++i) {
        hostInput[i] = CF32(static_cast<F32>(i) * 0.25f, -static_cast<F32>(i) * 0.5f);
    }

    CF32* deviceInput = nullptr;
    F32* deviceOutput = nullptr;
    REQUIRE(cudaMalloc(&deviceInput, kElementCount * sizeof(CF32)) == cudaSuccess);
    REQUIRE(cudaMalloc(&deviceOutput, kElementCount * sizeof(F32)) == cudaSuccess);
    REQUIRE(cudaMemcpy(deviceInput, hostInput.data(), kElementCount * sizeof(CF32), cudaMemcpyHostToDevice) == cudaSuccess);

    NativeCudaRuntimeContext runtime;
    const Samurai::SpecMap specs = {
        {"N", kElementCount},
        {"T", DataType::CF32},
    };
    REQUIRE(runtime.createKernelFromSamurai("scale_cf32", kScaleKernel, specs) == Result::SUCCESS);

    F32 gain = 2.5f;
    void* args[] = {&deviceInput, &deviceOutput, &gain};
    REQUIRE(runtime.scheduleKernel("scale_cf32",
                                   nullptr,
                                   {(kElementCount + 255) / 256, 1, 1},
                                   {256, 1, 1},
                                   args) == Result::SUCCESS);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<F32> hostOutput(kElementCount, 0.0f);
    REQUIRE(cudaMemcpy(hostOutput.data(), deviceOutput, kElementCount * sizeof(F32), cudaMemcpyDeviceToHost) == cudaSuccess);

    for (U64 i = 0; i < kElementCount; ++i) {
        const F32 expected = std::hypot(hostInput[i].real(), hostInput[i].imag()) * gain;
        REQUIRE(std::abs(hostOutput[i] - expected) < 1e-4f);
    }

    REQUIRE(runtime.destroyKernel("scale_cf32") == Result::SUCCESS);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);
}

TEST_CASE("Samurai log2 and exp2 match the CPU on the native CUDA runtime context",
          "[core][samurai][cuda]") {
    try {
        if (Backend::Initialize<DeviceType::CUDA>({}) != Result::SUCCESS) {
            SKIP("CUDA backend unavailable on this host");
        }
    } catch (...) {
        SKIP("CUDA backend unavailable on this host");
    }

    constexpr U64 kElementCount = 1024;
    std::vector<F32> hostInput(kElementCount);
    for (U64 index = 0; index < kElementCount; ++index) {
        hostInput[index] = 0.01f + static_cast<F32>(index) * 0.03f;
    }

    F32* deviceInput = nullptr;
    F32* deviceLog = nullptr;
    F32* deviceExp = nullptr;
    REQUIRE(cudaMalloc(&deviceInput, kElementCount * sizeof(F32)) == cudaSuccess);
    REQUIRE(cudaMalloc(&deviceLog, kElementCount * sizeof(F32)) == cudaSuccess);
    REQUIRE(cudaMalloc(&deviceExp, kElementCount * sizeof(F32)) == cudaSuccess);
    REQUIRE(cudaMemcpy(deviceInput, hostInput.data(), kElementCount * sizeof(F32), cudaMemcpyHostToDevice) == cudaSuccess);

    NativeCudaRuntimeContext runtime;
    const Samurai::SpecMap specs = {
        {"N", kElementCount},
    };
    REQUIRE(runtime.createKernelFromSamurai("log2_exp2", kLog2Exp2Kernel, specs) == Result::SUCCESS);

    void* args[] = {&deviceInput, &deviceLog, &deviceExp};
    REQUIRE(runtime.scheduleKernel("log2_exp2",
                                   nullptr,
                                   {(kElementCount + 255) / 256, 1, 1},
                                   {256, 1, 1},
                                   args) == Result::SUCCESS);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<F32> hostLog(kElementCount, 0.0f);
    std::vector<F32> hostExp(kElementCount, 0.0f);
    REQUIRE(cudaMemcpy(hostLog.data(), deviceLog, kElementCount * sizeof(F32), cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(hostExp.data(), deviceExp, kElementCount * sizeof(F32), cudaMemcpyDeviceToHost) == cudaSuccess);

    for (U64 index = 0; index < kElementCount; ++index) {
        const F32 expectedLog = std::log2(hostInput[index]);
        const F32 expectedExp = std::exp2(hostInput[index]);
        REQUIRE(std::abs(hostLog[index] - expectedLog) < 1e-5f);
        REQUIRE(std::abs(hostExp[index] - expectedExp) < 1e-5f * std::max(1.0f, std::abs(expectedExp)));
    }

    REQUIRE(runtime.destroyKernel("log2_exp2") == Result::SUCCESS);
    cudaFree(deviceInput);
    cudaFree(deviceLog);
    cudaFree(deviceExp);
}
#endif
