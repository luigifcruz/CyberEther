#include <catch2/catch_test_macros.hpp>

#include <clocale>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <locale>
#include <string>
#include <vector>

#include <jetstream/config.hh>
#include <jetstream/samurai.hh>

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
#include <cuda.h>
#include <cuda_runtime.h>
#include <jetstream/backend/base.hh>
#include <jetstream/runtime_context_native_cuda.hh>
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include <jetstream/backend/base.hh>
#include <jetstream/backend/devices/vulkan/helpers.hh>
#include <jetstream/memory/tensor.hh>
#include <jetstream/runtime_context_native_vulkan.hh>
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

}  // namespace

TEST_CASE("Samurai compiles CF32 and F32 specialized kernels to PTX, SPIR-V, and MSL",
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
        REQUIRE(artifact.msl.empty());
        REQUIRE(artifact.spirv.size() > 20);
        REQUIRE(artifact.spirv[0] == 0x07230203u);  // SPIR-V magic
        REQUIRE(artifact.spirv[1] == 0x00010500u);  // SPIR-V 1.5
        REQUIRE(artifact.pushConstantBytes == 4);
    }

    SECTION("MSL lowering emits Metal kernel source and metadata") {
        Samurai::Options options;
        options.target = Samurai::Target::MSL;

        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kScaleKernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.target == Samurai::Target::MSL);
        REQUIRE(artifact.ptx.empty());
        REQUIRE(artifact.spirv.empty());
        REQUIRE(artifact.msl.find("#include <metal_stdlib>") != std::string::npos);
        REQUIRE(artifact.msl.find("[[host_name(\"scale_cf32\")]]") != std::string::npos);
        REQUIRE(artifact.msl.find("kernel void _samurai_entry(") != std::string::npos);
        REQUIRE(artifact.msl.find("float2") != std::string::npos);
        REQUIRE(artifact.msl.find("sqrt(") != std::string::npos);
        REQUIRE(artifact.pushConstantBytes == 4);
    }
}

TEST_CASE("Samurai MSL lowering handles warp, intrinsics, shared memory, and pointers",
          "[core][samurai][msl]") {
    Samurai samurai;
    Samurai::Options options;
    options.target = Samurai::Target::MSL;

    Samurai::Artifact artifact;
    REQUIRE(samurai.compile(kWarpAndIntrinsicsKernel, {}, options, artifact) == Result::SUCCESS);
    REQUIRE(artifact.usesSubgroupOps);
    REQUIRE(artifact.sharedMemoryBytes == 32 * 4);
    REQUIRE(artifact.msl.find("simd_shuffle(") != std::string::npos);
    REQUIRE(artifact.msl.find("simd_ballot(") != std::string::npos);
    REQUIRE(artifact.msl.find("popcount(") != std::string::npos);
    REQUIRE(artifact.msl.find("threadgroup_barrier(mem_flags::mem_threadgroup);") != std::string::npos);
    REQUIRE(artifact.msl.find("threadgroup uint32_t smem_0[32];") != std::string::npos);

    SECTION("MSL keyword kernel name, packed push constants, and 64-bit/bool shfl lower cleanly") {
        constexpr const char* kEdgeKernel = R"samurai(
(kernel thread
  (workgroup 32 1 1)
  (params
    (inU64  (Buf U64))
    (outU64 (MutBuf U64))
    (outB   (MutBuf U32))
    (n      U64)
    (tag    U32))
  (let ((idx gid.x))
    (when (< idx n)
      (let ((v (shfl (load inU64 idx) 0u32))
            (b (shfl (== tag 0u32) 0u32)))
        (store outU64 idx v)
        (store outB idx (select b 1u32 0u32))))))
)samurai";
        Samurai::Artifact edgeArtifact;
        REQUIRE(samurai.compile(kEdgeKernel, {}, options, edgeArtifact) == Result::SUCCESS);
        REQUIRE(edgeArtifact.pushConstantBytes == 12);
        REQUIRE(edgeArtifact.msl.find("[[host_name(\"thread\")]]") != std::string::npos);
        REQUIRE(edgeArtifact.msl.find("struct __attribute__((packed)) SamuraiPushConstants") != std::string::npos);
        REQUIRE(edgeArtifact.msl.find("sizeof(SamuraiPushConstants) == 12") != std::string::npos);
        REQUIRE(edgeArtifact.msl.find("as_type<uint2>(") != std::string::npos);
    }

    SECTION("More than 31 Metal buffer bindings are rejected") {
        std::string src = "(kernel too_many_bufs (workgroup 32 1 1) (params (b0 (MutBuf F32)) ";
        for (U32 i = 1; i < 31; ++i) {
            src += "(b" + std::to_string(i) + " (Buf F32)) ";
        }
        src += "(n U64)) (let ((idx gid.x)) (when (< idx n) (store b0 idx (load b1 idx)))))";
        Samurai::Artifact badArtifact;
        REQUIRE(samurai.compile(src, {}, options, badArtifact) == Result::ERROR);
    }

    SECTION("Raw pointer load and store lower to MSL device pointer casts") {
        constexpr const char* kPtrKernel = R"samurai(
(kernel ptr_copy
  (workgroup 64 1 1)
  (params (srcs (Buf (Ptr F32))) (dsts (Buf (MutPtr F32))) (n U64))
  (let ((idx gid.x))
    (when (< idx n)
      (let ((src (load srcs 0u64))
            (dst (load dsts 0u64)))
        (store dst idx (load src idx))))))
)samurai";
        Samurai::Artifact ptrArtifact;
        REQUIRE(samurai.compile(kPtrKernel, {}, options, ptrArtifact) == Result::SUCCESS);
        REQUIRE(ptrArtifact.msl.find("reinterpret_cast<const device float*>(") != std::string::npos);
        REQUIRE(ptrArtifact.msl.find("reinterpret_cast<device float*>(") != std::string::npos);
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

TEST_CASE("Samurai IR legalization lowers unsupported ops once before backend codegen",
          "[core][samurai][legalize]") {
    constexpr const char* kLegalizeKernel = R"samurai(
(kernel legalize_ops
  (workgroup 64 1 1)
  (params
    (inA    (Buf U32))
    (inB    (Buf U32))
    (inF    (Buf F32))
    (inC    (Buf CF32))
    (outU32 (MutBuf U32))
    (outI32 (MutBuf I32))
    (outF32 (MutBuf F32))
    (n      U64))
  (let ((idx gid.x))
    (when (< idx n)
      (let ((a (load inA idx))
            (b (load inB idx))
            (x (load inF idx))
            (z (load inC idx))
            (p (prmt a b 0x3210u32))
            (d (dp4a p b 7i32))
            ((fr fe) (frexp x))
            (h (abs z)))
        (store outU32 idx p)
        (store outI32 idx (+ d fe))
        (store outF32 idx (+ fr h))))))
)samurai";

    Samurai samurai;

    SECTION("PTX keeps native dp4a, prmt, and hypot on sm_80 while legalizing frexp") {
        Samurai::Options options;
        options.target = Samurai::Target::PTX;
        options.arch = "sm_80";

        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kLegalizeKernel, {}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.ptx.find("prmt.b32") != std::string::npos);
        REQUIRE(artifact.ptx.find("dp4a.s32.s32") != std::string::npos);
        REQUIRE(artifact.ptx.find("fma.rn.f32") != std::string::npos);
        REQUIRE(artifact.ptx.find("sqrt.rn.f32") != std::string::npos);
        REQUIRE(artifact.ptx.find("1056964608") != std::string::npos);
    }

    SECTION("PTX legalizes dp4a on sm_60 where the hardware instruction is unavailable") {
        Samurai::Options options;
        options.target = Samurai::Target::PTX;
        options.arch = "sm_60";

        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kLegalizeKernel, {}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.ptx.find("prmt.b32") != std::string::npos);
        REQUIRE(artifact.ptx.find("dp4a.s32.s32") == std::string::npos);
    }

    SECTION("SPIR-V compiles legalized ops inside loops and nested ifs") {
        constexpr const char* kControlFlowLegalizeKernel = R"samurai(
(kernel legalize_cf
  (workgroup 64 1 1)
  (params
    (inA (Buf U32))
    (inB (Buf U32))
    (out (MutBuf I32))
    (n   U64))
  (let ((idx gid.x))
    (when (< idx n)
      (let ((a (load inA idx))
            (b (load inB idx))
            (acc 0i32))
        (for (step 0i32 (dp4a a b 4i32))
          (if (< step 2i32)
            (set! acc (+ acc (dp4a (prmt a b 0x8888u32) b step)))
            (set! acc (+ acc 1i32))))
        (store out idx acc)))))
)samurai";

        for (const bool optimize : {true, false}) {
            Samurai::Options options;
            options.target = Samurai::Target::SPIRV;
            options.optimize = optimize;

            Samurai::Artifact artifact;
            REQUIRE(samurai.compile(kLegalizeKernel, {}, options, artifact) == Result::SUCCESS);
            REQUIRE(artifact.spirv.size() > 20);
            REQUIRE(artifact.spirv[0] == 0x07230203u);

            Samurai::Artifact cfArtifact;
            REQUIRE(samurai.compile(kControlFlowLegalizeKernel, {}, options, cfArtifact) == Result::SUCCESS);
            REQUIRE(cfArtifact.spirv.size() > 20);
            REQUIRE(cfArtifact.spirv[0] == 0x07230203u);
        }
    }

    SECTION("Legalized dp4a, prmt, frexp, and hypot match CPU reference on Vulkan") {
#ifndef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        SKIP("Vulkan backend unavailable in this build");
#else
        try {
            if (Backend::Initialize<DeviceType::Vulkan>({}) != Result::SUCCESS) {
                SKIP("Vulkan backend unavailable on this host");
            }
        } catch (...) {
            SKIP("Vulkan backend unavailable on this host");
        }

        auto& state = Backend::State<DeviceType::Vulkan>();
        auto device = state->getDevice();
        auto physicalDevice = state->getPhysicalDevice();
        auto queue = state->getComputeQueue();

        VkPhysicalDeviceFeatures deviceFeatures{};
        vkGetPhysicalDeviceFeatures(physicalDevice, &deviceFeatures);
        const auto& deviceProps = state->getPhysicalDeviceProperties();
        if (!deviceFeatures.shaderInt64 ||
            deviceProps.limits.maxPerStageDescriptorStorageBuffers < 10) {
            SKIP("Vulkan device lacks shaderInt64 or 10 storage buffer bindings");
        }

        constexpr const char* kLegalizeExecKernel = R"samurai(
(kernel legalize_exec
  (workgroup 64 1 1)
  (params
    (inA     (Buf U32))
    (inB     (Buf U32))
    (inSel   (Buf U32))
    (inF     (Buf F32))
    (inC     (Buf CF32))
    (outPrmt (MutBuf U32))
    (outDp4a (MutBuf I32))
    (outFrac (MutBuf F32))
    (outExp  (MutBuf I32))
    (outHyp  (MutBuf F32))
    (n       U64))
  (let ((idx gid.x))
    (when (< idx n)
      (let ((a (load inA idx))
            (b (load inB idx))
            (sel (load inSel idx))
            (x (load inF idx))
            (z (load inC idx))
            ((fr fe) (frexp x)))
        (store outPrmt idx (prmt a b sel))
        (store outDp4a idx (dp4a a b 7i32))
        (store outFrac idx fr)
        (store outExp idx fe)
        (store outHyp idx (abs z))))))
)samurai";

        const std::vector<U32> hostA = {0x04030201u, 0x00000080u, 0xFF02FE01u, 0x12345678u};
        const std::vector<U32> hostB = {0x08070605u, 0x01010101u, 0x01FF02FEu, 0x9ABCDEF0u};
        const std::vector<U32> hostSel = {0x7531u, 0x8888u, 0x3210u, 0xF840u};
        const std::vector<F32> hostF = {0.0f, 1.0f, -6.5f, 0.375f};
        const std::vector<CF32> hostC = {CF32(3.0f, 4.0f), CF32(-5.0f, 12.0f), CF32(0.0f, 0.0f), CF32(1.5f, -2.0f)};
        const U64 count = hostA.size();

        Buffer::Config sharedCfg{};
        sharedCfg.residency = Residency::Shared;

        Tensor inA, inB, inSel, inF, inC;
        Tensor outPrmt, outDp4a, outFrac, outExp, outHyp;
        REQUIRE(inA.create(DeviceType::Vulkan, DataType::U32, {count}, sharedCfg) == Result::SUCCESS);
        REQUIRE(inB.create(DeviceType::Vulkan, DataType::U32, {count}, sharedCfg) == Result::SUCCESS);
        REQUIRE(inSel.create(DeviceType::Vulkan, DataType::U32, {count}, sharedCfg) == Result::SUCCESS);
        REQUIRE(inF.create(DeviceType::Vulkan, DataType::F32, {count}, sharedCfg) == Result::SUCCESS);
        REQUIRE(inC.create(DeviceType::Vulkan, DataType::CF32, {count}, sharedCfg) == Result::SUCCESS);
        REQUIRE(outPrmt.create(DeviceType::Vulkan, DataType::U32, {count}, sharedCfg) == Result::SUCCESS);
        REQUIRE(outDp4a.create(DeviceType::Vulkan, DataType::I32, {count}, sharedCfg) == Result::SUCCESS);
        REQUIRE(outFrac.create(DeviceType::Vulkan, DataType::F32, {count}, sharedCfg) == Result::SUCCESS);
        REQUIRE(outExp.create(DeviceType::Vulkan, DataType::I32, {count}, sharedCfg) == Result::SUCCESS);
        REQUIRE(outHyp.create(DeviceType::Vulkan, DataType::F32, {count}, sharedCfg) == Result::SUCCESS);

        for (U64 i = 0; i < count; ++i) {
            inA.at<U32>(i) = hostA[i];
            inB.at<U32>(i) = hostB[i];
            inSel.at<U32>(i) = hostSel[i];
            inF.at<F32>(i) = hostF[i];
            inC.at<CF32>(i) = hostC[i];
        }

        NativeVulkanRuntimeContext runtime;
        REQUIRE(runtime.createKernelFromSamurai("legalize_exec", kLegalizeExecKernel) == Result::SUCCESS);

        const std::vector<NativeVulkanRuntimeContext::BufferBinding> buffers = {
            NativeVulkanRuntimeContext::makeBufferBinding(inA, true),
            NativeVulkanRuntimeContext::makeBufferBinding(inB, true),
            NativeVulkanRuntimeContext::makeBufferBinding(inSel, true),
            NativeVulkanRuntimeContext::makeBufferBinding(inF, true),
            NativeVulkanRuntimeContext::makeBufferBinding(inC, true),
            NativeVulkanRuntimeContext::makeBufferBinding(outPrmt, false),
            NativeVulkanRuntimeContext::makeBufferBinding(outDp4a, false),
            NativeVulkanRuntimeContext::makeBufferBinding(outFrac, false),
            NativeVulkanRuntimeContext::makeBufferBinding(outExp, false),
            NativeVulkanRuntimeContext::makeBufferBinding(outHyp, false),
        };

        REQUIRE(Backend::SubmitOnce(device, physicalDevice, queue, [&](VkCommandBuffer& cmd) {
            JST_CHECK(runtime.scheduleKernel("legalize_exec", cmd, {1, 1, 1}, buffers, &count, sizeof(count)));

            VkMemoryBarrier hostBarrier{};
            hostBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            hostBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &hostBarrier, 0, nullptr, 0, nullptr);
            return Result::SUCCESS;
        }) == Result::SUCCESS);

        auto refPrmt = [](const U32 a, const U32 b, const U32 sel) -> U32 {
            U32 acc = 0;
            for (U32 lane = 0; lane < 4; ++lane) {
                const U32 rawNib = (sel >> (lane * 4)) & 0xFu;
                const U32 nib = rawNib & 0x7u;
                const U32 src = (nib >= 4) ? b : a;
                U32 byteVal = (src >> ((nib & 3) * 8)) & 0xFFu;
                if ((rawNib & 0x8u) != 0) {
                    byteVal = (byteVal & 0x80u) ? 0xFFu : 0x00u;
                }
                acc |= byteVal << (lane * 8);
            }
            return acc;
        };

        auto refDp4a = [](const U32 a, const U32 b, I32 acc) -> I32 {
            for (U32 lane = 0; lane < 4; ++lane) {
                const auto aByte = static_cast<I8>((a >> (lane * 8)) & 0xFFu);
                const auto bByte = static_cast<I8>((b >> (lane * 8)) & 0xFFu);
                acc += static_cast<I32>(aByte) * static_cast<I32>(bByte);
            }
            return acc;
        };

        for (U64 i = 0; i < count; ++i) {
            REQUIRE(outPrmt.at<U32>(i) == refPrmt(hostA[i], hostB[i], hostSel[i]));
            REQUIRE(outDp4a.at<I32>(i) == refDp4a(hostA[i], hostB[i], 7));

            int expectedExp = 0;
            const F32 expectedFrac = std::frexp(hostF[i], &expectedExp);
            REQUIRE(outFrac.at<F32>(i) == expectedFrac);
            REQUIRE(outExp.at<I32>(i) == expectedExp);

            const F32 expectedHyp = std::hypot(hostC[i].real(), hostC[i].imag());
            REQUIRE(std::abs(outHyp.at<F32>(i) - expectedHyp) < 1e-5f);
        }

        REQUIRE(runtime.destroyKernel("legalize_exec") == Result::SUCCESS);
#endif
    }
}

TEST_CASE("Samurai output does not depend on the process locale",
          "[core][samurai][locale]") {
    const auto ptx = CompileLiterals(Samurai::Target::PTX).ptx;
    const auto spirv = CompileLiterals(Samurai::Target::SPIRV).spirv;
    const auto msl = CompileLiterals(Samurai::Target::MSL).msl;

    const std::locale previous = std::locale::global(std::locale(std::locale::classic(), new CommaNumpunct));
    const auto ptxComma = CompileLiterals(Samurai::Target::PTX).ptx;
    const auto spirvComma = CompileLiterals(Samurai::Target::SPIRV).spirv;
    const auto mslComma = CompileLiterals(Samurai::Target::MSL).msl;
    std::locale::global(previous);
    REQUIRE(ptxComma == ptx);
    REQUIRE(spirvComma == spirv);
    REQUIRE(mslComma == msl);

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
    const auto mslNumeric = CompileLiterals(Samurai::Target::MSL).msl;
    std::setlocale(LC_NUMERIC, previousNumeric.c_str());
    REQUIRE(ptxNumeric == ptx);
    REQUIRE(spirvNumeric == spirv);
    REQUIRE(mslNumeric == msl);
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
#endif
