#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <clocale>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <string>
#include <vector>

#include <jetstream/config.hh>
#include <jetstream/backend/base.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/memory/tensor.hh>
#include <jetstream/runtime.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/samurai.hh>
#include <jetstream/scheduler_context.hh>

#include "samurai/spirv/constants.hh"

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

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
#include <jetstream/backend/base.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/module.hh>
#include <jetstream/module_context.hh>
#include <jetstream/runtime.hh>
#include <jetstream/runtime_context_native_metal.hh>
#include <jetstream/scheduler_context.hh>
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

TEST_CASE("Samurai lowers log2 and exp2 for PTX, SPIR-V, and MSL", "[core][samurai][compiler]") {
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

    SECTION("MSL calls log2 and exp2") {
        Samurai::Options options;
        options.target = Samurai::Target::MSL;

        Samurai::Artifact artifact;
        REQUIRE(samurai.compile(kLog2Exp2Kernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.msl.find("log2(") != std::string::npos);
        REQUIRE(artifact.msl.find("exp2(") != std::string::npos);
    }
}

TEST_CASE("Samurai rejects ambiguous declarations and malformed expressions on every target",
          "[core][samurai][validation]") {
    constexpr const char* kInvalidKernels[] = {
        "(kernel first) (kernel second)",
        "(fn f () U64 1) (fn f () U64 2) (kernel k (f))",
        "(fn min ((x F32)) F32 x) (kernel k)",
        "(fn f ((x F32) (x F32)) F32 x) (kernel k)",
        "(fn f ((x Missing)) F32 x) (kernel k)",
        "(fn f () U64 (g)) (fn g () U64 (f)) (kernel k (f))",
        "(fn f ((x F32)) F32 x) (kernel k (f))",
        "(fn f ((x F32)) F32 x) (kernel k (f 1u32))",
        "(fn f ((x F32)) U32 x) (kernel k (f 1.0f))",
        "(fn bad () F32 1u32) (kernel k)",
        "(fn bad ((x F32)) U32 (+ x 1.0f)) (kernel k)",
        "(fn bad () F32 (convert 1u32)) (fn convert ((x U32)) U32 x) (kernel k)",
        "(kernel k (params (a F32) (a (Buf U32))))",
        "(kernel k (params (a F32 1.0f)))",
        "(kernel k (params (a Void)))",
        "(kernel k (params (a (Buf Void))))",
        "(kernel k (workgroup 1 2 3 4))",
        "(kernel k (workgroup 0))",
        "(kernel k (workgroup -1))",
        "(kernel k (workgroup 4294967296))",
        "(kernel k (workgroup (+ 1 2garbage)))",
        "(kernel k (workgroup (/ 8 2 2)))",
        "(kernel k (workgroup (+ 9223372036854775807 1)))",
        "(kernel k (workgroup (* 4294967296 4294967296)))",
        "(kernel k (workgroup (/ -9223372036854775808 -1)))",
        "(kernel k (let ((x)) x))",
        "(kernel k (let ((x 1) (x 2)) x))",
        "(kernel k (let (((x) (frexp 1.0f))) x))",
        "(kernel k (for (i 0 1 2) (barrier)))",
        "(kernel k (unroll (i 0 1 0) (barrier)))",
        "(kernel k (if true))",
        "(kernel k (when 1 (barrier)))",
        "(kernel k (barrier 1))",
        "(kernel k (set! x))",
        "(kernel k (cast F32))",
        "(kernel k (bitcast U32 1.0))",
        "(kernel k (select true 1 2 3))",
        "(kernel k (min 1 2 3))",
        "(kernel k (params (a (Buf F32x2))) (min (load a 0) 1.0f))",
        "(kernel k (params (a (Buf F32x2)) (b (Buf F32x4))) (max (load a 0) (load b 0)))",
        "(kernel k (sin 1.0f 2.0f))",
        "(kernel k (abs))",
        "(kernel k (norm2 1.0f))",
        "(kernel k (cf32x2 1.0f 2.0f))",
        "(kernel k (+ 1 (barrier)))",
        "(kernel k (and true false 1))",
        "(kernel k (or true false missing))",
        "(kernel k (not true false))",
        "(kernel k (params (out (MutBuf CF32))) (store out 0 1.0f))",
        "(kernel k (params (out (MutBuf F32))) (store out 0 (cf32 1.0f 2.0f)))",
        "(kernel k (params (v (Buf F32x2))) (let ((x (load v 0))) x.z))",
        "(kernel k 256u8)",
        "(kernel k 1x)",
        "(kernel k (params (x F16)) (barrier))",
        "(fn bad_arg ((x F16)) F32 x) (kernel k (barrier))",
        "(fn bad_ret ((x F32)) CF16 (cf32 x x)) (kernel k (barrier))",
        "(fn bad_tuple_arg ((t (Tuple F16 F32))) F32 1.0f) (kernel k (barrier))",
        "(fn bad_tuple_ret ((x F32)) (Tuple CF16 F32) (tuple (cf32 x x) x)) (kernel k (barrier))",
        "(kernel k (local a (Array F16 4)) (barrier))",
        "(kernel k (local a (Array CF16 4)) (barrier))",
        "(kernel k (params (out (MutBuf F16))) (atomic-add out 0u64 1.0f))",
        "(kernel k (params (in (Buf U16))) (let ((x (bitcast F16 (load in 0u64)))) (barrier)))",
    };

    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        Samurai compiler;
        Samurai::Options options;
        options.target = target;
        Samurai::Artifact artifact;
        Samurai::Diagnostic diagnostic;
        for (const auto* source : kInvalidKernels) {
            CAPTURE(source, target);
            REQUIRE(compiler.compile(source, {}, options, artifact, diagnostic) == Result::ERROR);
            CHECK(diagnostic.line > 0);
            CHECK(diagnostic.column > 0);
            CHECK_FALSE(diagnostic.message.empty());
        }
        CHECK(compiler.cacheStats().entries == 0);
    }
}

TEST_CASE("Samurai diagnostics point to source and reset on successful compilation and cache hits",
          "[core][samurai][diagnostics]") {
    constexpr const char* kValidKernel = R"samurai(
(fn twice ((x T)) T (add x x))
(fn add ((x T) (y T)) T (+ x y))
(kernel valid
  (spec (T Type))
  (params (out (MutBuf T)))
  (store out 0 (twice 1.0f)))
)samurai";
    constexpr const char* kWrongArgument = R"samurai((fn scale ((x F32)) F32 x)
(kernel wrong
  (scale 1u32)))samurai";
    Samurai compiler;
    Samurai::Artifact artifact;
    Samurai::Diagnostic diagnostic;
    const Samurai::SpecMap specs = {{"T", DataType::F32}};
    REQUIRE(compiler.compile(kWrongArgument, {}, {}, artifact, diagnostic) == Result::ERROR);
    CHECK(diagnostic.line == 3);
    CHECK(diagnostic.column == 10);
    CHECK(diagnostic.message.find("F32") != std::string::npos);
    CHECK(diagnostic.message.find("U32") != std::string::npos);
    REQUIRE(compiler.compile(kValidKernel, specs, {}, artifact, diagnostic) == Result::SUCCESS);
    CHECK(diagnostic.message.empty());
    REQUIRE(compiler.compile("; comment\n  (kernel bad", {}, {}, artifact, diagnostic) == Result::ERROR);
    CHECK(diagnostic.line == 2);
    CHECK(diagnostic.column == 3);
    CHECK(artifact.kernelName == "valid");
    REQUIRE(compiler.compile(kValidKernel, {{"T", U64{1}}}, {}, artifact, diagnostic) == Result::ERROR);
    REQUIRE(compiler.compile(kValidKernel, specs, {}, artifact, diagnostic) == Result::SUCCESS);
    CHECK(compiler.cacheStats().hits == 1);
    CHECK(diagnostic.line == 0);
    CHECK(diagnostic.column == 0);
    CHECK(diagnostic.message.empty());
}

TEST_CASE("Samurai evaluates every boolean operand in runtime and compile-time expressions",
          "[core][samurai][compiler]") {
    constexpr const char* kLogicKernel = R"samurai(
(kernel logic
  (params (out (MutBuf U32)))
  (when-const (and true true false) (store out gid.x missing))
  (when-const (not (or false false true)) (store out gid.x missing))
  (when-const (or false false true)
    (let ((a (< gid.x 2)) (b (< gid.x 4)) (c (< gid.x 6)))
      (store out gid.x (select (and a b c) 1u32 (select (or a b c) 2u32 0u32))))))
)samurai";
    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        for (const bool optimize : {true, false}) {
            CAPTURE(target, optimize);
            Samurai::Options options;
            options.target = target;
            options.optimize = optimize;
            Samurai::Artifact artifact;
            REQUIRE(Samurai::Compile(kLogicKernel, {}, options, artifact) == Result::SUCCESS);
        }
    }
}

TEST_CASE("Samurai selects between predicates to control a double selection",
          "[core][samurai][compiler]") {
    constexpr const char* kPredicateSelectKernel = R"samurai(
(kernel predicate_select
  (params (a F64) (b F64) (out (MutBuf F64)))
  (let ((swap (select (== gid.x 0) (> a b) (< a b))))
    (store out gid.x (select swap b a))))
)samurai";
    Samurai::Options options;
    options.target = Samurai::Target::PTX;
    Samurai::Artifact artifact;
    REQUIRE(Samurai::Compile(kPredicateSelectKernel, {}, options, artifact) == Result::SUCCESS);
    REQUIRE(artifact.ptx.find("selp.b32") == std::string::npos);
    REQUIRE(artifact.ptx.find("mov.pred") != std::string::npos);
    REQUIRE(artifact.ptx.find("selp.b64") != std::string::npos);
}

TEST_CASE("Samurai checks unused functions without including their resources in the kernel",
          "[core][samurai][validation]") {
    constexpr const char* kUnusedKernel = R"samurai(
(fn unused ((x CF32)) F32
  (shared values (Array F64 32))
  (norm2 x))
(kernel simple
  (params (out (MutBuf F32)))
  (store out 0 1.0f))
)samurai";
    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        CAPTURE(target);
        Samurai::Options options;
        options.target = target;
        Samurai::Artifact artifact;
        REQUIRE(Samurai::Compile(kUnusedKernel, {}, options, artifact) == Result::SUCCESS);
        CHECK(artifact.sharedMemoryBytes == 0);
        CHECK(artifact.params.size() == 1);
    }
}

TEST_CASE("Samurai compares unsigned compile-time operands without wrapping through signed values",
          "[core][samurai][validation]") {
    constexpr const char* kCompareKernel = R"samurai(
(kernel compare
  (spec (LIMIT U64) (SIZES (Array U64)))
  (when-const (and true true (<= LIMIT 0)) (shared wrong (Array F32 8)))
  (when-const (and (> LIMIT -1) (< -1 LIMIT) (>= LIMIT 9223372036854775808u64)
                   (== LIMIT 18446744073709551615u64) (!= (at SIZES 0) -1))
    (shared correct (Array F32 1))))
)samurai";
    constexpr U64 kLimit = std::numeric_limits<U64>::max();
    const Samurai::SpecMap specs = {{"LIMIT", kLimit}, {"SIZES", std::vector<U64>{kLimit}}};
    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        CAPTURE(target);
        Samurai::Options options;
        options.target = target;
        Samurai::Artifact artifact;
        REQUIRE(Samurai::Compile(kCompareKernel, specs, options, artifact) == Result::SUCCESS);
        CHECK(artifact.sharedMemoryBytes == sizeof(F32));
    }
}

TEST_CASE("Samurai accepts matching vector min and max on targets with vector arithmetic",
          "[core][samurai][compiler]") {
    constexpr const char* kVectorKernel = R"samurai(
(kernel extrema
  (params (a (Buf F32x2)) (b (Buf U32x4)) (low (MutBuf F32x2)) (high (MutBuf U32x4)))
  (store low 0 (min (load a 0) (load a 1)))
  (store high 0 (max (load b 0) (load b 1))))
)samurai";
    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        CAPTURE(target);
        Samurai::Options options;
        options.target = target;
        Samurai::Artifact artifact;
        const auto result = Samurai::Compile(kVectorKernel, {}, options, artifact);
        if (target == Samurai::Target::PTX) {
            CHECK(result == Result::ERROR);
        } else {
            REQUIRE(result == Result::SUCCESS);
        }
    }
}

TEST_CASE("Samurai preserves double specs and narrows float stores without requiring device doubles",
          "[core][samurai][specs]") {
    constexpr const char* kDoubleKernel = R"samurai(
(fn identity ((x F64)) F64 x)
(kernel precise
  (spec (SCALE F64))
  (params (out (MutBuf F64)) (samples (MutBuf CF64)))
  (store out gid.x (+ (identity SCALE) (identity (let () SCALE))))
  (store samples gid.x (cf64 SCALE (- SCALE))))
)samurai";
    constexpr const char* kFloatKernel = R"samurai(
(kernel narrowed
  (workgroup 1 1 1)
  (spec (SCALE F64))
  (params (out (MutBuf F32)) (samples (MutBuf CF32)))
  (store out 0 (cast F32 SCALE))
  (store out 1 SCALE)
  (let ((level 0.0f))
    (set! level SCALE)
    (store out 2 level))
  (store out 3 (let () SCALE))
  (store out 4 (let ((x 0.0f)) (store out 5 x) (let () SCALE)))
  (store samples 0 (cf32 SCALE (sin SCALE))))
)samurai";
    const Samurai::SpecMap specs = {{"SCALE", F64{1.0000000001}}};
    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        CAPTURE(target);
        Samurai::Options options;
        options.target = target;
        Samurai::Artifact artifact;
        REQUIRE(Samurai::Compile(kDoubleKernel, specs, options, artifact) == Result::SUCCESS);
        REQUIRE(Samurai::Compile(kFloatKernel, specs, options, artifact) == Result::SUCCESS);
        if (target == Samurai::Target::SPIRV) {
            const auto& words = artifact.spirv;
            for (U64 i = spv::HeaderWordCount; i < words.size();) {
                const U32 count = words[i] >> spv::WordCountShift;
                REQUIRE(count > 0);
                REQUIRE(i + count <= words.size());
                if ((words[i] & spv::OpCodeMask) == spv::OpCapability) {
                    REQUIRE(count == 2);
                    CHECK(words[i + 1] != spv::CapFloat64);
                }
                i += count;
            }
        }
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

TEST_CASE("Samurai MSL kernels run on the native Metal runtime context",
          "[core][samurai][metal]") {
#ifndef JETSTREAM_BACKEND_METAL_AVAILABLE
    SKIP("Metal backend unavailable in this build");
#else
    try {
        if (Backend::Initialize<DeviceType::Metal>({}) != Result::SUCCESS) {
            SKIP("Metal backend unavailable on this host");
        }
    } catch (...) {
        SKIP("Metal backend unavailable on this host");
    }

    constexpr U64 kElementCount = 1024;
    Tensor input;
    Tensor output;
    REQUIRE(input.create(DeviceType::Metal, DataType::CF32, {kElementCount}) == Result::SUCCESS);
    REQUIRE(output.create(DeviceType::Metal, DataType::F32, {kElementCount}) == Result::SUCCESS);

    Tensor inputCpu(DeviceType::CPU, input);
    for (U64 i = 0; i < kElementCount; ++i) {
        inputCpu.at<CF32>(i) = CF32(static_cast<F32>(i) * 0.25f, -static_cast<F32>(i) * 0.5f);
    }

    NativeMetalRuntimeContext runtime;
    const Samurai::SpecMap specs = {
        {"N", kElementCount},
        {"T", DataType::CF32},
    };
    REQUIRE(runtime.createKernelFromSamurai("scale_cf32", kScaleKernel, specs) == Result::SUCCESS);

    const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto* commandQueue = Backend::State<DeviceType::Metal>()->getDevice()->newCommandQueue();
    REQUIRE(commandQueue != nullptr);
    auto* commandBuffer = commandQueue->commandBuffer();
    REQUIRE(commandBuffer != nullptr);

    const F32 gain = 2.5f;
    const std::vector<NativeMetalRuntimeContext::BufferBinding> buffers = {
        NativeMetalRuntimeContext::makeBufferBinding(input, true),
        NativeMetalRuntimeContext::makeBufferBinding(output, false),
    };
    REQUIRE(runtime.scheduleKernel("scale_cf32",
                                   commandBuffer,
                                   {(kElementCount + 255) / 256, 1, 1},
                                   buffers,
                                   &gain,
                                   sizeof(gain)) == Result::SUCCESS);
    commandBuffer->commit();
    commandBuffer->waitUntilCompleted();
    REQUIRE(commandBuffer->status() == MTL::CommandBufferStatusCompleted);

    Tensor outputCpu(DeviceType::CPU, output);
    for (U64 i = 0; i < kElementCount; ++i) {
        const CF32 value = inputCpu.at<CF32>(i);
        const F32 expected = std::hypot(value.real(), value.imag()) * gain;
        REQUIRE(std::abs(outputCpu.at<F32>(i) - expected) < 1e-4f);
    }

    REQUIRE(runtime.destroyKernel("scale_cf32") == Result::SUCCESS);

    SECTION("Log2 and exp2 match the CPU on Metal") {
        Tensor logInput;
        Tensor logOutput;
        Tensor expOutput;
        REQUIRE(logInput.create(DeviceType::Metal, DataType::F32, {kElementCount}) == Result::SUCCESS);
        REQUIRE(logOutput.create(DeviceType::Metal, DataType::F32, {kElementCount}) == Result::SUCCESS);
        REQUIRE(expOutput.create(DeviceType::Metal, DataType::F32, {kElementCount}) == Result::SUCCESS);

        Tensor logInputCpu(DeviceType::CPU, logInput);
        for (U64 index = 0; index < kElementCount; ++index) {
            logInputCpu.at<F32>(index) = 0.01f + static_cast<F32>(index) * 0.015f;
        }

        const Samurai::SpecMap logSpecs = {
            {"N", kElementCount},
        };
        REQUIRE(runtime.createKernelFromSamurai("log2_exp2", kLog2Exp2Kernel, logSpecs) == Result::SUCCESS);

        auto* logCommandBuffer = commandQueue->commandBuffer();
        REQUIRE(logCommandBuffer != nullptr);
        const std::vector<NativeMetalRuntimeContext::BufferBinding> logBuffers = {
            NativeMetalRuntimeContext::makeBufferBinding(logInput, true),
            NativeMetalRuntimeContext::makeBufferBinding(logOutput, false),
            NativeMetalRuntimeContext::makeBufferBinding(expOutput, false),
        };
        REQUIRE(runtime.scheduleKernel("log2_exp2",
                                       logCommandBuffer,
                                       {(kElementCount + 255) / 256, 1, 1},
                                       logBuffers) == Result::SUCCESS);
        logCommandBuffer->commit();
        logCommandBuffer->waitUntilCompleted();
        REQUIRE(logCommandBuffer->status() == MTL::CommandBufferStatusCompleted);

        Tensor logOutputCpu(DeviceType::CPU, logOutput);
        Tensor expOutputCpu(DeviceType::CPU, expOutput);
        for (U64 index = 0; index < kElementCount; ++index) {
            const F32 value = logInputCpu.at<F32>(index);
            const F32 expectedLog = std::log2(value);
            const F32 expectedExp = std::exp2(value);
            REQUIRE(std::abs(logOutputCpu.at<F32>(index) - expectedLog) < 1e-5f);
            REQUIRE(std::abs(expOutputCpu.at<F32>(index) - expectedExp) <
                    1e-5f * std::max(1.0f, std::abs(expectedExp)));
        }

        REQUIRE(runtime.destroyKernel("log2_exp2") == Result::SUCCESS);
    }

    SECTION("Software F64 helpers match CPU IEEE-754 reference on Metal") {
        constexpr const char* kSoftF64Kernel = R"samurai(
(kernel soft_f64_ops
  (workgroup 64 1 1)
  (params
    (a       (Buf F64))
    (b       (Buf F64))
    (outAdd  (MutBuf F64))
    (outSub  (MutBuf F64))
    (outMul  (MutBuf F64))
    (outDiv  (MutBuf F64))
    (outSqrt (MutBuf F64))
    (outRint (MutBuf F64))
    (outF32  (MutBuf F32))
    (outI64  (MutBuf I64))
    (n       U64))
  (let ((idx gid.x))
    (when (< idx n)
      (let ((va (load a idx))
            (vb (load b idx)))
        (store outAdd idx (+ va vb))
        (store outSub idx (- va vb))
        (store outMul idx (* va vb))
        (store outDiv idx (/ va vb))
        (store outSqrt idx (sqrt (abs va)))
        (store outRint idx (rint va))
        (store outF32 idx (cast F32 (+ va vb)))
        (store outI64 idx (cast I64 (rint va)))))))
)samurai";

        const F64 qnan = std::numeric_limits<F64>::quiet_NaN();
        const F64 inf = std::numeric_limits<F64>::infinity();
        const F64 denorm = std::numeric_limits<F64>::denorm_min();
        const std::vector<F64> hostA = {
            0.0, -0.0, 1.0, -1.0, 2.5, -2.5, 3.5, -3.5,
            123456.789012345, -98765.432109876, 1e-12, 1e12,
            0.125, 42.75, 16.0, 0.0625,
            qnan, inf, -inf, 1.0, 0.0, 1e308, denorm, 1e-310,
        };
        const std::vector<F64> hostB = {
            1.0, 2.0, 3.0, -4.0, 1.25, -0.5, 7.0, 0.25,
            0.000123456789, 54321.123456789, 2e-12, 0.5e12,
            0.375, -10.25, 4.0, 0.25,
            1.0, 2.0, inf, 0.0, 0.0, 10.0, 2.0, 2.0,
        };
        const U64 count = hostA.size();

        Tensor a, b, outAdd, outSub, outMul, outDiv, outSqrt, outRint, outF32, outI64;
        REQUIRE(a.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(b.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outAdd.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outSub.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outMul.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outDiv.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outSqrt.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outRint.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outF32.create(DeviceType::Metal, DataType::F32, {count}) == Result::SUCCESS);
        REQUIRE(outI64.create(DeviceType::Metal, DataType::I64, {count}) == Result::SUCCESS);

        Tensor aCpu(DeviceType::CPU, a);
        Tensor bCpu(DeviceType::CPU, b);
        for (U64 i = 0; i < count; ++i) {
            aCpu.at<F64>(i) = hostA[i];
            bCpu.at<F64>(i) = hostB[i];
        }

        REQUIRE(runtime.createKernelFromSamurai("soft_f64_ops", kSoftF64Kernel) == Result::SUCCESS);

        auto* f64CmdBuf = commandQueue->commandBuffer();
        REQUIRE(f64CmdBuf != nullptr);
        const std::vector<NativeMetalRuntimeContext::BufferBinding> f64Buffers = {
            NativeMetalRuntimeContext::makeBufferBinding(a, true),
            NativeMetalRuntimeContext::makeBufferBinding(b, true),
            NativeMetalRuntimeContext::makeBufferBinding(outAdd, false),
            NativeMetalRuntimeContext::makeBufferBinding(outSub, false),
            NativeMetalRuntimeContext::makeBufferBinding(outMul, false),
            NativeMetalRuntimeContext::makeBufferBinding(outDiv, false),
            NativeMetalRuntimeContext::makeBufferBinding(outSqrt, false),
            NativeMetalRuntimeContext::makeBufferBinding(outRint, false),
            NativeMetalRuntimeContext::makeBufferBinding(outF32, false),
            NativeMetalRuntimeContext::makeBufferBinding(outI64, false),
        };
        REQUIRE(runtime.scheduleKernel("soft_f64_ops",
                                       f64CmdBuf,
                                       {1, 1, 1},
                                       f64Buffers,
                                       &count,
                                       sizeof(count)) == Result::SUCCESS);
        f64CmdBuf->commit();
        f64CmdBuf->waitUntilCompleted();
        REQUIRE(f64CmdBuf->status() == MTL::CommandBufferStatusCompleted);

        Tensor addCpu(DeviceType::CPU, outAdd);
        Tensor subCpu(DeviceType::CPU, outSub);
        Tensor mulCpu(DeviceType::CPU, outMul);
        Tensor divCpu(DeviceType::CPU, outDiv);
        Tensor sqrtCpu(DeviceType::CPU, outSqrt);
        Tensor rintCpu(DeviceType::CPU, outRint);
        Tensor f32Cpu(DeviceType::CPU, outF32);
        Tensor i64Cpu(DeviceType::CPU, outI64);

        auto requireFloatMatch = [](const auto actual, const auto expected) {
            if (std::isnan(expected)) {
                REQUIRE(std::isnan(actual));
            } else {
                REQUIRE(actual == expected);
            }
        };

        for (U64 i = 0; i < count; ++i) {
            const F64 va = hostA[i];
            const F64 vb = hostB[i];
            requireFloatMatch(addCpu.at<F64>(i), va + vb);
            requireFloatMatch(subCpu.at<F64>(i), va - vb);
            requireFloatMatch(mulCpu.at<F64>(i), va * vb);
            requireFloatMatch(divCpu.at<F64>(i), va / vb);
            requireFloatMatch(sqrtCpu.at<F64>(i), std::sqrt(std::abs(va)));
            requireFloatMatch(rintCpu.at<F64>(i), std::rint(va));
            requireFloatMatch(f32Cpu.at<F32>(i), static_cast<F32>(va + vb));
            if (std::isfinite(va) && std::abs(va) < 1e18) {
                REQUIRE(i64Cpu.at<I64>(i) == static_cast<I64>(std::rint(va)));
            }
        }

        REQUIRE(runtime.destroyKernel("soft_f64_ops") == Result::SUCCESS);
    }

    SECTION("Native Metal runtime context validates pointer memory, workgroups, bindings, and offsets") {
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
        REQUIRE(runtime.createKernelFromSamurai("ptr_copy", kPtrKernel) == Result::ERROR);

        Samurai::ParamLayout collidingBuf{};
        collidingBuf.name = "buf";
        collidingBuf.dataType = DataType::F32;
        collidingBuf.isBuffer = true;
        collidingBuf.binding = 1;
        REQUIRE(runtime.createKernelFromMsl("zero_wg", "kernel void k() {}", "k", {}, {0, 1, 1}, 0) == Result::ERROR);
        REQUIRE(runtime.createKernelFromMsl("scalar_collide", "kernel void k() {}", "k", {collidingBuf}, {1, 1, 1}, 4, false, 1) == Result::ERROR);

        REQUIRE(runtime.createKernelFromSamurai("scale_check", kScaleKernel, specs) == Result::SUCCESS);
        auto* checkCmd = commandQueue->commandBuffer();
        REQUIRE(checkCmd != nullptr);
        NativeMetalRuntimeContext::BufferBinding badOffset = NativeMetalRuntimeContext::makeBufferBinding(input, true);
        badOffset.offset = static_cast<U64>(badOffset.buffer->length()) + 8;
        REQUIRE(runtime.scheduleKernel("scale_check", checkCmd, {1, 1, 1},
                                       {badOffset, NativeMetalRuntimeContext::makeBufferBinding(output, false)},
                                       &gain, sizeof(gain)) == Result::ERROR);
        REQUIRE(runtime.scheduleKernel("scale_check", checkCmd, {U64(1) << 33, 1, 1},
                                       buffers, &gain, sizeof(gain)) == Result::ERROR);
        REQUIRE(runtime.destroyKernel("scale_check") == Result::SUCCESS);
    }

    SECTION("Native Metal runtime executes modules and handles yield cleanly") {
        struct TestMetalConfig : public Module::Config {
            JST_MODULE_TYPE(test_metal);
            JST_MODULE_PARAMS();
        };

        struct TestMetalModule : public Module::Impl,
                                 public DynamicConfig<TestMetalConfig>,
                                 public NativeMetalRuntimeContext,
                                 public Scheduler::Context {
            Result submitStatus = Result::SUCCESS;
            U64 submitCalls = 0;

            Result define() override { return Result::SUCCESS; }
            Result create() override { return Result::SUCCESS; }
            Result computeSubmit(MTL::CommandBuffer* const& cmd) override {
                ++submitCalls;
                REQUIRE(cmd != nullptr);
                return submitStatus;
            }
        };

        auto impl = std::make_shared<TestMetalModule>();
        auto context = std::make_shared<Module::Context>(
            std::static_pointer_cast<Runtime::Context>(impl),
            std::static_pointer_cast<Scheduler::Context>(impl),
            nullptr,
            nullptr);
        auto stagedConfig = std::static_pointer_cast<Module::Config>(impl);
        auto candidateConfig = std::static_pointer_cast<Module::Config>(impl->candidate());
        auto mod = std::make_shared<Module>(DeviceType::Metal,
                                            RuntimeType::NATIVE,
                                            "generic",
                                            impl,
                                            context,
                                            stagedConfig,
                                            candidateConfig);
        Parser::Map config;
        REQUIRE(mod->create("metal_mod", config, {}) == Result::SUCCESS);

        Runtime metalRuntime("metal_test", DeviceType::Metal, RuntimeType::NATIVE);
        REQUIRE(metalRuntime.create({{"metal_mod", mod}}) == Result::SUCCESS);

        std::unordered_set<std::string> skipped;
        std::unordered_set<std::string> stalled;
        std::unordered_set<std::string> failed;
        REQUIRE(metalRuntime.compute({"metal_mod"}, skipped, stalled, failed) == Result::SUCCESS);
        REQUIRE(impl->submitCalls == 1);
        REQUIRE(failed.empty());
        REQUIRE(stalled.empty());

        impl->submitStatus = Result::YIELD;
        REQUIRE(metalRuntime.compute({"metal_mod"}, skipped, stalled, failed) == Result::SUCCESS);
        REQUIRE(impl->submitCalls == 2);
        REQUIRE(stalled.contains("metal_mod"));
        REQUIRE(failed.empty());

        REQUIRE(metalRuntime.destroy() == Result::SUCCESS);
        REQUIRE(mod->destroy() == Result::SUCCESS);
    }

    commandQueue->release();
#endif
}

namespace {

constexpr const char* kF16ComputeKernel = R"samurai(
(kernel f16_compute
  (workgroup 64 1 1)
  (spec (N U64))
  (params
    (inHalf  (Buf F16))
    (outHalf (MutBuf F16))
    (outF32  (MutBuf F32))
    (gain    F32)
    (bias    F32))
  (let ((i gid.x))
    (when (< i N)
      (let ((x (load-streaming inHalf i))
            (y (+ (* x gain) bias)))
        (store outHalf i y)
        (store outF32 i y)))))
)samurai";

constexpr const char* kCf16ComputeKernel = R"samurai(
(kernel cf16_compute
  (workgroup 64 1 1)
  (spec (N U64))
  (params
    (inHalf  (Buf CF16))
    (outHalf (MutBuf CF16))
    (outPow  (MutBuf F32))
    (wRe     F32)
    (wIm     F32))
  (let ((i gid.x))
    (when (< i N)
      (let ((z (load inHalf i))
            (w (cf32 wRe wIm))
            (prod (* z w)))
        (store outHalf i prod)
        (store outPow i (norm2 prod))))))
)samurai";

constexpr const char* kF16SharedAndCopyKernel = R"samurai(
(kernel f16_shared_copy
  (workgroup 64 1 1)
  (params
    (inReal  (Buf F16))
    (inCplx  (Buf CF16))
    (outReal (MutBuf F16))
    (outCplx (MutBuf CF16))
    (copyR   (MutBuf F16))
    (copyC   (MutBuf CF16)))
  (shared tileR (Array F16 64))
  (shared tileC (Array CF16 64))
  (let ((lx (cast U32 lid.x))
        (rev (- 63u32 lx)))
    (store copyR lid.x (load inReal lid.x))
    (store copyC lid.x (load inCplx lid.x))
    (set! (at tileR lx) (load inReal lid.x))
    (set! (at tileC lx) (load inCplx lid.x))
    (barrier)
    (store outReal lid.x (+ (at tileR rev) 0.5f))
    (store outCplx lid.x (* (at tileC rev) 2.0f))))
)samurai";

bool HasSpirvCapability(const std::vector<U32>& words, const U32 capability) {
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return false;
        }
        if ((words[i] & spv::OpCodeMask) == spv::OpCapability && count == 2 && words[i + 1] == capability) {
            return true;
        }
        i += count;
    }
    return false;
}

template<DeviceType D>
void RequireHalfPrecisionDevice() {
    try {
        if (Backend::Initialize<D>({}) != Result::SUCCESS || !Backend::State<D>()->isAvailable()) {
            SKIP("GPU backend unavailable on this host.");
        }
    } catch (Result) {
        SKIP("GPU backend unavailable on this host.");
    }
}

struct HalfPrecisionTestConfig : public Module::Config {
    JST_MODULE_TYPE(test_f16_samurai);
    JST_MODULE_PARAMS();
};

template<DeviceType D>
struct HalfPrecisionRunner : public Module::Impl,
                             public DynamicConfig<HalfPrecisionTestConfig>,
                             public SamuraiRuntimeContext<D>,
                             public Scheduler::Context {
    static constexpr U64 kCount = 256;
    static constexpr U64 kWorkgroupSize = 64;
    static constexpr U64 kGroups = (kCount + kWorkgroupSize - 1) / kWorkgroupSize;
    static constexpr U64 kTileCount = 64;
    static constexpr F32 kRealGain = 1.5f;
    static constexpr F32 kRealBias = -0.25f;
    static constexpr F32 kComplexWeightReal = 0.75f;
    static constexpr F32 kComplexWeightImag = -0.5f;

    Tensor inReal;
    Tensor outRealHalf;
    Tensor outRealF32;
    Tensor inComplex;
    Tensor outComplexHalf;
    Tensor outComplexPower;
    Tensor tileOutReal;
    Tensor tileOutComplex;
    Tensor copyOutReal;
    Tensor copyOutComplex;

    Result define() override {
        return this->defineTaint(Module::Taint::STATELESS);
    }

    Result create() override {
        const Buffer::Config shared{.residency = Residency::Shared};
        JST_CHECK(inReal.create(D, DataType::F16, {kCount}, shared));
        JST_CHECK(outRealHalf.create(D, DataType::F16, {kCount}, shared));
        JST_CHECK(outRealF32.create(D, DataType::F32, {kCount}, shared));
        JST_CHECK(inComplex.create(D, DataType::CF16, {kCount}, shared));
        JST_CHECK(outComplexHalf.create(D, DataType::CF16, {kCount}, shared));
        JST_CHECK(outComplexPower.create(D, DataType::F32, {kCount}, shared));
        JST_CHECK(tileOutReal.create(D, DataType::F16, {kTileCount}, shared));
        JST_CHECK(tileOutComplex.create(D, DataType::CF16, {kTileCount}, shared));
        JST_CHECK(copyOutReal.create(D, DataType::F16, {kTileCount}, shared));
        JST_CHECK(copyOutComplex.create(D, DataType::CF16, {kTileCount}, shared));

        return Result::SUCCESS;
    }

    Result computeInitialize() override {
        JST_CHECK(this->createKernel("f16_compute", kF16ComputeKernel, {{"N", kCount}}));
        JST_CHECK(this->createKernel("cf16_compute", kCf16ComputeKernel, {{"N", kCount}}));
        JST_CHECK(this->createKernel("f16_shared_copy", kF16SharedAndCopyKernel));

        return Result::SUCCESS;
    }

    void computePlan(Samurai::Plan& plan) const override {
        const struct {
            F32 gain;
            F32 bias;
        } realScalars{kRealGain, kRealBias};
        const struct {
            F32 weightReal;
            F32 weightImag;
        } complexScalars{kComplexWeightReal, kComplexWeightImag};

        plan.dispatch("f16_compute",
                      {kGroups, 1, 1},
                      {&inReal, &outRealHalf, &outRealF32},
                      realScalars);
        plan.dispatch("cf16_compute",
                      {kGroups, 1, 1},
                      {&inComplex, &outComplexHalf, &outComplexPower},
                      complexScalars);
        plan.dispatch("f16_shared_copy",
                      {1, 1, 1},
                      {&inReal, &inComplex, &tileOutReal, &tileOutComplex, &copyOutReal, &copyOutComplex});
    }

    Result computeDeinitialize() override {
        JST_CHECK(this->destroyKernel("f16_compute"));
        JST_CHECK(this->destroyKernel("cf16_compute"));
        JST_CHECK(this->destroyKernel("f16_shared_copy"));

        return Result::SUCCESS;
    }
};

template<DeviceType D>
void RunHalfPrecisionParity() {
    if constexpr (Backend::GetBackend<D>::enabled) {
        DYNAMIC_SECTION("Device: " << D << " Runtime: " << RuntimeType::NATIVE << " Provider: samurai") {
            RequireHalfPrecisionDevice<D>();

            auto impl = std::make_shared<HalfPrecisionRunner<D>>();
            if (!impl->supportsFloat16() || !impl->supportsInt64()) {
                SKIP("Device does not support required half-precision or 64-bit integer features.");
            }
            auto context = std::make_shared<Module::Context>(
                std::static_pointer_cast<Runtime::Context>(impl),
                std::static_pointer_cast<Scheduler::Context>(impl),
                nullptr,
                nullptr);
            auto staged = std::static_pointer_cast<Module::Config>(impl);
            auto candidate = std::static_pointer_cast<Module::Config>(impl->candidate());
            auto module = std::make_shared<Module>(D, RuntimeType::NATIVE, "samurai", impl, context, staged, candidate);
            Parser::Map config;
            REQUIRE(module->create("f16_test", config, {}) == Result::SUCCESS);

            Tensor hostRealIn(DeviceType::CPU, DataType::F16, {HalfPrecisionRunner<D>::kCount});
            Tensor hostComplexIn(DeviceType::CPU, DataType::CF16, {HalfPrecisionRunner<D>::kCount});
            const std::vector<U16> specialBits = {
                0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x03FFu, 0x0400u, 0x3C00u, 0xBC00u, 0x7BFFu,
            };
            for (U64 i = 0; i < HalfPrecisionRunner<D>::kCount; ++i) {
                if (i < specialBits.size()) {
                    hostRealIn.at<F16>(i) = F16::FromBits(specialBits[i]);
                } else {
                    hostRealIn.at<F16>(i) = F16(static_cast<F32>(static_cast<I64>(i) - 128) * 0.125f);
                }
                const F32 realPart = static_cast<F32>(static_cast<I64>(i) - 100) * 0.25f;
                const F32 imagPart = static_cast<F32>(120 - static_cast<I64>(i)) * 0.125f;
                hostComplexIn.at<CF16>(i) = CF16(CF32(realPart, imagPart));
            }
            hostComplexIn.at<CF16>(0) = CF16(F16::FromBits(0x8000u), F16::FromBits(0x0001u));

            REQUIRE(impl->inReal.copyFrom(hostRealIn) == Result::SUCCESS);
            REQUIRE(impl->inComplex.copyFrom(hostComplexIn) == Result::SUCCESS);

            Runtime runtime("f16_runtime", D, RuntimeType::NATIVE);
            REQUIRE(runtime.create({{"f16_test", module}}) == Result::SUCCESS);
            std::unordered_set<std::string> skipped;
            std::unordered_set<std::string> stalled;
            std::unordered_set<std::string> failed;
            REQUIRE(runtime.compute({"f16_test"}, skipped, stalled, failed) == Result::SUCCESS);
            REQUIRE(failed.empty());

            Tensor outRealHalfHost(DeviceType::CPU, impl->outRealHalf);
            Tensor outRealF32Host(DeviceType::CPU, impl->outRealF32);
            Tensor outComplexHalfHost(DeviceType::CPU, impl->outComplexHalf);
            Tensor outComplexPowerHost(DeviceType::CPU, impl->outComplexPower);
            Tensor tileOutRealHost(DeviceType::CPU, impl->tileOutReal);
            Tensor tileOutComplexHost(DeviceType::CPU, impl->tileOutComplex);
            Tensor copyOutRealHost(DeviceType::CPU, impl->copyOutReal);
            Tensor copyOutComplexHost(DeviceType::CPU, impl->copyOutComplex);

            for (U64 i = 0; i < HalfPrecisionRunner<D>::kCount; ++i) {
                const F32 inputSample = static_cast<F32>(hostRealIn.at<F16>(i));
                const F32 expectedReal = inputSample * HalfPrecisionRunner<D>::kRealGain +
                                         HalfPrecisionRunner<D>::kRealBias;
                REQUIRE(outRealF32Host.at<F32>(i) == expectedReal);
                REQUIRE(outRealHalfHost.at<F16>(i).bits == F16(expectedReal).bits);

                const CF32 complexSample = static_cast<CF32>(hostComplexIn.at<CF16>(i));
                const CF32 weight(HalfPrecisionRunner<D>::kComplexWeightReal,
                                  HalfPrecisionRunner<D>::kComplexWeightImag);
                const CF32 product = complexSample * weight;
                const F32 power = product.real() * product.real() + product.imag() * product.imag();
                REQUIRE(outComplexHalfHost.at<CF16>(i).real().bits == F16(product.real()).bits);
                REQUIRE(outComplexHalfHost.at<CF16>(i).imag().bits == F16(product.imag()).bits);
                REQUIRE(std::abs(outComplexPowerHost.at<F32>(i) - power) <= 1e-5f * std::max(1.0f, power));
            }

            for (U64 i = 0; i < HalfPrecisionRunner<D>::kTileCount; ++i) {
                const U64 reverseIndex = HalfPrecisionRunner<D>::kTileCount - 1 - i;
                REQUIRE(copyOutRealHost.at<F16>(i).bits == hostRealIn.at<F16>(i).bits);
                REQUIRE(copyOutComplexHost.at<CF16>(i).real().bits == hostComplexIn.at<CF16>(i).real().bits);
                REQUIRE(copyOutComplexHost.at<CF16>(i).imag().bits == hostComplexIn.at<CF16>(i).imag().bits);

                const F32 expectedReal = static_cast<F32>(hostRealIn.at<F16>(reverseIndex)) + 0.5f;
                REQUIRE(tileOutRealHost.at<F16>(i).bits == F16(expectedReal).bits);
                const CF32 expectedComplex = static_cast<CF32>(hostComplexIn.at<CF16>(reverseIndex)) * 2.0f;
                REQUIRE(tileOutComplexHost.at<CF16>(i).real().bits == F16(expectedComplex.real()).bits);
                REQUIRE(tileOutComplexHost.at<CF16>(i).imag().bits == F16(expectedComplex.imag()).bits);
            }

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

}  // namespace

TEST_CASE("Samurai compiles native F16 and CF16 kernels to PTX, SPIR-V, and MSL",
          "[core][samurai][compiler][f16][cf16]") {
    constexpr const char* kF16CopyKernel = R"samurai(
(kernel f16_copy
  (workgroup 64 1 1)
  (params
    (inR  (Buf F16))
    (outR (MutBuf F16))
    (inC  (Buf CF16))
    (outC (MutBuf CF16)))
  (store outR gid.x (load inR gid.x))
  (store outC gid.x (load inC gid.x)))
)samurai";

    constexpr const char* kF16CastAndDoubleKernel = R"samurai(
(kernel f16_cast_f64
  (workgroup 64 1 1)
  (params
    (inD  (Buf F64))
    (inI  (Buf I32))
    (outH (MutBuf F16))
    (outC (MutBuf CF16)))
  (let ((i gid.x))
    (store outH i (+ (cast F16 (load inD i)) (cast F16 (load inI i))))
    (store outC i (cast CF16 (load inD i)))))
)samurai";

    constexpr const char* kF16PtrKernel = R"samurai(
(kernel f16_ptr
  (workgroup 64 1 1)
  (params
    (srcR (Buf (Ptr F16)))
    (dstR (Buf (MutPtr F16)))
    (srcC (Buf (Ptr CF16)))
    (dstC (Buf (MutPtr CF16))))
  (let ((i gid.x)
        (pr (load srcR 0u64))
        (qr (load dstR 0u64))
        (pc (load srcC 0u64))
        (qc (load dstC 0u64)))
    (store qr i (+ (load pr i) 1.0f))
    (store qc i (* (load pc i) 2.0f))))
)samurai";

    constexpr const char* kF16SpecRoundingKernel = R"samurai(
(kernel f16_spec_round
  (workgroup 64 1 1)
  (spec (S F64))
  (params
    (outH (MutBuf F16))
    (outF (MutBuf F32)))
  (store outH gid.x S)
  (store outF gid.x (cast F16 S)))
)samurai";

    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        CAPTURE(target);
        Samurai::Options options;
        options.target = target;
        options.useCache = false;
        Samurai::Artifact artifact;

        REQUIRE(Samurai::Compile(kF16ComputeKernel, {{"N", U64{256}}}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.params.size() == 5);
        REQUIRE(artifact.params[0].dataType == DataType::F16);
        REQUIRE(artifact.params[1].dataType == DataType::F16);
        if (target == Samurai::Target::PTX) {
            CHECK(artifact.ptx.find("ld.global.cs.b16") != std::string::npos);
            CHECK(artifact.ptx.find("cvt.f32.f16") != std::string::npos);
            CHECK(artifact.ptx.find("cvt.rn.f16.f32") != std::string::npos);
            CHECK(artifact.ptx.find("st.global.b16") != std::string::npos);
        } else if (target == Samurai::Target::SPIRV) {
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapFloat16));
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapStorageBuffer16BitAccess));
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapRoundingModeRTE));
            CHECK_FALSE(HasSpirvCapability(artifact.spirv, spv::CapFloat64));
        } else {
            CHECK(artifact.msl.find("const device half*") != std::string::npos);
            CHECK(artifact.msl.find("device half*") != std::string::npos);
        }

        REQUIRE(Samurai::Compile(kCf16ComputeKernel, {{"N", U64{256}}}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.params[0].dataType == DataType::CF16);
        REQUIRE(artifact.params[1].dataType == DataType::CF16);
        if (target == Samurai::Target::PTX) {
            CHECK(artifact.ptx.find("ld.global.v2.b16") != std::string::npos);
            CHECK(artifact.ptx.find("st.global.v2.b16") != std::string::npos);
        } else if (target == Samurai::Target::SPIRV) {
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapFloat16));
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapStorageBuffer16BitAccess));
        } else {
            CHECK(artifact.msl.find("const device half2*") != std::string::npos);
            CHECK(artifact.msl.find("device half2*") != std::string::npos);
        }

        REQUIRE(Samurai::Compile(kF16SharedAndCopyKernel, {}, options, artifact) == Result::SUCCESS);
        REQUIRE(Samurai::Compile(kF16CastAndDoubleKernel, {}, options, artifact) == Result::SUCCESS);
        if (target == Samurai::Target::PTX) {
            CHECK(artifact.ptx.find("cvt.rn.f16.f64") != std::string::npos);
        } else if (target == Samurai::Target::MSL) {
            CHECK(artifact.msl.find("samurai_f64_to_f16") != std::string::npos);
        }

        REQUIRE(Samurai::Compile(kF16PtrKernel, {}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.usesPointerMemory);

        REQUIRE(Samurai::Compile(kScaleKernel, {{"N", U64{256}}, {"T", DataType::F16}}, options, artifact) == Result::SUCCESS);
        REQUIRE(Samurai::Compile(kScaleKernel, {{"N", U64{256}}, {"T", DataType::CF16}}, options, artifact) == Result::SUCCESS);

        REQUIRE(Samurai::Compile(kF16CopyKernel, {}, options, artifact) == Result::SUCCESS);
        if (target == Samurai::Target::PTX) {
            CHECK(artifact.ptx.find("cvt.f32.f16") == std::string::npos);
            CHECK(artifact.ptx.find("cvt.rn.f16.f32") == std::string::npos);
        } else if (target == Samurai::Target::SPIRV) {
            CHECK_FALSE(HasSpirvCapability(artifact.spirv, spv::CapRoundingModeRTE));
        }

        const F64 doubleRoundHazard = 1.0 + std::ldexp(1.0, -11) + std::ldexp(1.0, -40);
        REQUIRE(Samurai::Compile(kF16SpecRoundingKernel, {{"S", doubleRoundHazard}}, options, artifact) == Result::SUCCESS);
        if (target == Samurai::Target::PTX) {
            CHECK(artifact.ptx.find("0f3F802000") != std::string::npos);
            CHECK(artifact.ptx.find("0f3F800000") == std::string::npos);
        } else if (target == Samurai::Target::SPIRV) {
            CHECK_FALSE(HasSpirvCapability(artifact.spirv, spv::CapFloat64));
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapRoundingModeRTE));
        } else {
            CHECK(artifact.msl.find("0x3f802000u") != std::string::npos);
        }
    }
}

TEST_CASE("Samurai executes native F16 and CF16 kernels across GPU backends",
          "[core][samurai][f16][cf16][parity]") {
    if constexpr (!Backend::GetBackend<DeviceType::CUDA>::enabled &&
                  !Backend::GetBackend<DeviceType::Vulkan>::enabled &&
                  !Backend::GetBackend<DeviceType::Metal>::enabled) {
        SKIP("No Samurai GPU backend is enabled in this build.");
    }
    RunHalfPrecisionParity<DeviceType::CUDA>();
    RunHalfPrecisionParity<DeviceType::Vulkan>();
    RunHalfPrecisionParity<DeviceType::Metal>();
}
