#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <clocale>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <jetstream/backend/base.hh>
#include <jetstream/config.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/memory/tensor.hh>
#include <jetstream/module.hh>
#include <jetstream/module_context.hh>
#include <jetstream/runtime.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/samurai.hh>
#include <jetstream/scheduler_context.hh>

#include "samurai/spirv/constants.hh"

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
#include <cuda.h>
#include <cuda_runtime.h>
#include <jetstream/runtime_context_native_cuda.hh>
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include <jetstream/backend/devices/vulkan/helpers.hh>
#include <jetstream/runtime_context_native_vulkan.hh>
#endif

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
#include <jetstream/runtime_context_native_metal.hh>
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
        "(kernel k (params (in (Buf U16))) (let ((x (subgroup-add (load in 0u64)))) (barrier)))",
        "(kernel k (params (in (Buf I8))) (let ((x (subgroup-add (load in 0u64)))) (barrier)))",
        "(kernel k (subgroup-add true))",
        "(kernel k (subgroup-min))",
        "(kernel k (subgroup-max 1u32 2u32))",
        "(kernel k (subgroup-inclusive-add (cf32 1.0f 2.0f)))",
        "(kernel k (subgroup-exclusive-add true))",
        "(kernel k (pack-f16x2 1.0f))",
        "(kernel k (pack-f16x2 true 1.0f))",
        "(kernel k (unpack-f16x2 1i32))",
        "(kernel k (f16x2-add 1u32 2.0f))",
        "(kernel k (f16x2-sub (cast U16 1u32) 2u32))",
        "(kernel k (f16x2-mul 1u32 2u64))",
        "(kernel k (f16x2-mul-add 1u32 2u32))",
        "(kernel k (f16x2-mul-add 1u32 2u32 (cf32 0.0f 0.0f)))",
        "(kernel k (params (in (Buf I16))) (subgroup-min (load in 0u64)))",
        "(kernel k (shfl-xor 1.0f))",
        "(kernel k (params (x F16)) (barrier))",
        "(fn bad_arg ((x CF16)) CF32 x) (kernel k (barrier))",
        "(fn bad_ret ((x F32)) CF16 (cf32 x x)) (kernel k (barrier))",
        "(fn bad_tuple_arg ((t (Tuple CF16 F32))) F32 1.0f) (kernel k (barrier))",
        "(fn bad_tuple_ret ((x F32)) (Tuple CF16 F32) (tuple (cf32 x x) x)) (kernel k (barrier))",
        "(kernel k (local a (Array F16 4)) (set! (at a 0u64) true))",
        "(kernel k (local a (Array CF16 4)) (barrier))",
        "(kernel k (params (out (MutBuf F16))) (atomic-add out 0u64 1.0f))",
        "(kernel k (params (in (Buf U16))) (let ((x (bitcast F16 (load in 0u64)))) (barrier)))",
        "(kernel k (floor))",
        "(kernel k (floor 1.0f 2.0f))",
        "(kernel k (floor 1i32))",
        "(kernel k (floor true))",
        "(kernel k (floor (cf32 1.0f 2.0f)))",
        "(kernel k (params (v (Buf F32x2))) (floor (load v 0u64)))",
        "(kernel k (params (v (Buf F32x4))) (floor (load v 0u64)))",
        "(fn floor ((x F32)) F32 x) (fn floor ((x F32)) F32 x) (kernel k)",
        "(fn floor ((x F32)) F32 (floor x)) (kernel k (floor 1.0f))",
        "(fn floor ((x F32) (y F32)) F32 (+ x y)) (kernel k (floor 1.0f))",
        "(fn floor ((x I32)) I32 x) (kernel k (floor 1.0f))",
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
    (a        (Buf F64))
    (b        (Buf F64))
    (outAdd   (MutBuf F64))
    (outSub   (MutBuf F64))
    (outMul   (MutBuf F64))
    (outDiv   (MutBuf F64))
    (outSqrt  (MutBuf F64))
    (outFloor (MutBuf F64))
    (outRint  (MutBuf F64))
    (outF32   (MutBuf F32))
    (outI64   (MutBuf I64))
    (n        U64))
  (let ((idx gid.x))
    (when (< idx n)
      (let ((va (load a idx))
            (vb (load b idx)))
        (store outAdd idx (+ va vb))
        (store outSub idx (- va vb))
        (store outMul idx (* va vb))
        (store outDiv idx (/ va vb))
        (store outSqrt idx (sqrt (abs va)))
        (store outFloor idx (floor va))
        (store outRint idx (rint va))
        (store outF32 idx (cast F32 (+ va vb)))
        (store outI64 idx (cast I64 (rint va)))))))
)samurai";

        const F64 qnan = std::numeric_limits<F64>::quiet_NaN();
        const F64 inf = std::numeric_limits<F64>::infinity();
        const F64 denorm = std::numeric_limits<F64>::denorm_min();
        const std::vector<F64> hostA = {
            0.0, -0.0, 1.0, -1.0, 1.5, -1.5, 0.5, -0.5,
            2.5, -2.5, 3.5, -3.5,
            123456.789012345, -98765.432109876, 1e-12, 1e12,
            0.125, 42.75, 16.0, 0.0625,
            qnan, inf, -inf, 1.0, 0.0, 1e308, -1e308, denorm, -denorm, 1e-310, -1e-310,
            4503599627370495.5, -4503599627370495.5, 4503599627370496.0, -4503599627370496.0,
        };
        const std::vector<F64> hostB = {
            1.0, 2.0, 3.0, -4.0, 0.5, -0.5, 1.0, -1.0,
            1.25, -0.5, 7.0, 0.25,
            0.000123456789, 54321.123456789, 2e-12, 0.5e12,
            0.375, -10.25, 4.0, 0.25,
            1.0, 2.0, inf, 0.0, 0.0, 10.0, -10.0, 2.0, -2.0, 2.0, -2.0,
            1.0, -1.0, 1.0, -1.0,
        };
        const U64 count = hostA.size();

        Tensor a, b, outAdd, outSub, outMul, outDiv, outSqrt, outFloor, outRint, outF32, outI64;
        REQUIRE(a.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(b.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outAdd.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outSub.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outMul.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outDiv.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outSqrt.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
        REQUIRE(outFloor.create(DeviceType::Metal, DataType::F64, {count}) == Result::SUCCESS);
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
            NativeMetalRuntimeContext::makeBufferBinding(outFloor, false),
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
        Tensor floorCpu(DeviceType::CPU, outFloor);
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
            const F64 expectedFloor = std::floor(va);
            requireFloatMatch(floorCpu.at<F64>(i), expectedFloor);
            if (expectedFloor == 0.0) {
                REQUIRE(std::signbit(floorCpu.at<F64>(i)) == std::signbit(expectedFloor));
            }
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

U64 CountSpirvOpcode(const std::vector<U32>& words, const U16 opcode) {
    U64 total = 0;
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return total;
        }
        if ((words[i] & spv::OpCodeMask) == opcode) {
            ++total;
        }
        i += count;
    }
    return total;
}

U64 CountSpirvDecoration(const std::vector<U32>& words, const U32 decoration) {
    U64 total = 0;
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return total;
        }
        const U16 op = static_cast<U16>(words[i] & spv::OpCodeMask);
        if ((op == spv::OpDecorate && count >= 3 && words[i + 2] == decoration) ||
            (op == spv::OpMemberDecorate && count >= 4 && words[i + 3] == decoration)) {
            ++total;
        }
        i += count;
    }
    return total;
}

bool HasSpirvNonWritableBuffer(const std::vector<U32>& words, const U32 binding) {
    U32 variable = 0;
    std::unordered_set<U32> variables, structs, pointers;
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return false;
        }
        const U16 op = static_cast<U16>(words[i] & spv::OpCodeMask);
        if (op == spv::OpDecorate && count == 4 && words[i + 2] == spv::DecBinding && words[i + 3] == binding) {
            variable = words[i + 1];
        } else if (op == spv::OpDecorate && count == 3 && words[i + 2] == spv::DecNonWritable) {
            variables.insert(words[i + 1]);
        } else if (op == spv::OpMemberDecorate && count == 4 && words[i + 2] == 0 && words[i + 3] == spv::DecNonWritable) {
            structs.insert(words[i + 1]);
        } else if (op == spv::OpTypePointer && count == 4 && structs.contains(words[i + 3])) {
            pointers.insert(words[i + 1]);
        } else if (op == spv::OpVariable && count >= 4 && words[i + 2] == variable) {
            return variables.contains(variable) && pointers.contains(words[i + 1]);
        }
        i += count;
    }

    return false;
}

U64 FindSpirvOpcodeOffset(const std::vector<U32>& words, const U16 opcode) {
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return words.size();
        }
        if ((words[i] & spv::OpCodeMask) == opcode) {
            return i;
        }
        i += count;
    }
    return words.size();
}

U64 CountOccurrences(const std::string& text,
                     const std::string& needle,
                     const std::size_t limit) {
    U64 count = 0;
    std::size_t position = 0;
    while ((position = text.find(needle, position)) != std::string::npos && position < limit) {
        ++count;
        position += needle.size();
    }
    return count;
}

bool HasSpirvU32Constant(const std::vector<U32>& words, const U32 expected) {
    constexpr U32 kSpirvU32Width = 32;
    U32 u32TypeId = 0;
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return false;
        }
        const U16 op = static_cast<U16>(words[i] & spv::OpCodeMask);
        if (op == spv::OpTypeInt && count == 4 && words[i + 2] == kSpirvU32Width && words[i + 3] == 0u) {
            u32TypeId = words[i + 1];
        } else if (op == spv::OpConstant && count == 4 && u32TypeId != 0 &&
                   words[i + 1] == u32TypeId && words[i + 3] == expected) {
            return true;
        }
        i += count;
    }
    return false;
}

template<DeviceType D>
bool SupportsSubgroupParity(const SamuraiRuntimeContext<D>& context) {
    if (!context.supportsInt64()) {
        return false;
    }
    if constexpr (D == DeviceType::Vulkan) {
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        constexpr U32 kRequiredSubgroupSize = 32;
        constexpr U32 kSubgroupKernelBindings = 15;
        const auto& state = Backend::State<DeviceType::Vulkan>();
        VkPhysicalDeviceSubgroupProperties subgroupProps{};
        subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &subgroupProps;
        vkGetPhysicalDeviceProperties2(state->getPhysicalDevice(), &props2);

        const VkSubgroupFeatureFlags requiredOps = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                                   VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                                   VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                                   VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if ((subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 ||
            (subgroupProps.supportedOperations & requiredOps) != requiredOps ||
            subgroupProps.subgroupSize != kRequiredSubgroupSize ||
            props2.properties.limits.maxPerStageDescriptorStorageBuffers < kSubgroupKernelBindings ||
            props2.properties.limits.maxDescriptorSetStorageBuffers < kSubgroupKernelBindings ||
            props2.properties.limits.maxPerStageResources < kSubgroupKernelBindings) {
            return false;
        }

        VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures subgroupExtended{};
        subgroupExtended.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.pNext = &subgroupExtended;
        vkGetPhysicalDeviceFeatures2(state->getPhysicalDevice(), &features2);
        return subgroupExtended.shaderSubgroupExtendedTypes == VK_TRUE;
#endif
    }
    return true;
}

template<DeviceType D>
void RequireGpuDevice() {
    try {
        if (Backend::Initialize<D>({}) != Result::SUCCESS || !Backend::State<D>()->isAvailable()) {
            SKIP("GPU backend unavailable on this host.");
        }
    } catch (Result) {
        SKIP("GPU backend unavailable on this host.");
    }
}

constexpr const char* kSubgroupParityKernel = R"samurai(
(kernel subgroup_parity
  (workgroup 64 1 1)
  (params
    (inF32       (Buf F32))
    (inU64       (Buf U64))
    (inI32       (Buf I32))
    (outShflF32  (MutBuf F32))
    (outShflU64  (MutBuf U64))
    (outShflBool (MutBuf U32))
    (outXorF32   (MutBuf F32))
    (outXorU64   (MutBuf U64))
    (outXorBool  (MutBuf U32))
    (outBallot   (MutBuf U32))
    (outSumI32   (MutBuf I32))
    (outSumU32   (MutBuf U32))
    (outSumI64   (MutBuf I64))
    (outSumU64   (MutBuf U64))
    (outSumF32   (MutBuf F32)))
  (let ((idx gid.x)
        (lane (cast U32 (& idx 31u64)))
        (vf (load inF32 idx))
        (vu (load inU64 idx))
        (vi (load inI32 idx))
        (pred (== (& lane 1u32) 0u32))
        (partner (cast U32 (- 31u32 lane))))
    (store outShflF32 idx (shfl vf partner))
    (store outShflU64 idx (shfl vu partner))
    (store outShflBool idx (select (shfl pred partner) 1u32 0u32))
    (store outXorF32 idx (shfl-xor vf 1u32))
    (store outXorU64 idx (shfl-xor vu 3u32))
    (store outXorBool idx (select (shfl-xor pred 1u32) 1u32 0u32))
    (store outBallot idx (ballot pred))
    (store outSumI32 idx (subgroup-add vi))
    (store outSumU32 idx (subgroup-add (+ lane 1u32)))
    (store outSumI64 idx (subgroup-add (cast I64 vi)))
    (store outSumU64 idx (subgroup-add vu))
    (store outSumF32 idx (subgroup-add vf))))
)samurai";

constexpr const char* kOptimizedArgmaxKernel = R"samurai(
(kernel optimized_argmax
  (workgroup 1 1 1)
  (params
    (input  (Buf F32))
    (output (MutBuf F32))
    (stride U64))
  (let ((base (* gid.x stride))
        (bestValue 0.0f)
        (bestIndex 0u32)
        (runningSum 0.0f)
        (runningPower 0.0f))
    (for (i 0u32 263u32)
      (let ((sample (load input (+ base (cast U64 i)))))
        (when (> (abs sample) (abs bestValue))
          (set! bestValue sample)
          (set! bestIndex i))
        (+= runningSum sample)
        (+= runningPower (* sample sample))))
    (store output (* gid.x 4u64) bestValue)
    (store output (+ (* gid.x 4u64) 1u64) (cast F32 bestIndex))
    (store output (+ (* gid.x 4u64) 2u64) runningSum)
    (store output (+ (* gid.x 4u64) 3u64) runningPower)))
)samurai";

constexpr const char* kBitwiseFoldKernel = R"samurai(
(kernel bitwise_fold
  (workgroup 1 1 1)
  (params (output (MutBuf U32)))
  (let ((a 6u32)
        (b 3u32))
    (store output 0u64 (| a b))
    (store output 1u64 (^ a b))
    (store output 2u64 (& a b))))
)samurai";

constexpr const char* kPartialSubgroupKernel = R"samurai(
(kernel partial_subgroup
  (workgroup 16 1 1)
  (params (outU64 (MutBuf U64)) (outF32 (MutBuf F32)))
  (let ((idx gid.x))
    (store outU64 idx (subgroup-add 1u64))
    (store outF32 idx (subgroup-add (cast F32 (+ idx 1u64))))))
)samurai";

constexpr const char* kDivergentSubgroupKernel = R"samurai(
(kernel divergent_subgroup
  (workgroup 32 1 1)
  (params (outXor (MutBuf U32)) (outSum (MutBuf U64)))
  (let ((idx gid.x))
    (store outXor idx 0u32)
    (store outSum idx 0u64)
    (when (< lid.x 16u64)
      (let ((lane (cast U32 lid.x)))
        (store outXor idx (shfl-xor lane 1u32))
        (store outSum idx (subgroup-add (+ lid.x 1u64)))))))
)samurai";

constexpr const char* kSubgroupArithmeticKernel = R"samurai(
(kernel subgroup_arithmetic
  (workgroup 48 1 1)
  (spec (T Type))
  (params (output (MutBuf T)))
  (let ((idx lid.x)
        (v (cast T (+ (cast I64 (% (* idx 13u64) 31u64)) -15)))
        (base (* idx 10u64)))
    (store output base (subgroup-min v))
    (store output (+ base 1u64) (subgroup-max v))
    (store output (+ base 2u64) (subgroup-add v))
    (store output (+ base 3u64) (subgroup-inclusive-add v))
    (store output (+ base 4u64) (subgroup-exclusive-add v))
    (when (>= (% idx 6u64) 3u64)
      (store output (+ base 5u64) (subgroup-min v))
      (store output (+ base 6u64) (subgroup-max v))
      (store output (+ base 7u64) (subgroup-add v))
      (store output (+ base 8u64) (subgroup-inclusive-add v))
      (store output (+ base 9u64) (subgroup-exclusive-add v)))))
)samurai";

constexpr DataType kSubgroupTypes[] = {
    DataType::I32, DataType::U32, DataType::F32, DataType::I64, DataType::U64, DataType::F64,
};
constexpr U64 kArithmeticLanes = 48;
constexpr U64 kSubgroupResults = 5;
constexpr U64 kArithmeticStride = 2 * kSubgroupResults;

template<typename T>
void CheckSubgroupArithmetic(const std::unordered_map<std::string, Tensor>& outputs) {
    const auto& output = outputs.at(std::string(DataTypeToName(TypeToDataType<T>())));
    constexpr U64 kWarpSize = 32;
    // Skip both signed and unsigned extrema in the full and partial groups.
    const auto inactive = [](U64 i) { return i % 6 < 3; };
    const auto value = [](U64 i) {
        return static_cast<T>(static_cast<I64>((i * 13) % 31) - 15);
    };
    Tensor host(DeviceType::CPU, output);
    CAPTURE(output.dtype());
    REQUIRE(host.shape() == Shape{kArithmeticLanes * kArithmeticStride});
    for (const bool sparse : {false, true}) {
        for (U64 start = 0; start < kArithmeticLanes; start += kWarpSize) {
            const U64 end = std::min(start + kWarpSize, kArithmeticLanes);
            T minimum = std::numeric_limits<T>::max();
            T maximum = std::numeric_limits<T>::lowest();
            T sum = 0;
            for (U64 i = start; i < end; ++i) {
                if (sparse && inactive(i)) {
                    continue;
                }
                minimum = std::min(minimum, value(i));
                maximum = std::max(maximum, value(i));
                sum += value(i);
            }
            T prefix = 0;
            for (U64 i = start; i < end; ++i) {
                if (sparse && inactive(i)) {
                    continue;
                }
                CAPTURE(sparse, i);
                const U64 base = i * kArithmeticStride + (sparse ? kSubgroupResults : 0);
                REQUIRE(host.at<T>(base) == minimum);
                REQUIRE(host.at<T>(base + 1) == maximum);
                REQUIRE(host.at<T>(base + 2) == sum);
                REQUIRE(host.at<T>(base + 4) == prefix);
                prefix += value(i);
                REQUIRE(host.at<T>(base + 3) == prefix);
            }
        }
    }
}

struct SubgroupAndOptimizerConfig : public Module::Config {
    JST_MODULE_TYPE(test_subgroup_opt);
    JST_MODULE_PARAMS();
};

template<DeviceType D>
struct SubgroupAndOptimizerRunner : public Module::Impl,
                                    public DynamicConfig<SubgroupAndOptimizerConfig>,
                                    public SamuraiRuntimeContext<D>,
                                    public Scheduler::Context {
    static constexpr U64 kLanes = 64;
    static constexpr U64 kWarpSize = 32;
    static constexpr U64 kPartialLanes = 16;
    static constexpr U64 kArgmaxBatches = 4;
    static constexpr U64 kArgmaxStride = 263;
    static constexpr U64 kArgmaxOutputsPerBatch = 4;
    static constexpr U64 kBitwiseFoldOutputs = 3;

    Tensor inF32;
    Tensor inU64;
    Tensor inI32;
    Tensor outShflF32;
    Tensor outShflU64;
    Tensor outShflBool;
    Tensor outXorF32;
    Tensor outXorU64;
    Tensor outXorBool;
    Tensor outBallot;
    Tensor outSumI32;
    Tensor outSumU32;
    Tensor outSumI64;
    Tensor outSumU64;
    Tensor outSumF32;
    Tensor argmaxInput;
    Tensor argmaxOutput;
    Tensor bitwiseOutput;
    Tensor partialOutU64;
    Tensor partialOutF32;
    Tensor divergentOutXor;
    Tensor divergentOutSum;
    std::unordered_map<std::string, Tensor> arithmeticOutputs;
    std::vector<std::string> arithmeticKernels;

    Result define() override {
        return this->defineTaint(Module::Taint::STATELESS);
    }

    Result create() override {
        const Buffer::Config shared{.residency = Residency::Shared};
        JST_CHECK(inF32.create(D, DataType::F32, {kLanes}, shared));
        JST_CHECK(inU64.create(D, DataType::U64, {kLanes}, shared));
        JST_CHECK(inI32.create(D, DataType::I32, {kLanes}, shared));
        JST_CHECK(outShflF32.create(D, DataType::F32, {kLanes}, shared));
        JST_CHECK(outShflU64.create(D, DataType::U64, {kLanes}, shared));
        JST_CHECK(outShflBool.create(D, DataType::U32, {kLanes}, shared));
        JST_CHECK(outXorF32.create(D, DataType::F32, {kLanes}, shared));
        JST_CHECK(outXorU64.create(D, DataType::U64, {kLanes}, shared));
        JST_CHECK(outXorBool.create(D, DataType::U32, {kLanes}, shared));
        JST_CHECK(outBallot.create(D, DataType::U32, {kLanes}, shared));
        JST_CHECK(outSumI32.create(D, DataType::I32, {kLanes}, shared));
        JST_CHECK(outSumU32.create(D, DataType::U32, {kLanes}, shared));
        JST_CHECK(outSumI64.create(D, DataType::I64, {kLanes}, shared));
        JST_CHECK(outSumU64.create(D, DataType::U64, {kLanes}, shared));
        JST_CHECK(outSumF32.create(D, DataType::F32, {kLanes}, shared));
        JST_CHECK(argmaxInput.create(D, DataType::F32, {kArgmaxBatches * kArgmaxStride}, shared));
        JST_CHECK(argmaxOutput.create(D, DataType::F32, {kArgmaxBatches * kArgmaxOutputsPerBatch}, shared));
        JST_CHECK(bitwiseOutput.create(D, DataType::U32, {kBitwiseFoldOutputs}, shared));
        JST_CHECK(partialOutU64.create(D, DataType::U64, {kPartialLanes}, shared));
        JST_CHECK(partialOutF32.create(D, DataType::F32, {kPartialLanes}, shared));
        JST_CHECK(divergentOutXor.create(D, DataType::U32, {kWarpSize}, shared));
        JST_CHECK(divergentOutSum.create(D, DataType::U64, {kWarpSize}, shared));
        for (const auto type : kSubgroupTypes) {
            if (type == DataType::F64 && !this->supportsFloat64()) {
                continue;
            }
            const std::string name(DataTypeToName(type));
            JST_CHECK(arithmeticOutputs[name].create(D, type, {kArithmeticLanes * kArithmeticStride}, shared));
        }

        return Result::SUCCESS;
    }

    Result computeInitialize() override {
        JST_CHECK(this->createKernel("subgroup_parity", kSubgroupParityKernel));
        JST_CHECK(this->createKernel("optimized_argmax", kOptimizedArgmaxKernel));
        JST_CHECK(this->createKernel("bitwise_fold", kBitwiseFoldKernel));
        JST_CHECK(this->createKernel("partial_subgroup", kPartialSubgroupKernel));
        JST_CHECK(this->createKernel("divergent_subgroup", kDivergentSubgroupKernel));
        for (const auto& [name, output] : arithmeticOutputs) {
            JST_CHECK(this->createKernel(name, kSubgroupArithmeticKernel, {{"T", output.dtype()}}));
            arithmeticKernels.push_back(name);
        }

        return Result::SUCCESS;
    }

    void computePlan(Samurai::Plan& plan) const override {
        plan.dispatch("subgroup_parity",
                      {1, 1, 1},
                      {&inF32, &inU64, &inI32,
                       &outShflF32, &outShflU64, &outShflBool,
                       &outXorF32, &outXorU64, &outXorBool,
                       &outBallot,
                       &outSumI32, &outSumU32, &outSumI64, &outSumU64, &outSumF32});
        const U64 stride = kArgmaxStride;
        plan.dispatch("optimized_argmax",
                      {kArgmaxBatches, 1, 1},
                      {&argmaxInput, &argmaxOutput},
                      stride);
        plan.dispatch("bitwise_fold",
                      {1, 1, 1},
                      {&bitwiseOutput});
        plan.dispatch("partial_subgroup",
                      {1, 1, 1},
                      {&partialOutU64, &partialOutF32});
        plan.dispatch("divergent_subgroup",
                      {1, 1, 1},
                      {&divergentOutXor, &divergentOutSum});
        for (const auto& name : arithmeticKernels) {
            plan.dispatch(name, {1, 1, 1}, {&arithmeticOutputs.at(name)});
        }
    }

    Result computeDeinitialize() override {
        JST_CHECK(this->destroyKernel("subgroup_parity"));
        JST_CHECK(this->destroyKernel("optimized_argmax"));
        JST_CHECK(this->destroyKernel("bitwise_fold"));
        JST_CHECK(this->destroyKernel("partial_subgroup"));
        JST_CHECK(this->destroyKernel("divergent_subgroup"));
        for (const auto& name : arithmeticKernels) {
            JST_CHECK(this->destroyKernel(name));
        }
        arithmeticKernels.clear();

        return Result::SUCCESS;
    }
};

template<DeviceType D>
void RunSubgroupAndOptimizerParity() {
    if constexpr (Backend::GetBackend<D>::enabled) {
        DYNAMIC_SECTION("Device: " << D << " Runtime: " << RuntimeType::NATIVE << " Provider: samurai") {
            RequireGpuDevice<D>();

            auto impl = std::make_shared<SubgroupAndOptimizerRunner<D>>();
            if (!SupportsSubgroupParity<D>(*impl)) {
                SKIP("Device does not support required subgroup or 64-bit integer shader features.");
            }
            // The module owns the runner. Its context and staged config point back to it.
            const std::shared_ptr<SubgroupAndOptimizerRunner<D>> borrowed(std::shared_ptr<void>{}, impl.get());
            auto context = std::make_shared<Module::Context>(
                std::static_pointer_cast<Runtime::Context>(borrowed),
                std::static_pointer_cast<Scheduler::Context>(borrowed),
                nullptr,
                nullptr);
            auto staged = std::static_pointer_cast<Module::Config>(borrowed);
            auto candidate = std::static_pointer_cast<Module::Config>(impl->candidate());
            auto module = std::make_shared<Module>(D, RuntimeType::NATIVE, "samurai", impl, context, staged, candidate);
            Parser::Map config;
            REQUIRE(module->create("subgroup_opt_test", config, {}) == Result::SUCCESS);

            constexpr U64 kLanes = SubgroupAndOptimizerRunner<D>::kLanes;
            constexpr U64 kWarpSize = SubgroupAndOptimizerRunner<D>::kWarpSize;
            constexpr U64 kArgmaxBatches = SubgroupAndOptimizerRunner<D>::kArgmaxBatches;
            constexpr U64 kArgmaxStride = SubgroupAndOptimizerRunner<D>::kArgmaxStride;
            constexpr U64 kArgmaxOutputsPerBatch = SubgroupAndOptimizerRunner<D>::kArgmaxOutputsPerBatch;

            Tensor hostF32(DeviceType::CPU, DataType::F32, {kLanes});
            Tensor hostU64(DeviceType::CPU, DataType::U64, {kLanes});
            Tensor hostI32(DeviceType::CPU, DataType::I32, {kLanes});
            for (U64 i = 0; i < kLanes; ++i) {
                hostF32.at<F32>(i) = static_cast<F32>(static_cast<I64>(i) - 20) * 0.5f;
                hostU64.at<U64>(i) = ((i + 1ULL) << 33) | (i * 17ULL + 3ULL);
                hostI32.at<I32>(i) = static_cast<I32>(i) - 30;
            }

            Tensor hostArgmaxIn(DeviceType::CPU, DataType::F32, {kArgmaxBatches * kArgmaxStride});
            for (U64 batch = 0; batch < kArgmaxBatches; ++batch) {
                for (U64 i = 0; i < kArgmaxStride; ++i) {
                    const F32 sign = ((i + batch) % 2 == 0) ? 1.0f : -1.0f;
                    hostArgmaxIn.at<F32>(batch * kArgmaxStride + i) = sign * static_cast<F32>((i * 13 + batch * 7) % 97) * 0.25f;
                }
                hostArgmaxIn.at<F32>(batch * kArgmaxStride + 40 + batch * 19) = -50.5f - static_cast<F32>(batch);
            }

            REQUIRE(impl->inF32.copyFrom(hostF32) == Result::SUCCESS);
            REQUIRE(impl->inU64.copyFrom(hostU64) == Result::SUCCESS);
            REQUIRE(impl->inI32.copyFrom(hostI32) == Result::SUCCESS);
            REQUIRE(impl->argmaxInput.copyFrom(hostArgmaxIn) == Result::SUCCESS);

            Runtime runtime("subgroup_opt_runtime", D, RuntimeType::NATIVE);
            REQUIRE(runtime.create({{"subgroup_opt_test", module}}) == Result::SUCCESS);
            std::unordered_set<std::string> skipped;
            std::unordered_set<std::string> stalled;
            std::unordered_set<std::string> failed;
            REQUIRE(runtime.compute({"subgroup_opt_test"}, skipped, stalled, failed) == Result::SUCCESS);
            REQUIRE(failed.empty());

            Tensor outShflF32Host(DeviceType::CPU, impl->outShflF32);
            Tensor outShflU64Host(DeviceType::CPU, impl->outShflU64);
            Tensor outShflBoolHost(DeviceType::CPU, impl->outShflBool);
            Tensor outXorF32Host(DeviceType::CPU, impl->outXorF32);
            Tensor outXorU64Host(DeviceType::CPU, impl->outXorU64);
            Tensor outXorBoolHost(DeviceType::CPU, impl->outXorBool);
            Tensor outBallotHost(DeviceType::CPU, impl->outBallot);
            Tensor outSumI32Host(DeviceType::CPU, impl->outSumI32);
            Tensor outSumU32Host(DeviceType::CPU, impl->outSumU32);
            Tensor outSumI64Host(DeviceType::CPU, impl->outSumI64);
            Tensor outSumU64Host(DeviceType::CPU, impl->outSumU64);
            Tensor outSumF32Host(DeviceType::CPU, impl->outSumF32);
            Tensor argmaxOutHost(DeviceType::CPU, impl->argmaxOutput);
            Tensor bitwiseOutHost(DeviceType::CPU, impl->bitwiseOutput);
            Tensor partialOutU64Host(DeviceType::CPU, impl->partialOutU64);
            Tensor partialOutF32Host(DeviceType::CPU, impl->partialOutF32);
            Tensor divergentOutXorHost(DeviceType::CPU, impl->divergentOutXor);
            Tensor divergentOutSumHost(DeviceType::CPU, impl->divergentOutSum);

            constexpr U32 kEvenLaneBallotMask = 0x55555555u;
            for (U64 warp = 0; warp < kLanes / kWarpSize; ++warp) {
                const U64 warpBase = warp * kWarpSize;
                I32 expectedI32 = 0;
                U32 expectedU32 = 0;
                I64 expectedI64 = 0;
                U64 expectedU64 = 0;
                F32 expectedF32 = 0.0f;
                for (U64 lane = 0; lane < kWarpSize; ++lane) {
                    expectedI32 += hostI32.at<I32>(warpBase + lane);
                    expectedU32 += static_cast<U32>(lane + 1);
                    expectedI64 += static_cast<I64>(hostI32.at<I32>(warpBase + lane));
                    expectedU64 += hostU64.at<U64>(warpBase + lane);
                    expectedF32 += hostF32.at<F32>(warpBase + lane);
                }

                for (U64 lane = 0; lane < kWarpSize; ++lane) {
                    const U64 idx = warpBase + lane;
                    const U64 partner = warpBase + (kWarpSize - 1 - lane);
                    const U64 xor1 = warpBase + (lane ^ 1ULL);
                    const U64 xor3 = warpBase + (lane ^ 3ULL);
                    REQUIRE(outShflF32Host.at<F32>(idx) == hostF32.at<F32>(partner));
                    REQUIRE(outShflU64Host.at<U64>(idx) == hostU64.at<U64>(partner));
                    REQUIRE(outShflBoolHost.at<U32>(idx) == (((kWarpSize - 1 - lane) & 1ULL) == 0ULL ? 1u : 0u));
                    REQUIRE(outXorF32Host.at<F32>(idx) == hostF32.at<F32>(xor1));
                    REQUIRE(outXorU64Host.at<U64>(idx) == hostU64.at<U64>(xor3));
                    REQUIRE(outXorBoolHost.at<U32>(idx) == (((lane ^ 1ULL) & 1ULL) == 0ULL ? 1u : 0u));
                    REQUIRE(outBallotHost.at<U32>(idx) == kEvenLaneBallotMask);
                    REQUIRE(outSumI32Host.at<I32>(idx) == expectedI32);
                    REQUIRE(outSumU32Host.at<U32>(idx) == expectedU32);
                    REQUIRE(outSumI64Host.at<I64>(idx) == expectedI64);
                    REQUIRE(outSumU64Host.at<U64>(idx) == expectedU64);
                    REQUIRE(std::abs(outSumF32Host.at<F32>(idx) - expectedF32) <= 1e-4f);
                }
            }

            for (U64 batch = 0; batch < kArgmaxBatches; ++batch) {
                F32 expectedBest = 0.0f;
                U32 expectedIndex = 0;
                F32 expectedSum = 0.0f;
                F32 expectedPower = 0.0f;
                for (U64 i = 0; i < kArgmaxStride; ++i) {
                    const F32 sample = hostArgmaxIn.at<F32>(batch * kArgmaxStride + i);
                    if (std::abs(sample) > std::abs(expectedBest)) {
                        expectedBest = sample;
                        expectedIndex = static_cast<U32>(i);
                    }
                    expectedSum += sample;
                    expectedPower += sample * sample;
                }
                const U64 outputBase = batch * kArgmaxOutputsPerBatch;
                REQUIRE(argmaxOutHost.at<F32>(outputBase) == expectedBest);
                REQUIRE(argmaxOutHost.at<F32>(outputBase + 1) == static_cast<F32>(expectedIndex));
                REQUIRE(std::abs(argmaxOutHost.at<F32>(outputBase + 2) - expectedSum) <= 1e-3f);
                REQUIRE(std::abs(argmaxOutHost.at<F32>(outputBase + 3) - expectedPower) <= 1e-2f);
            }

            REQUIRE(bitwiseOutHost.at<U32>(0) == 7u);
            REQUIRE(bitwiseOutHost.at<U32>(1) == 5u);
            REQUIRE(bitwiseOutHost.at<U32>(2) == 2u);

            constexpr U64 kPartialLanes = SubgroupAndOptimizerRunner<D>::kPartialLanes;
            constexpr U64 kExpectedPartialLinearSum = (kPartialLanes * (kPartialLanes + 1)) / 2;
            for (U64 lane = 0; lane < kPartialLanes; ++lane) {
                REQUIRE(partialOutU64Host.at<U64>(lane) == kPartialLanes);
                REQUIRE(std::abs(partialOutF32Host.at<F32>(lane) - static_cast<F32>(kExpectedPartialLinearSum)) <= 1e-4f);
            }
            for (U64 lane = 0; lane < kWarpSize; ++lane) {
                if (lane < kPartialLanes) {
                    REQUIRE(divergentOutXorHost.at<U32>(lane) == static_cast<U32>(lane ^ 1ULL));
                    REQUIRE(divergentOutSumHost.at<U64>(lane) == kExpectedPartialLinearSum);
                } else {
                    REQUIRE(divergentOutXorHost.at<U32>(lane) == 0u);
                    REQUIRE(divergentOutSumHost.at<U64>(lane) == 0ULL);
                }
            }

            CheckSubgroupArithmetic<I32>(impl->arithmeticOutputs);
            CheckSubgroupArithmetic<U32>(impl->arithmeticOutputs);
            CheckSubgroupArithmetic<F32>(impl->arithmeticOutputs);
            CheckSubgroupArithmetic<I64>(impl->arithmeticOutputs);
            CheckSubgroupArithmetic<U64>(impl->arithmeticOutputs);
            if (impl->supportsFloat64()) {
                CheckSubgroupArithmetic<F64>(impl->arithmeticOutputs);
            }

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

bool HasOnlySplitLoopHeaders(const std::vector<U32>& words) {
    U16 previousOp = 0;
    U64 loopMergeCount = 0;
    bool expectingBranchAfterLoopMerge = false;
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return false;
        }
        const U16 op = static_cast<U16>(words[i] & spv::OpCodeMask);
        if (expectingBranchAfterLoopMerge) {
            if (op != spv::OpBranch) {
                return false;
            }
            expectingBranchAfterLoopMerge = false;
        }
        if (op == spv::OpLoopMerge) {
            if (previousOp != spv::OpLabel) {
                return false;
            }
            ++loopMergeCount;
            expectingBranchAfterLoopMerge = true;
        }
        previousOp = op;
        i += count;
    }

    return loopMergeCount > 0 && !expectingBranchAfterLoopMerge;
}

bool HasOnlyU32Selects(const std::vector<U32>& words) {
    constexpr U32 kSpirvU32Width = 32;
    U32 u32TypeId = 0;
    bool found = false;
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return false;
        }
        const U16 op = static_cast<U16>(words[i] & spv::OpCodeMask);
        if (op == spv::OpTypeInt && count == 4 && words[i + 2] == kSpirvU32Width && words[i + 3] == 0u) {
            u32TypeId = words[i + 1];
        } else if (op == spv::OpSelect) {
            if (count != 6 || u32TypeId == 0 || words[i + 1] != u32TypeId) {
                return false;
            }
            found = true;
        }
        i += count;
    }

    return found;
}

U64 CountSpirvGlslExtInst(const std::vector<U32>& words, const U32 extOpcode) {
    U64 total = 0;
    constexpr U32 kExtInstOpcodeWordOffset = 4;
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return total;
        }
        const U16 op = static_cast<U16>(words[i] & spv::OpCodeMask);
        if (op == spv::OpExtInst && count > kExtInstOpcodeWordOffset &&
            words[i + kExtInstOpcodeWordOffset] == extOpcode) {
            ++total;
        }
        i += count;
    }

    return total;
}

constexpr const char* kNestedDataDependentLoopKernel = R"samurai(
(kernel nested_data_dependent
  (workgroup 64 1 1)
  (params
    (outerStarts (Buf U64))
    (outerEnds   (Buf U64))
    (innerStarts (Buf U64))
    (innerEnds   (Buf U64))
    (values      (Buf F32))
    (output      (MutBuf F32))
    (count       U64))
  (when (< gid.x count)
    (let ((acc 0.0f)
          (outerLo (load outerStarts gid.x))
          (outerHi (load outerEnds gid.x)))
      (for (outer outerLo outerHi)
        (let ((innerLo (load innerStarts outer))
              (innerHi (load innerEnds outer)))
          (for (inner innerLo innerHi)
            (+= acc (load values inner)))))
      (store output gid.x acc))))
)samurai";

constexpr const char* kClampedU64SubKernel = R"samurai(
(kernel clamped_u64_sub
  (workgroup 64 1 1)
  (params
    (lhs      (Buf U64))
    (rhs      (Buf U64))
    (outSat   (MutBuf U64))
    (outWrap  (MutBuf U64))
    (outWhen  (MutBuf U64))
    (outIf    (MutBuf U64))
    (count    U64))
  (when (< gid.x count)
    (let ((x (load lhs gid.x))
          (y (load rhs gid.x))
          (whenVal 0u64)
          (ifVal 0u64))
      (store outSat gid.x (select (> x y) (- x y) 0u64))
      (store outWrap gid.x (select (< x y) (- x y) 0u64))
      (when (> x y)
        (set! whenVal (- x y)))
      (store outWhen gid.x whenVal)
      (if (>= x y)
        (set! ifVal (- x y))
        (set! ifVal 0u64))
      (store outIf gid.x ifVal)
      (let ((i (+ count gid.x)) (limit 4294967303u64))
        (store outSat i (select (not (>= limit x)) (- x limit) 0u64))
        (store outWrap i (min x limit))
        (store outWhen i (select (< x y) limit x))
        (store outIf i (cast U64 (min (- (cast I64 x)) -4294967303)))
        (store outIf (+ count i)
          (cast U64 (min -9223372036854775808 (cast I64 9223372036854775807u64))))))))
)samurai";

constexpr const char* kFastU64DivModKernel = R"samurai(
(kernel fast_u64_divmod
  (workgroup 64 1 1)
  (params
    (dividends (Buf U64))
    (divisors  (Buf U64))
    (quotients (MutBuf U64))
    (remainders (MutBuf U64))
    (constMod  (MutBuf U64))
    (count     U64))
  (when (< gid.x count)
    (let ((a (load dividends gid.x))
          (b (load divisors gid.x)))
      (store quotients gid.x (/ a b))
      (store remainders gid.x (% a b))
      (store constMod gid.x (% a 6u64)))))
)samurai";

struct LoopsAndU64Config : public Module::Config {
    JST_MODULE_TYPE(test_loops_and_u64);
    JST_MODULE_PARAMS();
};

template<DeviceType D>
struct LoopsAndU64Runner : public Module::Impl,
                           public DynamicConfig<LoopsAndU64Config>,
                           public SamuraiRuntimeContext<D>,
                           public Scheduler::Context {
    static constexpr U64 kLaneCount = 64;
    static constexpr U64 kTableSize = 32;
    static constexpr U64 kValueCount = 48;

    Tensor outerStarts;
    Tensor outerEnds;
    Tensor innerStarts;
    Tensor innerEnds;
    Tensor values;
    Tensor nestedOutput;
    Tensor lhs;
    Tensor rhs;
    Tensor outSat;
    Tensor outWrap;
    Tensor outWhen;
    Tensor outIf;
    Tensor dividends;
    Tensor divisors;
    Tensor quotients;
    Tensor remainders;
    Tensor constMod;

    Result define() override {
        return this->defineTaint(Module::Taint::STATELESS);
    }

    Result create() override {
        const Buffer::Config shared{.residency = Residency::Shared};
        JST_CHECK(outerStarts.create(D, DataType::U64, {kLaneCount}, shared));
        JST_CHECK(outerEnds.create(D, DataType::U64, {kLaneCount}, shared));
        JST_CHECK(innerStarts.create(D, DataType::U64, {kTableSize}, shared));
        JST_CHECK(innerEnds.create(D, DataType::U64, {kTableSize}, shared));
        JST_CHECK(values.create(D, DataType::F32, {kValueCount}, shared));
        JST_CHECK(nestedOutput.create(D, DataType::F32, {kLaneCount}, shared));
        JST_CHECK(lhs.create(D, DataType::U64, {kLaneCount}, shared));
        JST_CHECK(rhs.create(D, DataType::U64, {kLaneCount}, shared));
        // The second batch exercises wide constants. The last checks signed constant folding.
        constexpr U64 kOutputCount = 2 * kLaneCount;
        JST_CHECK(outSat.create(D, DataType::U64, {kOutputCount}, shared));
        JST_CHECK(outWrap.create(D, DataType::U64, {kOutputCount}, shared));
        JST_CHECK(outWhen.create(D, DataType::U64, {kOutputCount}, shared));
        JST_CHECK(outIf.create(D, DataType::U64, {kOutputCount + kLaneCount}, shared));
        JST_CHECK(dividends.create(D, DataType::U64, {kLaneCount}, shared));
        JST_CHECK(divisors.create(D, DataType::U64, {kLaneCount}, shared));
        JST_CHECK(quotients.create(D, DataType::U64, {kLaneCount}, shared));
        JST_CHECK(remainders.create(D, DataType::U64, {kLaneCount}, shared));
        JST_CHECK(constMod.create(D, DataType::U64, {kLaneCount}, shared));

        return Result::SUCCESS;
    }

    Result computeInitialize() override {
        JST_CHECK(this->createKernel("nested_data_dependent", kNestedDataDependentLoopKernel));
        JST_CHECK(this->createKernel("clamped_u64_sub", kClampedU64SubKernel));
        JST_CHECK(this->createKernel("fast_u64_divmod", kFastU64DivModKernel));

        return Result::SUCCESS;
    }

    void computePlan(Samurai::Plan& plan) const override {
        const U64 count = kLaneCount;
        plan.dispatch("nested_data_dependent",
                      {1, 1, 1},
                      {&outerStarts, &outerEnds, &innerStarts, &innerEnds, &values, &nestedOutput},
                      count);
        plan.dispatch("clamped_u64_sub",
                      {1, 1, 1},
                      {&lhs, &rhs, &outSat, &outWrap, &outWhen, &outIf},
                      count);
        plan.dispatch("fast_u64_divmod",
                      {1, 1, 1},
                      {&dividends, &divisors, &quotients, &remainders, &constMod},
                      count);
    }

    Result computeDeinitialize() override {
        JST_CHECK(this->destroyKernel("nested_data_dependent"));
        JST_CHECK(this->destroyKernel("clamped_u64_sub"));
        JST_CHECK(this->destroyKernel("fast_u64_divmod"));

        return Result::SUCCESS;
    }
};

template<DeviceType D>
void RunLoopsAndU64Parity() {
    if constexpr (Backend::GetBackend<D>::enabled) {
        DYNAMIC_SECTION("Device: " << D << " Runtime: " << RuntimeType::NATIVE << " Provider: samurai") {
            RequireGpuDevice<D>();

            auto impl = std::make_shared<LoopsAndU64Runner<D>>();
            if (!impl->supportsInt64()) {
                SKIP("Device does not support required 64-bit integer shader features.");
            }
            if constexpr (D == DeviceType::Vulkan) {
                constexpr U32 kRequiredBindings = 6;
                const auto& limits = Backend::State<D>()->getPhysicalDeviceProperties().limits;
                if (limits.maxPerStageDescriptorStorageBuffers < kRequiredBindings ||
                    limits.maxDescriptorSetStorageBuffers < kRequiredBindings ||
                    limits.maxPerStageResources < kRequiredBindings) {
                    SKIP("Device does not support six storage buffer bindings.");
                }
            }

            // Module owns the runner. Its context and staged config must not own it back.
            const std::shared_ptr<LoopsAndU64Runner<D>> borrowed(std::shared_ptr<void>{}, impl.get());
            auto context = std::make_shared<Module::Context>(borrowed, borrowed, nullptr, nullptr);
            auto module = std::make_shared<Module>(D, RuntimeType::NATIVE, "samurai", impl, context,
                                                   borrowed, impl->candidate());
            Parser::Map config;
            REQUIRE(module->create("loops_and_u64_test", config, {}) == Result::SUCCESS);

            constexpr U64 kLaneCount = LoopsAndU64Runner<D>::kLaneCount;
            constexpr U64 kTableSize = LoopsAndU64Runner<D>::kTableSize;
            constexpr U64 kValueCount = LoopsAndU64Runner<D>::kValueCount;
            constexpr U64 kHighBitOffset = 1ULL << 34;

            Tensor hostOuterStarts(DeviceType::CPU, DataType::U64, {kLaneCount});
            Tensor hostOuterEnds(DeviceType::CPU, DataType::U64, {kLaneCount});
            Tensor hostInnerStarts(DeviceType::CPU, DataType::U64, {kTableSize});
            Tensor hostInnerEnds(DeviceType::CPU, DataType::U64, {kTableSize});
            Tensor hostValues(DeviceType::CPU, DataType::F32, {kValueCount});
            Tensor hostLhs(DeviceType::CPU, DataType::U64, {kLaneCount});
            Tensor hostRhs(DeviceType::CPU, DataType::U64, {kLaneCount});
            Tensor hostDividends(DeviceType::CPU, DataType::U64, {kLaneCount});
            Tensor hostDivisors(DeviceType::CPU, DataType::U64, {kLaneCount});

            for (U64 i = 0; i < kTableSize; ++i) {
                const U64 start = (i * 3) % (kValueCount - 12);
                const U64 span = (i % 5 == 0) ? 0ULL : (1ULL + (i * 5) % 13);
                hostInnerStarts.at<U64>(i) = (i % 7 == 0) ? (start + 4) : start;
                hostInnerEnds.at<U64>(i) = (i % 7 == 0) ? start : (start + span);
            }
            for (U64 i = 0; i < kValueCount; ++i) {
                hostValues.at<F32>(i) = static_cast<F32>(i + 1) * 0.25f;
            }
            for (U64 i = 0; i < kLaneCount; ++i) {
                if (i % 8 == 0) {
                    hostOuterStarts.at<U64>(i) = 10;
                    hostOuterEnds.at<U64>(i) = 4;
                } else {
                    const U64 start = (i * 2) % (kTableSize - 10);
                    hostOuterStarts.at<U64>(i) = start;
                    hostOuterEnds.at<U64>(i) = start + (i % 11);
                }

                if (i % 3 == 0) {
                    hostLhs.at<U64>(i) = kHighBitOffset + i * 19 + 100;
                    hostRhs.at<U64>(i) = kHighBitOffset + i * 7 + 5;
                } else if (i % 3 == 1) {
                    hostLhs.at<U64>(i) = kHighBitOffset + i * 13;
                    hostRhs.at<U64>(i) = kHighBitOffset + i * 13;
                } else {
                    hostLhs.at<U64>(i) = i * 5 + 3;
                    hostRhs.at<U64>(i) = kHighBitOffset + i * 11 + 7;
                }

                if (i % 4 == 0) {
                    hostDividends.at<U64>(i) = 100000 + i * 997;
                    hostDivisors.at<U64>(i) = 1 + (i % 17);
                } else if (i % 4 == 1) {
                    hostDividends.at<U64>(i) = (kHighBitOffset * 3) + i * 104729;
                    hostDivisors.at<U64>(i) = 3 + (i % 29);
                } else if (i % 4 == 2) {
                    hostDividends.at<U64>(i) = 500 + i * 13;
                    hostDivisors.at<U64>(i) = (1ULL << 32) + i * 7;
                } else {
                    hostDividends.at<U64>(i) = (kHighBitOffset * 5) + i * 1234567;
                    hostDivisors.at<U64>(i) = kHighBitOffset + i * 31 + 1;
                }
            }

            REQUIRE(impl->outerStarts.copyFrom(hostOuterStarts) == Result::SUCCESS);
            REQUIRE(impl->outerEnds.copyFrom(hostOuterEnds) == Result::SUCCESS);
            REQUIRE(impl->innerStarts.copyFrom(hostInnerStarts) == Result::SUCCESS);
            REQUIRE(impl->innerEnds.copyFrom(hostInnerEnds) == Result::SUCCESS);
            REQUIRE(impl->values.copyFrom(hostValues) == Result::SUCCESS);
            REQUIRE(impl->lhs.copyFrom(hostLhs) == Result::SUCCESS);
            REQUIRE(impl->rhs.copyFrom(hostRhs) == Result::SUCCESS);
            REQUIRE(impl->dividends.copyFrom(hostDividends) == Result::SUCCESS);
            REQUIRE(impl->divisors.copyFrom(hostDivisors) == Result::SUCCESS);

            Runtime runtime("loops_and_u64_runtime", D, RuntimeType::NATIVE);
            REQUIRE(runtime.create({{"loops_and_u64_test", module}}) == Result::SUCCESS);

            std::unordered_set<std::string> skipped;
            std::unordered_set<std::string> stalled;
            std::unordered_set<std::string> failed;
            REQUIRE(runtime.compute({"loops_and_u64_test"}, skipped, stalled, failed) == Result::SUCCESS);
            REQUIRE(failed.empty());

            Tensor nestedHost(DeviceType::CPU, impl->nestedOutput);
            Tensor outSatHost(DeviceType::CPU, impl->outSat);
            Tensor outWrapHost(DeviceType::CPU, impl->outWrap);
            Tensor outWhenHost(DeviceType::CPU, impl->outWhen);
            Tensor outIfHost(DeviceType::CPU, impl->outIf);
            Tensor quotientsHost(DeviceType::CPU, impl->quotients);
            Tensor remaindersHost(DeviceType::CPU, impl->remainders);
            Tensor constModHost(DeviceType::CPU, impl->constMod);

            for (U64 i = 0; i < kLaneCount; ++i) {
                F32 expectedNested = 0.0f;
                const U64 outerLo = hostOuterStarts.at<U64>(i);
                const U64 outerHi = hostOuterEnds.at<U64>(i);
                for (U64 outer = outerLo; outer < outerHi; ++outer) {
                    const U64 innerLo = hostInnerStarts.at<U64>(outer);
                    const U64 innerHi = hostInnerEnds.at<U64>(outer);
                    for (U64 inner = innerLo; inner < innerHi; ++inner) {
                        expectedNested += hostValues.at<F32>(inner);
                    }
                }
                REQUIRE(std::abs(nestedHost.at<F32>(i) - expectedNested) <= 1e-4f);

                const U64 x = hostLhs.at<U64>(i);
                const U64 y = hostRhs.at<U64>(i);
                const U64 expectedSat = (x > y) ? (x - y) : 0ULL;
                const U64 expectedWrap = (x < y) ? (x - y) : 0ULL;
                REQUIRE(outSatHost.at<U64>(i) == expectedSat);
                REQUIRE(outWrapHost.at<U64>(i) == expectedWrap);
                REQUIRE(outWhenHost.at<U64>(i) == expectedSat);
                REQUIRE(outIfHost.at<U64>(i) == expectedSat);

                constexpr U64 kLimit = (1ULL << 32) + 7;
                REQUIRE(outSatHost.at<U64>(kLaneCount + i) == (x > kLimit ? x - kLimit : 0ULL));
                REQUIRE(outWrapHost.at<U64>(kLaneCount + i) == std::min(x, kLimit));
                REQUIRE(outWhenHost.at<U64>(kLaneCount + i) == (x < y ? kLimit : x));
                const I64 signedMin = std::min(-static_cast<I64>(x), -static_cast<I64>(kLimit));
                REQUIRE(outIfHost.at<U64>(kLaneCount + i) == static_cast<U64>(signedMin));
                REQUIRE(outIfHost.at<U64>(2 * kLaneCount + i) == static_cast<U64>(std::numeric_limits<I64>::min()));

                const U64 dividend = hostDividends.at<U64>(i);
                const U64 divisor = hostDivisors.at<U64>(i);
                REQUIRE(quotientsHost.at<U64>(i) == (dividend / divisor));
                REQUIRE(remaindersHost.at<U64>(i) == (dividend % divisor));
                REQUIRE(constModHost.at<U64>(i) == (dividend % 6ULL));
            }

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

constexpr U64 kSharedPrefixLaneCount = 32;
constexpr U64 kSharedPrefixUnrollFactor = 16;

struct SharedPrefixCase {
    U64 count;
    bool runtimeBound = false;
};

constexpr SharedPrefixCase kSharedPrefixCases[] = {
    {kSharedPrefixLaneCount},
    {kSharedPrefixLaneCount, true},
    {kSharedPrefixUnrollFactor},
    {kSharedPrefixUnrollFactor + 1},
    {kSharedPrefixUnrollFactor + 2},
};

Samurai::Artifact CompileSharedPrefix(const SharedPrefixCase& test, const bool optimize) {
    constexpr const char* kSharedPrefixKernel = R"samurai(
(kernel shared_prefix
  (workgroup 32 1 1)
  (params (x (Buf U32)) (out (MutBuf U32)))
  (shared a (Array U32 32))
  (set! (at a lid.x) (load x gid.x))
  (barrier)
  (when (== lid.x 0u64)
    (for (j 1u64 {})
      (set! (at a j) (+ (at a j) (at a (- j 1u64))))))
  (barrier)
  (store out gid.x (at a lid.x)))
)samurai";
    const auto bound = test.runtimeBound ? "(cast U64 (load x 0u64))" : jst::fmt::format("{}u64", test.count);
    const auto source = jst::fmt::format(kSharedPrefixKernel, bound);
    Samurai::Options options;
    options.target = Samurai::Target::SPIRV;
    options.optimize = optimize;
    options.useCache = false;
    Samurai::Artifact artifact;
    REQUIRE(Samurai::Compile(source, {}, options, artifact) == Result::SUCCESS);
    return artifact;
}

U64 CountSharedPredecessorLoads(const std::vector<U32>& words) {
    U32 sharedArray = 0;
    U32 lastStoreIndex = 0;
    U64 total = 0;
    std::unordered_map<U32, U32> indices;
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return 0;
        }
        const U16 op = static_cast<U16>(words[i] & spv::OpCodeMask);
        if (op == spv::OpVariable && count >= 4 && words[i + 3] == spv::SCWorkgroup) {
            sharedArray = words[i + 2];
        } else if (op == spv::OpAccessChain && count == 5 && words[i + 3] == sharedArray) {
            indices[words[i + 2]] = words[i + 4];
        } else if (op == spv::OpStore && count >= 3 && indices.contains(words[i + 1])) {
            lastStoreIndex = indices.at(words[i + 1]);
        } else if (op == spv::OpLoad && count >= 4 && indices.contains(words[i + 3])) {
            if (indices.at(words[i + 3]) == lastStoreIndex) {
                ++total;
            }
        } else if (op == spv::OpLabel || op == spv::OpControlBarrier) {
            lastStoreIndex = 0;
        }
        i += count;
    }

    return total;
}

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
void CheckSharedPrefix(const Samurai::Artifact& artifact, const std::vector<U32>& values, const U64 count) {
    RequireGpuDevice<DeviceType::Vulkan>();
    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (!state->supportsShaderInt64()) {
        SKIP("Vulkan device lacks shaderInt64.");
    }

    const Buffer::Config shared{.residency = Residency::Shared};
    Tensor input, output;
    REQUIRE(input.create(DeviceType::Vulkan, DataType::U32, {values.size()}, shared) == Result::SUCCESS);
    REQUIRE(output.create(DeviceType::Vulkan, DataType::U32, {values.size()}, shared) == Result::SUCCESS);
    for (U64 i = 0; i < values.size(); ++i) {
        input.at<U32>(i) = values[i];
        output.at<U32>(i) = 0;
    }

    NativeVulkanRuntimeContext runtime;
    const auto& name = artifact.kernelName;
    REQUIRE(runtime.createKernelFromSpirv(name,
                                         artifact.spirv,
                                         name,
                                         artifact.params,
                                         artifact.pushConstantBytes) == Result::SUCCESS);
    const std::vector<NativeVulkanRuntimeContext::BufferBinding> buffers = {
        NativeVulkanRuntimeContext::makeBufferBinding(input),
        NativeVulkanRuntimeContext::makeBufferBinding(output),
    };
    const auto submit = [&](VkCommandBuffer& cmd) {
        JST_CHECK(runtime.scheduleKernel(name, cmd, {1, 1, 1}, buffers));
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0,
                             1,
                             &barrier,
                             0,
                             nullptr,
                             0,
                             nullptr);

        return Result::SUCCESS;
    };
    REQUIRE(Backend::SubmitOnce(state->getDevice(),
                                state->getPhysicalDevice(),
                                state->getComputeQueue(),
                                submit) == Result::SUCCESS);
    REQUIRE(runtime.destroyKernel(name) == Result::SUCCESS);

    U32 sum = 0;
    for (U64 i = 0; i < values.size(); ++i) {
        CAPTURE(i);
        sum += values[i];
        CHECK(output.at<U32>(i) == (i < count ? sum : values[i]));
    }
}
#else
void CheckSharedPrefix(const Samurai::Artifact&, const std::vector<U32>&, const U64) {
    SKIP("Vulkan backend unavailable in this build.");
}
#endif

}  // namespace

TEST_CASE("Samurai optimizes if-conversion, local promotion, LICM, and index folding",
          "[core][samurai][optimizer]") {
    constexpr const char* kLicmWithConstKernel = R"samurai(
(kernel licm_const
  (workgroup 64 1 1)
  (params (input (Buf F32)) (output (MutBuf F32)) (n U64) (row U64))
  (let ((acc 0.0f) (stride 256u64))
    (for (bit 0u32 4u32)
      (let ((chunks (/ (+ n 255u64) 256u64))
            (rowBase (+ (* row stride) 7u64)))
        (for (i 0u64 chunks)
          (+= acc (load input (+ rowBase i))))))
    (store output gid.x acc)))
)samurai";

    constexpr const char* kNestedStreamingKernel = R"samurai(
(kernel nested_streaming
  (workgroup 64 1 1)
  (params (rows (Buf U32)) (input (Buf F32)) (output (MutBuf F32)) (n U64))
  (let ((acc (load input gid.x)))
    (for (y 0u64 n)
      (when (!= (load rows y) 0u32)
        (for (x 0u64 n)
          (+= acc (load-streaming input (+ (* y n) x))))))
    (store output gid.x acc)))
)samurai";

    constexpr const char* kGuardedLoadKernel = R"samurai(
(kernel guarded_load
  (workgroup 64 1 1)
  (params (input (Buf F32)) (output (MutBuf F32)) (n U64))
  (let ((acc 0.0f))
    (when (< gid.x n)
      (set! acc (load input gid.x)))
    (store output gid.x acc)))
)samurai";

    constexpr const char* kSpirvU32IndexKernel = R"samurai(
(kernel spirv_u32_index
  (workgroup 64 1 1)
  (params (input (Buf F32)) (output (MutBuf F32)) (stride U64) (row U64))
  (let ((base (+ (* gid.x stride) (<< row 2u64)))
        (acc 0.0f))
    (unroll (k 0u64 8u64)
      (+= acc (load input (+ base k))))
    (store output gid.x acc)))
)samurai";

    constexpr const char* kMediumBodyLoopKernel = R"samurai(
(kernel medium_unroll
  (workgroup 64 1 1)
  (params (input (Buf F32)) (output (MutBuf F32)) (stride U64))
  (let ((base (* gid.x stride))
        (a 0.0f)
        (b 0.0f)
        (c 0.0f))
    (for (i 0u32 37u32)
      (let ((v (load input (+ base (cast U64 i))))
            (s (* v v))
            (t (+ (* s 0.5f) (* v 0.25f))))
        (+= a (+ v t))
        (+= b (- s t))
        (+= c (+ (* a 0.125f) (* b 0.125f)))))
    (store output gid.x (+ (+ a b) c))))
)samurai";

    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        for (const bool optimize : {false, true}) {
            CAPTURE(target, optimize);
            Samurai::Options options;
            options.target = target;
            options.optimize = optimize;
            options.useCache = false;
            Samurai::Artifact artifact;

            REQUIRE(Samurai::Compile(kOptimizedArgmaxKernel, {}, options, artifact) == Result::SUCCESS);
            if (optimize) {
                if (target == Samurai::Target::PTX) {
                    CHECK(artifact.ptx.find("L_endif_") == std::string::npos);
                    CHECK(artifact.ptx.find("selp.b32") != std::string::npos);
                    CHECK(artifact.ptx.find("[%td1+4]") != std::string::npos);
                    CHECK(artifact.ptx.find("[%td1+60]") != std::string::npos);
                } else if (target == Samurai::Target::SPIRV) {
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpSelect) > 0);
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpSelectionMerge) == 0);
                } else {
                    CHECK(artifact.msl.find(" ? ") != std::string::npos);
                    CHECK(artifact.msl.find("if (v") == std::string::npos);
                }
            }

            REQUIRE(Samurai::Compile(kMediumBodyLoopKernel, {}, options, artifact) == Result::SUCCESS);
            if (optimize && target == Samurai::Target::PTX) {
                CHECK(artifact.ptx.find("[%td1+12]") != std::string::npos);
                CHECK(artifact.ptx.find("[%td1+16]") == std::string::npos);
            }

            REQUIRE(Samurai::Compile(kNestedStreamingKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::SPIRV) {
                constexpr U32 kRowsBinding = 0;
                CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNonWritable) == 2);
                CHECK(HasSpirvNonWritableBuffer(artifact.spirv, kRowsBinding));
            }

            REQUIRE(Samurai::Compile(kLicmWithConstKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::SPIRV) {
                CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNonWritable) == 0);
            }
            if (optimize) {
                if (target == Samurai::Target::PTX) {
                    const auto loopPos = artifact.ptx.find("L_loop_0:");
                    const auto shrPos = artifact.ptx.find("shr.u64");
                    const auto addPos = artifact.ptx.find("255;");
                    REQUIRE(loopPos != std::string::npos);
                    REQUIRE(shrPos != std::string::npos);
                    REQUIRE(addPos != std::string::npos);
                    CHECK(shrPos < loopPos);
                    CHECK(addPos < loopPos);
                } else if (target == Samurai::Target::SPIRV) {
                    const U64 loopPos = FindSpirvOpcodeOffset(artifact.spirv, spv::OpLoopMerge);
                    const U64 shiftPos = FindSpirvOpcodeOffset(artifact.spirv, spv::OpShiftRightLogical);
                    REQUIRE(loopPos < artifact.spirv.size());
                    REQUIRE(shiftPos < artifact.spirv.size());
                    CHECK(shiftPos < loopPos);
                } else {
                    const auto loopPos = artifact.msl.find("while (true)");
                    const auto shiftPos = artifact.msl.find(" >> ");
                    REQUIRE(loopPos != std::string::npos);
                    REQUIRE(shiftPos != std::string::npos);
                    CHECK(shiftPos < loopPos);
                }
            }

            REQUIRE(Samurai::Compile(kGuardedLoadKernel, {}, options, artifact) == Result::SUCCESS);
            if (optimize) {
                // Memory loads inside a guard must never be speculated by if-conversion.
                if (target == Samurai::Target::PTX) {
                    const auto braPos = artifact.ptx.find("bra L_endif_");
                    const auto loadPos = artifact.ptx.find("ld.global");
                    const auto endifPos = artifact.ptx.find("L_endif_0:");
                    REQUIRE(braPos != std::string::npos);
                    REQUIRE(loadPos != std::string::npos);
                    REQUIRE(endifPos != std::string::npos);
                    CHECK(braPos < loadPos);
                    CHECK(loadPos < endifPos);
                } else if (target == Samurai::Target::SPIRV) {
                    const U64 mergePos = FindSpirvOpcodeOffset(artifact.spirv, spv::OpSelectionMerge);
                    REQUIRE(mergePos < artifact.spirv.size());
                    const U32 mergeLabelId = artifact.spirv[mergePos + 1];
                    U64 bufLoadPos = artifact.spirv.size();
                    U64 mergeLabelPos = artifact.spirv.size();
                    for (U64 i = spv::HeaderWordCount; i < artifact.spirv.size();) {
                        const U32 count = artifact.spirv[i] >> spv::WordCountShift;
                        if (count == 0 || i + count > artifact.spirv.size()) {
                            break;
                        }
                        const U16 op = static_cast<U16>(artifact.spirv[i] & spv::OpCodeMask);
                        if (op == spv::OpAccessChain && count == 6 && bufLoadPos == artifact.spirv.size()) {
                            bufLoadPos = i;
                        } else if (op == spv::OpLabel && count == 2 && artifact.spirv[i + 1] == mergeLabelId) {
                            mergeLabelPos = i;
                        }
                        i += count;
                    }
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpSelectionMerge) == 1);
                    CHECK(mergePos < bufLoadPos);
                    CHECK(bufLoadPos < mergeLabelPos);
                } else {
                    const auto ifPos = artifact.msl.find("if (v");
                    const auto loadPos = artifact.msl.find("buf0[");
                    REQUIRE(ifPos != std::string::npos);
                    REQUIRE(loadPos != std::string::npos);
                    CHECK(ifPos < loadPos);
                }
            }

            // Reassociated large shift offset must not overflow signed byte-offset calculation in PTX.
            constexpr const char* kLargeShiftOffsetKernel = R"samurai(
(kernel large_shift_offset
  (workgroup 1 1 1)
  (params (output (MutBuf U32)) (x U64))
  (store output (<< (+ x 1u64) 61u64) 1u32))
)samurai";
            REQUIRE(Samurai::Compile(kLargeShiftOffsetKernel, {}, options, artifact) == Result::SUCCESS);
            if (optimize && target == Samurai::Target::PTX) {
                CHECK(artifact.ptx.find("st.global.u32 [%td1],") != std::string::npos);
            }

            // Signed division by -1 in a potentially zero-trip loop must not be speculated by LICM.
            constexpr const char* kSignedDivNegOneKernel = R"samurai(
(kernel signed_div_neg_one
  (workgroup 1 1 1)
  (params (output (MutBuf I32)) (x I32) (n U32))
  (for (i 0u32 n)
    (store output (cast U64 i) (/ x -1i32))))
)samurai";
            REQUIRE(Samurai::Compile(kSignedDivNegOneKernel, {}, options, artifact) == Result::SUCCESS);
            if (optimize && target == Samurai::Target::PTX) {
                const auto loopPos = artifact.ptx.find("L_loop_0:");
                const auto divPos = artifact.ptx.find("div.s32");
                REQUIRE(loopPos != std::string::npos);
                REQUIRE(divPos != std::string::npos);
                CHECK(divPos > loopPos);
            }

            // Narrow integer arithmetic and shifts must wrap to their declared width in PTX.
            constexpr const char* kNarrowI8AddKernel = R"samurai(
(kernel narrow_i8_add
  (workgroup 1 1 1)
  (params (input (Buf I8)) (output (MutBuf I32)))
  (let ((x (load input 0u64))
        (c (cast I8 100i32)))
    (store output 0u64 (cast I32 (+ (+ x c) c)))))
)samurai";
            REQUIRE(Samurai::Compile(kNarrowI8AddKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                CHECK(artifact.ptx.find("cvt.s32.s8") != std::string::npos);
                if (optimize) {
                    CHECK(artifact.ptx.find("-56") == std::string::npos);
                }
            }

            constexpr const char* kNarrowU8ShiftKernel = R"samurai(
(kernel narrow_u8_shift
  (workgroup 1 1 1)
  (params (input (Buf U8)) (output (MutBuf U32)))
  (let ((x (load input 0u64))
        (eq (== (<< x (cast U8 1u32)) (<< (cast U8 128u32) (cast U8 1u32)))))
    (store output 0u64 (select eq 1u32 0u32))))
)samurai";
            REQUIRE(Samurai::Compile(kNarrowU8ShiftKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                const auto shlPos = artifact.ptx.find("shl.b32 ");
                REQUIRE(shlPos != std::string::npos);
                const auto dstStart = shlPos + std::string("shl.b32 ").size();
                const auto dstEnd = artifact.ptx.find(',', dstStart);
                REQUIRE(dstEnd != std::string::npos);
                const std::string shlDst = artifact.ptx.substr(dstStart, dstEnd - dstStart);
                CHECK(artifact.ptx.find("and.b32 " + shlDst + ", " + shlDst + ", 255;") != std::string::npos);
            }

            constexpr const char* kNarrowI8AbsKernel = R"samurai(
(kernel narrow_i8_abs
  (workgroup 1 1 1)
  (params (input (Buf I8)) (output (MutBuf I32)))
  (let ((x (load input 0u64)))
    (store output 0u64 (cast I32 (<< (abs x) (cast I8 0i32))))))
)samurai";
            REQUIRE(Samurai::Compile(kNarrowI8AbsKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                const auto absPos = artifact.ptx.find("abs.s32 ");
                REQUIRE(absPos != std::string::npos);
                const auto dstStart = absPos + std::string("abs.s32 ").size();
                const auto dstEnd = artifact.ptx.find(',', dstStart);
                REQUIRE(dstEnd != std::string::npos);
                const std::string absDst = artifact.ptx.substr(dstStart, dstEnd - dstStart);
                CHECK(artifact.ptx.find("cvt.s32.s8 " + absDst + ", " + absDst + ";") != std::string::npos);
            }

            constexpr const char* kNarrowI8DivKernel = R"samurai(
(kernel narrow_i8_div
  (workgroup 1 1 1)
  (params (input (Buf I8)) (output (MutBuf I32)))
  (let ((x (load input 0u64)))
    (store output 0u64 (cast I32 (<< (/ x (cast I8 -1i32)) (cast I8 0i32))))))
)samurai";
            REQUIRE(Samurai::Compile(kNarrowI8DivKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                const auto divPos = artifact.ptx.find("div.s32 ");
                REQUIRE(divPos != std::string::npos);
                const auto dstStart = divPos + std::string("div.s32 ").size();
                const auto dstEnd = artifact.ptx.find(',', dstStart);
                REQUIRE(dstEnd != std::string::npos);
                const std::string divDst = artifact.ptx.substr(dstStart, dstEnd - dstStart);
                CHECK(artifact.ptx.find("cvt.s32.s8 " + divDst + ", " + divDst + ";") != std::string::npos);
            }

            // Float-to-integer casts in potentially zero-trip loops must not be hoisted by LICM.
            constexpr const char* kFloatToIntLoopKernel = R"samurai(
(kernel float_to_int_loop
  (workgroup 1 1 1)
  (params (output (MutBuf I32)) (x F32) (n U32))
  (for (i 0u32 n)
    (store output (cast U64 i) (cast I32 x))))
)samurai";
            REQUIRE(Samurai::Compile(kFloatToIntLoopKernel, {}, options, artifact) == Result::SUCCESS);
            if (optimize && target == Samurai::Target::PTX) {
                const auto loopPos = artifact.ptx.find("L_loop_0:");
                const auto cvtPos = artifact.ptx.find("cvt.rzi.s32.f32");
                REQUIRE(loopPos != std::string::npos);
                REQUIRE(cvtPos != std::string::npos);
                CHECK(cvtPos > loopPos);
            }

            REQUIRE(Samurai::Compile(kBitwiseFoldKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                if (optimize) {
                    CHECK(artifact.ptx.find("or.b32") == std::string::npos);
                    CHECK(artifact.ptx.find("xor.b32") == std::string::npos);
                    CHECK(artifact.ptx.find("and.b32") == std::string::npos);
                    CHECK(artifact.ptx.find("7;") != std::string::npos);
                    CHECK(artifact.ptx.find("5;") != std::string::npos);
                    CHECK(artifact.ptx.find("2;") != std::string::npos);
                } else {
                    CHECK(artifact.ptx.find("or.b32") != std::string::npos);
                    CHECK(artifact.ptx.find("xor.b32") != std::string::npos);
                    CHECK(artifact.ptx.find("and.b32") != std::string::npos);
                }
            } else if (target == Samurai::Target::SPIRV) {
                if (optimize) {
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpBitwiseOr) == 0);
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpBitwiseXor) == 0);
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpBitwiseAnd) == 0);
                    CHECK(HasSpirvU32Constant(artifact.spirv, 7u));
                    CHECK(HasSpirvU32Constant(artifact.spirv, 5u));
                    CHECK(HasSpirvU32Constant(artifact.spirv, 2u));
                } else {
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpBitwiseOr) == 1);
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpBitwiseXor) == 1);
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpBitwiseAnd) == 1);
                }
            } else {
                if (optimize) {
                    CHECK(artifact.msl.find(" | ") == std::string::npos);
                    CHECK(artifact.msl.find(" ^ ") == std::string::npos);
                    CHECK(artifact.msl.find(" & ") == std::string::npos);
                    CHECK(artifact.msl.find("uint32_t(0x7u)") != std::string::npos);
                    CHECK(artifact.msl.find("uint32_t(0x5u)") != std::string::npos);
                    CHECK(artifact.msl.find("uint32_t(0x2u)") != std::string::npos);
                } else {
                    CHECK(artifact.msl.find(" | ") != std::string::npos);
                    CHECK(artifact.msl.find(" ^ ") != std::string::npos);
                    CHECK(artifact.msl.find(" & ") != std::string::npos);
                }
            }

            if (target == Samurai::Target::SPIRV && optimize) {
                REQUIRE(Samurai::Compile(kSpirvU32IndexKernel, {}, options, artifact) == Result::SUCCESS);
                CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNonWritable) == 2);
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpAccessChain) >= 9);
                // Def-site U32 index lowering narrows stride and row once instead of per load.
                constexpr U64 kMaxDefSiteIndexConversions = 4;
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpUConvert) <= kMaxDefSiteIndexConversions);

                constexpr const char* kNarrowReadOnlyKernel = R"samurai(
(kernel narrow_readonly
  (workgroup 64 1 1)
  (params (input (Buf I16)) (output (MutBuf I32)))
  (store output gid.x (cast I32 (load input gid.x))))
)samurai";
                REQUIRE(Samurai::Compile(kNarrowReadOnlyKernel, {}, options, artifact) == Result::SUCCESS);
                CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNonWritable) == 0);
            }
        }
    }
}

TEST_CASE("Samurai compiles portable warp and subgroup intrinsics across PTX, SPIR-V, and MSL",
          "[core][samurai][compiler][subgroup]") {
    constexpr const char* kSubgroupF64Kernel = R"samurai(
(kernel subgroup_f64
  (workgroup 64 1 1)
  (params (inD (Buf F64)) (outD (MutBuf F64)))
  (let ((v (load inD gid.x)))
    (store outD gid.x (+ (subgroup-add v) (shfl-xor v 1u32)))))
)samurai";

    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        CAPTURE(target);
        Samurai::Options options;
        options.target = target;
        options.useCache = false;
        Samurai::Artifact artifact;

        REQUIRE(Samurai::Compile(kSubgroupParityKernel, {}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.usesSubgroupOps);
        if (target == Samurai::Target::PTX) {
            CHECK(artifact.ptx.find("activemask.b32") != std::string::npos);
            CHECK(artifact.ptx.find("shfl.sync.idx.b32") != std::string::npos);
            CHECK(artifact.ptx.find("shfl.sync.bfly.b32") != std::string::npos);
            CHECK(artifact.ptx.find("vote.sync.ballot.b32") != std::string::npos);
            CHECK(artifact.ptx.find("mov.b64 {%tu0, %tu1}") != std::string::npos);
        } else if (target == Samurai::Target::SPIRV) {
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapGroupNonUniform));
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapGroupNonUniformBallot));
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapGroupNonUniformShuffle));
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapGroupNonUniformArithmetic));
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpGroupNonUniformShuffleXor) > 0);
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpGroupNonUniformIAdd) > 0);
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpGroupNonUniformFAdd) > 0);
        } else {
            CHECK(artifact.msl.find("simd_shuffle(") != std::string::npos);
            CHECK(artifact.msl.find("simd_shuffle_xor(") != std::string::npos);
            CHECK(artifact.msl.find("simd_ballot(") != std::string::npos);
            CHECK(artifact.msl.find("= simd_sum(") != std::string::npos);
            CHECK(artifact.msl.find("= samurai_simd_sum_u64(") != std::string::npos);
            CHECK(artifact.msl.find("= samurai_simd_sum_i64(") != std::string::npos);
        }

        REQUIRE(Samurai::Compile(kSubgroupF64Kernel, {}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.usesSubgroupOps);
        if (target == Samurai::Target::PTX) {
            CHECK(artifact.ptx.find("add.f64 %tdf0, %tdf0, %tdf1;") != std::string::npos);
        } else if (target == Samurai::Target::SPIRV) {
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapGroupNonUniformArithmetic));
            CHECK(HasSpirvCapability(artifact.spirv, spv::CapFloat64));
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpGroupNonUniformFAdd) > 0);
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpGroupNonUniformShuffleXor) > 0);
        } else {
            CHECK(artifact.msl.find("= samurai_simd_sum_f64(") != std::string::npos);
        }

        REQUIRE(Samurai::Compile(kDivergentSubgroupKernel, {}, options, artifact) == Result::SUCCESS);
        REQUIRE(artifact.usesSubgroupOps);
        if (target == Samurai::Target::PTX) {
            // Participation mask must be established via ballot before branching into divergent ops.
            const auto entryMaskPos = artifact.ptx.find("activemask.b32 %wm0;");
            const auto ballotPos = artifact.ptx.find("vote.sync.ballot.b32 %wm1,");
            const auto branchPos = artifact.ptx.find("bra L_endif_");
            const auto shflPos = artifact.ptx.find("shfl.sync.bfly.b32");
            REQUIRE(entryMaskPos != std::string::npos);
            REQUIRE(ballotPos != std::string::npos);
            REQUIRE(branchPos != std::string::npos);
            REQUIRE(shflPos != std::string::npos);
            CHECK(entryMaskPos < ballotPos);
            CHECK(ballotPos < branchPos);
            CHECK(branchPos < shflPos);
            const auto shflLineEnd = artifact.ptx.find('\n', shflPos);
            REQUIRE(shflLineEnd != std::string::npos);
            const std::string shflLine = artifact.ptx.substr(shflPos, shflLineEnd - shflPos);
            CHECK(shflLine.find(", %wm1;") != std::string::npos);
        }
    }
}

TEST_CASE("Samurai lowers active-lane reductions and prefix sums on every target",
          "[core][samurai][compiler][subgroup]") {
    constexpr const char* kActiveLanesKernel = R"samurai(
(kernel active_lanes
  (workgroup 32 1 1)
  (spec (T Type))
  (params (input (Buf T)) (output (MutBuf T)))
  (when (!= lid.x 0u64)
    (store output lid.x ({} (load input lid.x)))))
)samurai";
    struct Intrinsic {
        const char* name;
        const char* ptx;
        const char* msl;
        U16 signedOp;
        U16 unsignedOp;
        U16 floatOp;
        U32 operation;
    };
    constexpr Intrinsic kIntrinsics[] = {
        {"subgroup-add", "add", "simd_sum",
         spv::OpGroupNonUniformIAdd, spv::OpGroupNonUniformIAdd, spv::OpGroupNonUniformFAdd, spv::GroupOpReduce},
        {"subgroup-min", "min", "simd_min",
         spv::OpGroupNonUniformSMin, spv::OpGroupNonUniformUMin, spv::OpGroupNonUniformFMin, spv::GroupOpReduce},
        {"subgroup-max", "max", "simd_max",
         spv::OpGroupNonUniformSMax, spv::OpGroupNonUniformUMax, spv::OpGroupNonUniformFMax, spv::GroupOpReduce},
        {"subgroup-inclusive-add", "add", "simd_prefix_inclusive_sum",
         spv::OpGroupNonUniformIAdd, spv::OpGroupNonUniformIAdd, spv::OpGroupNonUniformFAdd, spv::GroupOpInclusiveScan},
        {"subgroup-exclusive-add", "add", "simd_prefix_exclusive_sum",
         spv::OpGroupNonUniformIAdd, spv::OpGroupNonUniformIAdd, spv::OpGroupNonUniformFAdd, spv::GroupOpExclusiveScan},
    };
    constexpr U64 kGroupOperationIndex = 4;
    for (const auto& intrinsic : kIntrinsics) {
        const auto source = jst::fmt::format(kActiveLanesKernel, intrinsic.name);
        const bool reduce = intrinsic.operation == spv::GroupOpReduce;
        for (const auto type : kSubgroupTypes) {
            const Samurai::SpecMap specs = {{"T", type}};
            const bool isFloat = type == DataType::F32 || type == DataType::F64;
            const bool isSigned = type == DataType::I32 || type == DataType::I64;
            for (const bool optimize : {false, true}) {
                CAPTURE(intrinsic.name, type, optimize);
                Samurai::Options options;
                options.optimize = optimize;
                options.useCache = false;
                Samurai::Artifact artifact;

                options.target = Samurai::Target::PTX;
                for (const auto* arch : {"sm_75", "sm_80"}) {
                    options.arch = arch;
                    CAPTURE(options.arch);
                    REQUIRE(Samurai::Compile(source, specs, options, artifact) == Result::SUCCESS);
                    REQUIRE(artifact.usesSubgroupOps);
                    const auto& ptx = artifact.ptx;
                    CHECK(ptx.find("vote.sync.ballot.b32 %wm1") != std::string::npos);
                    if (reduce && options.arch == "sm_80" && (type == DataType::I32 || type == DataType::U32)) {
                        const auto opcode = jst::fmt::format("redux.sync.{}.{}", intrinsic.ptx, isSigned ? "s32" : "u32");
                        CHECK(ptx.find(opcode) != std::string::npos);
                        CHECK(ptx.find(", %wm1;") != std::string::npos);
                        CHECK(ptx.find("shfl.sync.") == std::string::npos);
                    } else {
                        CHECK(ptx.find("redux.sync.") == std::string::npos);
                        CHECK(ptx.find(reduce ? "shfl.sync.bfly." : "shfl.sync.up.") != std::string::npos);
                        CHECK(ptx.find("shfl.sync.idx.") != std::string::npos);
                    }
                }

                options.target = Samurai::Target::SPIRV;
                REQUIRE(Samurai::Compile(source, specs, options, artifact) == Result::SUCCESS);
                REQUIRE(HasSpirvCapability(artifact.spirv, spv::CapGroupNonUniformArithmetic));
                const U16 op = isFloat ? intrinsic.floatOp : isSigned ? intrinsic.signedOp : intrinsic.unsignedOp;
                const U64 offset = FindSpirvOpcodeOffset(artifact.spirv, op);
                REQUIRE(offset + kGroupOperationIndex < artifact.spirv.size());
                CHECK(artifact.spirv[offset + kGroupOperationIndex] == intrinsic.operation);

                options.target = Samurai::Target::MSL;
                REQUIRE(Samurai::Compile(source, specs, options, artifact) == Result::SUCCESS);
                const auto& msl = artifact.msl;
                const bool usesHelper = type == DataType::F32 || DataTypeSize(type) == sizeof(U64);
                const auto call = usesHelper ? jst::fmt::format("= samurai_{}_", intrinsic.msl) :
                                               jst::fmt::format("= {}(", intrinsic.msl);
                CHECK(msl.find(call) != std::string::npos);
                if (type == DataType::F32) {
                    const auto mask = msl.find("simd_ballot(true)");
                    const auto full = msl.find("if (mask == 0xffffffffu)", mask);
                    const auto native = msl.find(jst::fmt::format("return {}(v);", intrinsic.msl), full);
                    const auto shuffle = msl.find("simd_shuffle(v,", native);
                    REQUIRE(mask != std::string::npos);
                    REQUIRE(full != std::string::npos);
                    REQUIRE(native < msl.find('}', full));
                    REQUIRE(shuffle != std::string::npos);
                    CHECK(msl.find("ctz(mask)", native) != std::string::npos);
                    CHECK(msl.find("mask &= mask - 1u;", shuffle) != std::string::npos);
                    if (!reduce) {
                        CHECK(msl.find("_lane [[thread_index_in_simdgroup]]") != std::string::npos);
                        CHECK(msl.find(", _lane)") != std::string::npos);
                    }
                }
            }
        }
    }
}

TEST_CASE("Samurai keeps F32 subgroup operations inside their active branches on Metal",
          "[core][samurai][compiler][subgroup]") {
    for (const bool optimize : {false, true}) {
        CAPTURE(optimize);
        Samurai::Options options;
        options.target = Samurai::Target::MSL;
        options.optimize = optimize;
        options.useCache = false;
        Samurai::Artifact artifact;
        REQUIRE(Samurai::Compile(kSubgroupArithmeticKernel, {{"T", DataType::F32}}, options, artifact) == Result::SUCCESS);
        const auto& msl = artifact.msl;
        const auto entry = msl.find("kernel void _samurai_entry");
        const auto branch = msl.find("if (v", entry);
        const auto end = msl.find('}', branch);
        REQUIRE(entry != std::string::npos);
        REQUIRE(branch != std::string::npos);
        REQUIRE(end != std::string::npos);
        for (const auto* operation : {"min", "max", "sum", "prefix_inclusive_sum", "prefix_exclusive_sum"}) {
            CAPTURE(operation);
            const auto call = jst::fmt::format("= samurai_simd_{}_f32(", operation);
            CHECK(msl.find(call, entry) < branch);
            CHECK(msl.find(call, branch) < end);
        }
    }
}

TEST_CASE("Samurai executes subgroup intrinsics and optimized loops across GPU backends",
          "[core][samurai][subgroup][optimizer][parity]") {
    if constexpr (!Backend::GetBackend<DeviceType::CUDA>::enabled &&
                  !Backend::GetBackend<DeviceType::Vulkan>::enabled &&
                  !Backend::GetBackend<DeviceType::Metal>::enabled) {
        SKIP("No Samurai GPU backend is enabled in this build.");
    }
    RunSubgroupAndOptimizerParity<DeviceType::CUDA>();
    RunSubgroupAndOptimizerParity<DeviceType::Vulkan>();
    RunSubgroupAndOptimizerParity<DeviceType::Metal>();
}

TEST_CASE("Samurai lowers structured SPIR-V loops, U64 clamped subtracts, and fast U64 division across targets",
          "[core][samurai][compiler][spirv]") {
    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        for (const bool optimize : {false, true}) {
            CAPTURE(target, optimize);
            Samurai::Options options;
            options.target = target;
            options.optimize = optimize;
            options.useCache = false;
            Samurai::Artifact artifact;

            REQUIRE(Samurai::Compile(kNestedDataDependentLoopKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::SPIRV) {
                CHECK(HasOnlySplitLoopHeaders(artifact.spirv));
                CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_UMax) > 0);
            }

            REQUIRE(Samurai::Compile(kClampedU64SubKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::SPIRV) {
                constexpr U64 kExpectedClampedSubRewritesOpt = 3;
                constexpr U64 kExpectedClampedSubRewritesNoOpt = 4;
                const U64 expectedRewrites = optimize ? kExpectedClampedSubRewritesOpt : kExpectedClampedSubRewritesNoOpt;
                CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_UMax) == expectedRewrites);
                CHECK(HasOnlyU32Selects(artifact.spirv));
            }

            REQUIRE(Samurai::Compile(kFastU64DivModKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::SPIRV) {
                constexpr U64 kExpectedFastDivModDiamondsOpt = 2;
                constexpr U64 kExpectedFastDivModDiamondsNoOpt = 3;
                const U64 expectedDiamonds = optimize ? kExpectedFastDivModDiamondsOpt : kExpectedFastDivModDiamondsNoOpt;
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpPhi) >= expectedDiamonds);
            }

            constexpr const char* kSavedComparisonKernel = R"samurai(
(kernel saved_comparison
  (workgroup 1 1 1)
  (params (out (MutBuf U64)) (a U64) (b U64))
  (let ((x a) (wasLarger (> x b)))
    (set! x 1u64)
    (when wasLarger
      (store out gid.x (- x b)))))
)samurai";
            REQUIRE(Samurai::Compile(kSavedComparisonKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::SPIRV) {
                CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_UMax) == 0);
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpSelect) == 0);
            }
        }
    }
}

TEST_CASE("Samurai executes nested data-dependent loops, U64 clamped subtracts, and U64 division across GPU backends",
          "[core][samurai][loops][u64][parity]") {
    if constexpr (!Backend::GetBackend<DeviceType::CUDA>::enabled &&
                  !Backend::GetBackend<DeviceType::Vulkan>::enabled &&
                  !Backend::GetBackend<DeviceType::Metal>::enabled) {
        SKIP("No Samurai GPU backend is enabled in this build.");
    }
    RunLoopsAndU64Parity<DeviceType::CUDA>();
    RunLoopsAndU64Parity<DeviceType::Vulkan>();
    RunLoopsAndU64Parity<DeviceType::Metal>();
}

TEST_CASE("Samurai reuses shared store indices for unrolled predecessor loads in SPIR-V",
          "[core][samurai][compiler][spirv][shared-prefix]") {
    for (const bool optimize : {false, true}) {
        for (const auto& test : kSharedPrefixCases) {
            CAPTURE(optimize, test.count, test.runtimeBound);
            const auto artifact = CompileSharedPrefix(test, optimize);
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpControlBarrier) == 2);
            if (test.count > kSharedPrefixUnrollFactor) {
                CHECK(CountSharedPredecessorLoads(artifact.spirv) == kSharedPrefixUnrollFactor - 1);
            }
        }
    }
}

TEST_CASE("Samurai preserves loop-carried shared memory updates on Vulkan",
          "[core][samurai][vulkan][shared-prefix]") {
    for (const bool optimize : {false, true}) {
        for (const auto& test : kSharedPrefixCases) {
            CAPTURE(optimize, test.count, test.runtimeBound);
            std::vector<U32> values(kSharedPrefixLaneCount, 1);
            if (test.runtimeBound || test.count < kSharedPrefixLaneCount) {
                for (U64 i = 0; i < kSharedPrefixLaneCount; ++i) {
                    values[i] = static_cast<U32>(kSharedPrefixLaneCount - i);
                }
            }
            CheckSharedPrefix(CompileSharedPrefix(test, optimize), values, test.count);
        }
    }
}

TEST_CASE("Samurai contracts single-use floating products on either side of an add",
          "[core][samurai][compiler][mul-add]") {
    constexpr const char* kMulAddKernel = R"samurai(
(kernel mul_add
  (workgroup 1 1 1)
  (params (out (MutBuf F32)) (wide (MutBuf F64))
          (a F32) (b F32) (c F32) (x F64) (y F64) (z F64))
  (store out gid.x (+ (* a b) c))
  (store wide gid.x (+ z (* x y))))
)samurai";
    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        for (const bool optimize : {false, true}) {
            CAPTURE(target, optimize);
            Samurai::Options options;
            options.target = target;
            options.optimize = optimize;
            options.useCache = false;
            Samurai::Artifact artifact;
            REQUIRE(Samurai::Compile(kMulAddKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                for (const std::string suffix : {".f32", ".f64"}) {
                    CAPTURE(suffix);
                    CHECK((artifact.ptx.find("fma.rn" + suffix) != std::string::npos) == optimize);
                    CHECK((artifact.ptx.find("mul.rn" + suffix) == std::string::npos) == optimize);
                    CHECK((artifact.ptx.find("add.rn" + suffix) == std::string::npos) == optimize);
                }
            } else if (target == Samurai::Target::SPIRV) {
                CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Fma) == (optimize ? 2 : 0));
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFMul) == (optimize ? 0 : 2));
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFAdd) == (optimize ? 0 : 2));
                CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNoContraction) == (optimize ? 0 : 4));
            } else {
                CHECK(artifact.msl.find("= samurai_f64_mul(") != std::string::npos);
                CHECK(artifact.msl.find("= samurai_f64_add(") != std::string::npos);
            }
        }
    }
}

TEST_CASE("Samurai preserves rounded products across reuse, subtraction and control flow",
          "[core][samurai][compiler][mul-add]") {
    constexpr const char* kRoundedProductsKernel = R"samurai(
(kernel rounded_products
  (workgroup 1 1 1)
  (params (out (MutBuf F32)) (a F32) (b F32) (c F32) (n U32))
  (let ((p (* a b)) (q (* b c)) (r (* a c)) (beforeBranch (* (- a) b)))
    (store out 0 (+ p c))
    (store out 1 (+ q q))
    (store out 2 (+ r b))
    (when (< gid.x n) (store out 3 p))
    (store out 4 (+ beforeBranch c))
    (let ((beforeLoop (* a (- b))))
      (for (i 0u32 n) (store out (+ i 9u32) r))
      (store out 5 (+ beforeLoop c))))
  (store out 6 (- (* a a) c))
  (store out 7 (- c (* b b)))
  (let ((s (* c c)))
    (barrier)
    (store out 8 (+ s a))))
)samurai";
    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV}) {
        CAPTURE(target);
        Samurai::Options options;
        options.target = target;
        options.optimize = true;
        options.useCache = false;
        Samurai::Artifact artifact;
        REQUIRE(Samurai::Compile(kRoundedProductsKernel, {}, options, artifact) == Result::SUCCESS);
        if (target == Samurai::Target::PTX) {
            CHECK(artifact.ptx.find("fma.") == std::string::npos);
            CHECK(artifact.ptx.find("mul.rn.f32") != std::string::npos);
            CHECK(artifact.ptx.find("add.rn.f32") != std::string::npos);
            CHECK(artifact.ptx.find("sub.rn.f32") != std::string::npos);
        } else {
            CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Fma) == 0);
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFMul) == 8);
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFAdd) == 6);
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFSub) == 2);
            CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNoContraction) == 16);
        }
    }
}

TEST_CASE("Samurai lets two products cancel",
          "[core][samurai][compiler][mul-add]") {
    constexpr const char* kCrossKernel = R"samurai(
(kernel cross
  (workgroup 1 1 1)
  (params (x (Buf CF32)) (y (Buf CF32)) (im (MutBuf F32)))
  (let ((a (load x gid.x))
        (b (load y gid.x)))
    (store im gid.x (+ (* a.re b.im) (* a.im b.re)))))
)samurai";

    constexpr const char* kComplexProductsKernel = R"samurai(
(kernel complex_products
  (workgroup 1 1 1)
  (params (x (Buf CF32)) (y (Buf CF32)) (wideX (Buf CF64)) (wideY (Buf CF64))
          (out (MutBuf CF32)) (wideOut (MutBuf CF64)))
  (let ((a (load x gid.x))
        (b (load y gid.x))
        (wa (load wideX gid.x))
        (wb (load wideY gid.x)))
    (store out gid.x (* a b))
    (store wideOut gid.x (* wa wb))))
)samurai";

    constexpr const char* kSumOfProductsEdgesKernel = R"samurai(
(kernel sum_of_products_edges
  (workgroup 1 1 1)
  (params (x (Buf CF32)) (y (Buf CF32)) (out (MutBuf F32))
          (scaleA F32) (scaleB F32) (n U32))
  (let ((base (* gid.x 7u64))
        (a0 (load x base))
        (b0 (load y base))
        (a1 (load x (+ base 1u64)))
        (b1 (load y (+ base 1u64)))
        (a2 (load x (+ base 2u64)))
        (b2 (load y (+ base 2u64)))
        (a3 (load x (+ base 3u64)))
        (b3 (load y (+ base 3u64)))
        (a4 (load x (+ base 4u64)))
        (b4 (load y (+ base 4u64)))
        (a5 (load x (+ base 5u64)))
        (b5 (load y (+ base 5u64)))
        (a6 (load x (+ base 6u64)))
        (b6 (load y (+ base 6u64)))
        (reusedFirst (* a0.re b0.im))
        (singleFirst (* a1.im b1.re))
        (reusedSecond (* a1.re b1.im))
        (outerProduct (* a5.re b5.im))
        (beforeBarrier (* a6.re b6.im)))
    (store out 0 reusedFirst)
    (store out 1 (+ reusedFirst (* a0.im b0.re)))
    (store out 2 reusedSecond)
    (store out 3 (+ singleFirst reusedSecond))
    (store out 4 (+ (* a2.re b2.im) (- (* a2.im b2.re))))
    (store out 5 (+ (- (* a3.re b3.im)) (* a3.im b3.re)))
    (store out 6 (+ (* a4.re b4.im) (- (- (* a4.im b4.re)))))
    (store out 7 (- (* a4.re b4.re) (* a4.im b4.im)))
    (when (< gid.x n)
      (store out 8 (+ outerProduct (* a5.im b5.re))))
    (barrier)
    (store out 9 (+ beforeBarrier (* a6.im b6.re)))
    (for (i 0u32 n)
      (let ((sample (load x (cast U64 i))))
        (store out (+ (cast U64 i) 10u64) (+ (* scaleA scaleB) (* sample.re sample.im)))))))
)samurai";

    constexpr const char* kNegatedAddendKernel = R"samurai(
(kernel negated_addend
  (workgroup 1 1 1)
  (params (out (MutBuf F32)) (a F32) (b F32) (c F32))
  (store out gid.x (+ (* a b) (- c))))
)samurai";

    SECTION("Direct sum of two products stays uncontracted on every target") {
        for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
            for (const bool optimize : {false, true}) {
                CAPTURE(target, optimize);
                Samurai::Options options;
                options.target = target;
                options.optimize = optimize;
                options.useCache = false;
                Samurai::Artifact artifact;
                REQUIRE(Samurai::Compile(kCrossKernel, {}, options, artifact) == Result::SUCCESS);
                if (target == Samurai::Target::PTX) {
                    CHECK(artifact.ptx.find("fma.") == std::string::npos);
                    CHECK(artifact.ptx.find("mul.rn.f32") != std::string::npos);
                    CHECK(artifact.ptx.find("add.rn.f32") != std::string::npos);
                } else if (target == Samurai::Target::SPIRV) {
                    CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Fma) == 0);
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFMul) == 2);
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFAdd) == 1);
                    CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNoContraction) == 3);
                } else {
                    const auto entry = artifact.msl.find("kernel void _samurai_entry");
                    REQUIRE(entry != std::string::npos);
                    CHECK(artifact.msl.find("fma(", entry) == std::string::npos);
                    CHECK(artifact.msl.find(" * ", entry) != std::string::npos);
                    CHECK(artifact.msl.find(" + ", entry) != std::string::npos);
                }
            }
        }
    }

    SECTION("Complex multiplication stays uncontracted in F32 and F64 on every target") {
        for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
            CAPTURE(target);
            Samurai::Options options;
            options.target = target;
            options.optimize = true;
            options.useCache = false;
            Samurai::Artifact artifact;
            REQUIRE(Samurai::Compile(kComplexProductsKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                CHECK(artifact.ptx.find("fma.") == std::string::npos);
                CHECK(artifact.ptx.find("mul.rn.f32") != std::string::npos);
                CHECK(artifact.ptx.find("add.rn.f32") != std::string::npos);
                CHECK(artifact.ptx.find("sub.rn.f32") != std::string::npos);
                CHECK(artifact.ptx.find("mul.rn.f64") != std::string::npos);
                CHECK(artifact.ptx.find("add.rn.f64") != std::string::npos);
                CHECK(artifact.ptx.find("sub.rn.f64") != std::string::npos);
            } else if (target == Samurai::Target::SPIRV) {
                CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Fma) == 0);
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFMul) == 8);
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFAdd) == 2);
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFSub) == 2);
                CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNoContraction) == 12);
            } else {
                const auto entry = artifact.msl.find("kernel void _samurai_entry");
                REQUIRE(entry != std::string::npos);
                CHECK(artifact.msl.find("fma(", entry) == std::string::npos);
                CHECK(artifact.msl.find("= samurai_f64_mul(", entry) != std::string::npos);
                CHECK(artifact.msl.find("= samurai_f64_add(", entry) != std::string::npos);
                CHECK(artifact.msl.find("= samurai_f64_sub(", entry) != std::string::npos);
            }
        }
    }

    SECTION("Reused, negated, outer-block, pre-barrier, and loop-invariant products block contraction") {
        for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
            CAPTURE(target);
            Samurai::Options options;
            options.target = target;
            options.optimize = true;
            options.useCache = false;
            Samurai::Artifact artifact;
            REQUIRE(Samurai::Compile(kSumOfProductsEdgesKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                CHECK(artifact.ptx.find("fma.") == std::string::npos);
                CHECK(artifact.ptx.find("mul.rn.f32") != std::string::npos);
                CHECK(artifact.ptx.find("add.rn.f32") != std::string::npos);
                CHECK(artifact.ptx.find("sub.rn.f32") != std::string::npos);
            } else if (target == Samurai::Target::SPIRV) {
                const U64 mulCount = CountSpirvOpcode(artifact.spirv, spv::OpFMul);
                const U64 addCount = CountSpirvOpcode(artifact.spirv, spv::OpFAdd);
                const U64 subCount = CountSpirvOpcode(artifact.spirv, spv::OpFSub);
                CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Fma) == 0);
                CHECK(mulCount > 0);
                CHECK(addCount > 0);
                CHECK(subCount > 0);
                CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNoContraction) ==
                      mulCount + addCount + subCount);
            } else {
                const auto entry = artifact.msl.find("kernel void _samurai_entry");
                REQUIRE(entry != std::string::npos);
                CHECK(artifact.msl.find("fma(", entry) == std::string::npos);
                CHECK(artifact.msl.find(" * ", entry) != std::string::npos);
                CHECK(artifact.msl.find(" + ", entry) != std::string::npos);
                CHECK(artifact.msl.find(" - ", entry) != std::string::npos);
            }
        }
    }

    SECTION("A single product added to a negated non-product still contracts") {
        for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
            for (const bool optimize : {false, true}) {
                CAPTURE(target, optimize);
                Samurai::Options options;
                options.target = target;
                options.optimize = optimize;
                options.useCache = false;
                Samurai::Artifact artifact;
                REQUIRE(Samurai::Compile(kNegatedAddendKernel, {}, options, artifact) == Result::SUCCESS);
                if (target == Samurai::Target::PTX) {
                    CHECK((artifact.ptx.find("fma.rn.f32") != std::string::npos) == optimize);
                    CHECK((artifact.ptx.find("mul.rn.f32") == std::string::npos) == optimize);
                    CHECK((artifact.ptx.find("add.rn.f32") == std::string::npos) == optimize);
                } else if (target == Samurai::Target::SPIRV) {
                    CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Fma) == (optimize ? 1 : 0));
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFMul) == (optimize ? 0 : 1));
                    CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFAdd) == (optimize ? 0 : 1));
                    CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNoContraction) == (optimize ? 0 : 2));
                } else {
                    const auto entry = artifact.msl.find("kernel void _samurai_entry");
                    REQUIRE(entry != std::string::npos);
                    CHECK(artifact.msl.find("fma(", entry) == std::string::npos);
                    CHECK(artifact.msl.find(" * ", entry) != std::string::npos);
                    CHECK(artifact.msl.find(" + ", entry) != std::string::npos);
                }
            }
        }
    }
}

TEST_CASE("Samurai schedules independent PTX reads inside a straight-line region",
          "[core][samurai][compiler][ptx]") {
    Samurai compiler;

    SECTION("Hoists independent read before sqrt while stopping at stores and barriers") {
        constexpr const char* kScheduleKernel = R"samurai(
(kernel schedule
  (workgroup 32 1 1)
  (params (a (Buf F32)) (b (MutBuf F32)))
  (let ((i gid.x)
        (x (sqrt (load a i)))
        (y (load a (+ i 1u64))))
    (store b i (+ x y))
    (let ((z (load b i)))
      (barrier)
      (store b i (+ z (load a (+ i 2u64)))))))
)samurai";
        for (const bool optimize : {false, true}) {
            CAPTURE(optimize);
            Samurai::Options options;
            options.optimize = optimize;
            Samurai::Artifact artifact;
            REQUIRE(compiler.compile(kScheduleKernel, {}, options, artifact) == Result::SUCCESS);
            const auto& ptx = artifact.ptx;
            const auto first = ptx.find("ld.global.f32");
            REQUIRE(first != std::string::npos);
            const auto second = ptx.find("ld.global.f32", first + 1);
            const auto root = ptx.find("sqrt.rn.f32");
            const auto store = ptx.find("st.global.f32");
            const auto barrier = ptx.find("bar.sync");
            REQUIRE(second != std::string::npos);
            REQUIRE(root != std::string::npos);
            REQUIRE(store != std::string::npos);
            REQUIRE(barrier != std::string::npos);
            if (optimize) {
                const auto third = ptx.find("ld.global.f32", second + 1);
                REQUIRE(third != std::string::npos);
                REQUIRE(second < root);
                REQUIRE(root < store);
                REQUIRE(store < third);
                REQUIRE(third < barrier);
                REQUIRE(barrier < ptx.rfind("ld.global.f32"));
            } else {
                REQUIRE(root < second);
            }
        }

        Samurai::Options spirvOptions;
        spirvOptions.target = Samurai::Target::SPIRV;
        Samurai::Artifact spirvArtifact;
        REQUIRE(compiler.compile(kScheduleKernel, {}, spirvOptions, spirvArtifact) == Result::SUCCESS);
        REQUIRE(!spirvArtifact.spirv.empty());
        constexpr U32 kExtInstOpcodeWordOffset = 4;
        std::vector<U64> spirvBufferLoads;
        U64 spirvSqrtOffset = spirvArtifact.spirv.size();
        U16 previousOp = 0;
        for (U64 i = spv::HeaderWordCount; i < spirvArtifact.spirv.size();) {
            const U32 count = spirvArtifact.spirv[i] >> spv::WordCountShift;
            if (count == 0 || i + count > spirvArtifact.spirv.size()) {
                break;
            }
            const U16 op = static_cast<U16>(spirvArtifact.spirv[i] & spv::OpCodeMask);
            if (op == spv::OpLoad && previousOp == spv::OpAccessChain) {
                spirvBufferLoads.push_back(i);
            } else if (op == spv::OpExtInst && count > kExtInstOpcodeWordOffset &&
                       spirvArtifact.spirv[i + kExtInstOpcodeWordOffset] == spv::GLSL_Sqrt &&
                       spirvSqrtOffset == spirvArtifact.spirv.size()) {
                spirvSqrtOffset = i;
            }
            previousOp = op;
            i += count;
        }
        const U64 spirvFirstStore = FindSpirvOpcodeOffset(spirvArtifact.spirv, spv::OpStore);
        const U64 spirvBarrier = FindSpirvOpcodeOffset(spirvArtifact.spirv, spv::OpControlBarrier);
        REQUIRE(spirvBufferLoads.size() == 4);
        REQUIRE(spirvSqrtOffset < spirvArtifact.spirv.size());
        REQUIRE(spirvFirstStore < spirvArtifact.spirv.size());
        REQUIRE(spirvBarrier < spirvArtifact.spirv.size());
        REQUIRE(spirvBufferLoads[0] < spirvSqrtOffset);
        REQUIRE(spirvSqrtOffset < spirvBufferLoads[1]);
        REQUIRE(spirvBufferLoads[1] < spirvFirstStore);
        REQUIRE(spirvFirstStore < spirvBufferLoads[2]);
        REQUIRE(spirvBufferLoads[2] < spirvBarrier);
        REQUIRE(spirvBarrier < spirvBufferLoads[3]);

        Samurai::Options mslOptions;
        mslOptions.target = Samurai::Target::MSL;
        Samurai::Artifact mslArtifact;
        REQUIRE(compiler.compile(kScheduleKernel, {}, mslOptions, mslArtifact) == Result::SUCCESS);
        const auto mslRoot = mslArtifact.msl.find("sqrt(");
        const auto mslFirstLoad = mslArtifact.msl.find("buf0[");
        REQUIRE(mslRoot != std::string::npos);
        REQUIRE(mslFirstLoad != std::string::npos);
        const auto mslSecondLoad = mslArtifact.msl.find("buf0[", mslFirstLoad + 1);
        REQUIRE(mslSecondLoad != std::string::npos);
        REQUIRE(mslRoot < mslSecondLoad);
    }

    SECTION("Hoists independent reads before float division while preserving load order") {
        constexpr const char* kDivideOrderKernel = R"samurai(
(kernel schedule_div_order
  (workgroup 32 1 1)
  (params
    (a (Buf F32))
    (b (Buf F32))
    (c (Buf F32))
    (z (Buf CF32))
    (out (MutBuf F32)))
  (let ((i gid.x)
        (q (/ (load a i) 3.0f))
        (vb (load b i))
        (vc (load c i))
        (vz (load z i)))
    (store out i (+ (+ (+ q vb) vc) (+ vz.re vz.im)))))
)samurai";
        Samurai::Artifact artifact;
        REQUIRE(compiler.compile(kDivideOrderKernel, {}, {}, artifact) == Result::SUCCESS);
        const auto& ptx = artifact.ptx;
        const auto divideOffset = ptx.find("div.rn.f32");
        const auto bufferA = ptx.find("add.u64 %td1, %buf0,");
        const auto bufferB = ptx.find("add.u64 %td1, %buf1,");
        const auto bufferC = ptx.find("add.u64 %td1, %buf2,");
        const auto bufferZ = ptx.find("add.u64 %td1, %buf3,");
        REQUIRE(divideOffset != std::string::npos);
        REQUIRE(bufferA != std::string::npos);
        REQUIRE(bufferB != std::string::npos);
        REQUIRE(bufferC != std::string::npos);
        REQUIRE(bufferZ != std::string::npos);
        REQUIRE(bufferA < bufferB);
        REQUIRE(bufferB < bufferC);
        REQUIRE(bufferC < bufferZ);
        REQUIRE(bufferZ < divideOffset);
        REQUIRE(CountOccurrences(ptx, "ld.global.f32", divideOffset) == 3);
        REQUIRE(CountOccurrences(ptx, "ld.global.v2.f32", divideOffset) == 1);
    }

    SECTION("Hoists independent read before standalone hypot and stops directly at a barrier") {
        constexpr const char* kHypotBarrierKernel = R"samurai(
(kernel schedule_hypot_barrier
  (workgroup 32 1 1)
  (params (z (Buf CF32)) (a (Buf F32)) (out (MutBuf F32)))
  (let ((i gid.x)
        (m (abs (load z i)))
        (beforeBarrier (load a i)))
    (barrier)
    (store out i (+ (+ m beforeBarrier) (load a (+ i 1u64))))))
)samurai";
        for (const bool optimize : {false, true}) {
            CAPTURE(optimize);
            Samurai::Options options;
            options.optimize = optimize;
            Samurai::Artifact artifact;
            REQUIRE(compiler.compile(kHypotBarrierKernel, {}, options, artifact) == Result::SUCCESS);
            const auto& ptx = artifact.ptx;
            const auto hypotRoot = ptx.find("sqrt.rn.f32");
            const auto barrierOffset = ptx.find("bar.sync");
            const auto firstFloatLoad = ptx.find("ld.global.f32");
            REQUIRE(hypotRoot != std::string::npos);
            REQUIRE(barrierOffset != std::string::npos);
            REQUIRE(firstFloatLoad != std::string::npos);
            const auto secondFloatLoad = ptx.find("ld.global.f32", firstFloatLoad + 1);
            REQUIRE(secondFloatLoad != std::string::npos);
            if (optimize) {
                REQUIRE(firstFloatLoad < hypotRoot);
                REQUIRE(hypotRoot < barrierOffset);
                REQUIRE(barrierOffset < secondFloatLoad);
            } else {
                REQUIRE(hypotRoot < firstFloatLoad);
            }
        }
    }

    SECTION("Preserves load order and stops at dependent loads, atomics, stores, and control flow") {
        constexpr const char* kDependentLoadKernel = R"samurai(
(kernel schedule_dep_load
  (workgroup 32 1 1)
  (params (a (Buf F32)) (out (MutBuf F32)))
  (let ((i gid.x)
        (x (sqrt (load a i)))
        (idx (cast U64 x))
        (dep (load a idx))
        (indep (load a (+ i 1u64))))
    (store out i (+ dep indep))))
)samurai";
        Samurai::Artifact dependentArtifact;
        REQUIRE(compiler.compile(kDependentLoadKernel, {}, {}, dependentArtifact) == Result::SUCCESS);
        const auto dependentRoot = dependentArtifact.ptx.find("sqrt.rn.f32");
        REQUIRE(dependentRoot != std::string::npos);
        REQUIRE(CountOccurrences(dependentArtifact.ptx, "ld.global.f32", dependentRoot) == 1);

        constexpr const char* kAtomicBoundaryKernel = R"samurai(
(kernel schedule_atomic
  (workgroup 32 1 1)
  (params (a (Buf F32)) (acc (MutBuf F32)) (out (MutBuf F32)))
  (let ((i gid.x)
        (x (sqrt (load a i)))
        (prev (atomic-add acc 0u64 x))
        (y (load a (+ i 1u64))))
    (store out i (+ prev y))))
)samurai";
        Samurai::Artifact atomicArtifact;
        REQUIRE(compiler.compile(kAtomicBoundaryKernel, {}, {}, atomicArtifact) == Result::SUCCESS);
        const auto atomicRoot = atomicArtifact.ptx.find("sqrt.rn.f32");
        const auto atomicOffset = atomicArtifact.ptx.find("atom.global.add.f32");
        const auto atomicFirstLoad = atomicArtifact.ptx.find("ld.global.f32");
        REQUIRE(atomicRoot != std::string::npos);
        REQUIRE(atomicOffset != std::string::npos);
        REQUIRE(atomicFirstLoad != std::string::npos);
        const auto atomicSecondLoad = atomicArtifact.ptx.find("ld.global.f32", atomicFirstLoad + 1);
        REQUIRE(atomicSecondLoad != std::string::npos);
        REQUIRE(atomicRoot < atomicOffset);
        REQUIRE(atomicOffset < atomicSecondLoad);

        constexpr const char* kControlBoundaryKernel = R"samurai(
(kernel schedule_control
  (workgroup 32 1 1)
  (params (a (Buf F32)) (out (MutBuf F32)) (n U64))
  (let ((i gid.x)
        (x (sqrt (load a i))))
    (when (< (+ i 1u64) n)
      (store out i (+ x (load a (+ i 1u64)))))))
)samurai";
        Samurai::Artifact controlArtifact;
        REQUIRE(compiler.compile(kControlBoundaryKernel, {}, {}, controlArtifact) == Result::SUCCESS);
        const auto controlRoot = controlArtifact.ptx.find("sqrt.rn.f32");
        const auto controlBranch = controlArtifact.ptx.find("bra L_endif_");
        const auto controlEndif = controlArtifact.ptx.find("L_endif_0:");
        const auto controlFirstLoad = controlArtifact.ptx.find("ld.global.f32");
        REQUIRE(controlRoot != std::string::npos);
        REQUIRE(controlBranch != std::string::npos);
        REQUIRE(controlEndif != std::string::npos);
        REQUIRE(controlFirstLoad != std::string::npos);
        const auto controlGuardedLoad = controlArtifact.ptx.find("ld.global.f32", controlFirstLoad + 1);
        REQUIRE(controlGuardedLoad != std::string::npos);
        REQUIRE(CountOccurrences(controlArtifact.ptx, "ld.global.f32", controlRoot) == 1);
        REQUIRE(controlRoot < controlBranch);
        REQUIRE(controlBranch < controlGuardedLoad);
        REQUIRE(controlGuardedLoad < controlEndif);

        constexpr const char* kLocalBoundaryKernel = R"samurai(
(kernel schedule_local
  (workgroup 32 1 1)
  (params (a (Buf F32)) (out (MutBuf F32)) (n U64))
  (let ((i gid.x)
        (acc 0.0f))
    (for (step 0u64 n)
      (let ((base (+ i step))
            (x (/ (load a base) 3.0f))
            (l acc)
            (y (load a (+ base 1u64))))
        (set! acc (+ x l))
        (store out base (+ (+ acc y) (load a (+ base 2u64))))))))
)samurai";
        Samurai::Artifact localArtifact;
        REQUIRE(compiler.compile(kLocalBoundaryKernel, {}, {}, localArtifact) == Result::SUCCESS);
        const auto localDivide = localArtifact.ptx.find("div.rn.f32");
        const auto localLoad = localArtifact.ptx.find(", %lv0;");
        const auto localStore = localArtifact.ptx.find("mov.f32 %lv0,", localDivide);
        const auto lastLoad = localArtifact.ptx.rfind("ld.global.f32");
        REQUIRE(localDivide != std::string::npos);
        REQUIRE(localLoad != std::string::npos);
        REQUIRE(localStore != std::string::npos);
        REQUIRE(lastLoad != std::string::npos);
        // Load y crosses LocalLoad(acc), while the load after LocalStore(acc) stays after div.
        REQUIRE(CountOccurrences(localArtifact.ptx, "ld.global.f32", localDivide) == 2);
        REQUIRE(CountOccurrences(localArtifact.ptx, "ld.global.f32", localArtifact.ptx.size()) == 3);
        REQUIRE(localDivide < localLoad);
        REQUIRE(localLoad < localStore);
        REQUIRE(localStore < lastLoad);

        constexpr const char* kIntegerDivideKernel = R"samurai(
(kernel schedule_int_div
  (workgroup 32 1 1)
  (params (a (Buf U32)) (b (Buf F32)) (out (MutBuf F32)) (d U32))
  (let ((i gid.x)
        (q (/ (load a i) d))
        (y (load b i)))
    (store out i (+ (cast F32 q) y))))
)samurai";
        Samurai::Artifact integerDivideArtifact;
        REQUIRE(compiler.compile(kIntegerDivideKernel, {}, {}, integerDivideArtifact) == Result::SUCCESS);
        const auto integerDivideOffset = integerDivideArtifact.ptx.find("div.u32");
        const auto floatLoadOffset = integerDivideArtifact.ptx.find("ld.global.f32");
        REQUIRE(integerDivideOffset != std::string::npos);
        REQUIRE(floatLoadOffset != std::string::npos);
        REQUIRE(integerDivideOffset < floatLoadOffset);
    }

    SECTION("Caps hoisted reads at the 32-word budget and 512-instruction lookahead") {
        constexpr U64 kScalarTrailingReads = 33;
        constexpr U64 kScalarExpectedBeforeSqrt = 33;
        constexpr U64 kScalarTotalReads = kScalarTrailingReads + 1;
        std::string scalarSource =
            "(kernel schedule_budget_scalar\n"
            "  (workgroup 32 1 1)\n"
            "  (params (a (Buf F32)) (out (MutBuf F32)))\n"
            "  (let ((i gid.x)\n"
            "        (x (sqrt (load a i)))\n";
        for (U64 k = 1; k <= kScalarTrailingReads; ++k) {
            scalarSource += jst::fmt::format("        (v{} (load a (+ i {}u64)))\n", k, k);
        }
        scalarSource += "        (s (+ x v1)))\n    (store out i ";
        for (U64 k = 2; k <= kScalarTrailingReads; ++k) {
            scalarSource += "(+ ";
        }
        scalarSource += "s";
        for (U64 k = 2; k <= kScalarTrailingReads; ++k) {
            scalarSource += jst::fmt::format(" v{})", k);
        }
        scalarSource += ")))\n";

        Samurai::Artifact scalarArtifact;
        REQUIRE(compiler.compile(scalarSource, {}, {}, scalarArtifact) == Result::SUCCESS);
        const auto scalarRootOffset = scalarArtifact.ptx.find("sqrt.rn.f32");
        REQUIRE(scalarRootOffset != std::string::npos);
        // 1 initial load for sqrt + 32 hoisted 1-word loads = 33 before sqrt; 34th stays after.
        REQUIRE(CountOccurrences(scalarArtifact.ptx, "ld.global.f32", scalarRootOffset) == kScalarExpectedBeforeSqrt);
        REQUIRE(CountOccurrences(scalarArtifact.ptx, "ld.global.f32", scalarArtifact.ptx.size()) == kScalarTotalReads);

        // Mixed-width budget: 15 CF32 reads (30 words) + 1 F32 read (1 word) = 31 words hoisted.
        // Next CF32 read (2 words) would total 33 > 32, so it and the trailing F32 read stay after sqrt.
        constexpr U64 kMixedHoistedPairs = 15;
        constexpr U64 kMixedTotalPairs = kMixedHoistedPairs + 1;
        constexpr U64 kMixedHoistedScalarsBeforeSqrt = 2;
        constexpr U64 kMixedTotalScalars = 3;
        std::string mixedSource =
            "(kernel schedule_budget_mixed\n"
            "  (workgroup 32 1 1)\n"
            "  (params (a (Buf F32)) (z (Buf CF32)) (out (MutBuf F32)))\n"
            "  (let ((i gid.x)\n"
            "        (x (sqrt (load a i)))\n";
        for (U64 k = 0; k < kMixedHoistedPairs; ++k) {
            mixedSource += jst::fmt::format("        (z{} (load z (+ i {}u64)))\n", k, k);
        }
        mixedSource += jst::fmt::format(
            "        (s0 (load a (+ i 1u64)))\n"
            "        (zOver (load z (+ i {}u64)))\n"
            "        (sTrail (load a (+ i 2u64)))\n"
            "        (acc (+ (+ (+ x s0) (+ zOver.re zOver.im)) sTrail)))\n"
            "    (store out i ",
            kMixedHoistedPairs);
        for (U64 k = 0; k < kMixedHoistedPairs; ++k) {
            mixedSource += "(+ ";
        }
        mixedSource += "acc";
        for (U64 k = 0; k < kMixedHoistedPairs; ++k) {
            mixedSource += jst::fmt::format(" (+ z{}.re z{}.im))", k, k);
        }
        mixedSource += ")))\n";

        Samurai::Artifact mixedArtifact;
        REQUIRE(compiler.compile(mixedSource, {}, {}, mixedArtifact) == Result::SUCCESS);
        const auto mixedRootOffset = mixedArtifact.ptx.find("sqrt.rn.f32");
        REQUIRE(mixedRootOffset != std::string::npos);
        REQUIRE(CountOccurrences(mixedArtifact.ptx, "ld.global.v2.f32", mixedRootOffset) == kMixedHoistedPairs);
        REQUIRE(CountOccurrences(mixedArtifact.ptx, "ld.global.v2.f32", mixedArtifact.ptx.size()) == kMixedTotalPairs);
        REQUIRE(CountOccurrences(mixedArtifact.ptx, "ld.global.f32", mixedRootOffset) == kMixedHoistedScalarsBeforeSqrt);
        REQUIRE(CountOccurrences(mixedArtifact.ptx, "ld.global.f32", mixedArtifact.ptx.size()) == kMixedTotalScalars);

        // Lookahead cap: an independent read within 512 instructions hoists, while one past 512 stays after sqrt.
        const auto buildLookaheadKernel = [](const std::string& name, const U64 chainLength) {
            std::string source = jst::fmt::format(
                "(kernel {}\n"
                "  (workgroup 32 1 1)\n"
                "  (params (a (Buf F32)) (out (MutBuf F32)))\n"
                "  (let ((i gid.x)\n"
                "        (x (sqrt (load a i)))\n"
                "        (t0 (+ x x))\n",
                name);
            for (U64 k = 1; k < chainLength; ++k) {
                source += jst::fmt::format("        (t{} (+ t{} x))\n", k, k - 1);
            }
            source += jst::fmt::format(
                "        (y (load a (+ i 1u64))))\n"
                "    (store out i (+ t{} y))))\n",
                chainLength - 1);
            return source;
        };

        constexpr U64 kWithinLookaheadOps = 16;
        constexpr U64 kBeyondLookaheadOps = 512;
        Samurai::Artifact withinArtifact;
        REQUIRE(compiler.compile(buildLookaheadKernel("schedule_lookahead_in", kWithinLookaheadOps),
                                 {},
                                 {},
                                 withinArtifact) == Result::SUCCESS);
        const auto withinRootOffset = withinArtifact.ptx.find("sqrt.rn.f32");
        REQUIRE(withinRootOffset != std::string::npos);
        REQUIRE(CountOccurrences(withinArtifact.ptx, "ld.global.f32", withinRootOffset) == 2);

        Samurai::Artifact beyondArtifact;
        REQUIRE(compiler.compile(buildLookaheadKernel("schedule_lookahead_out", kBeyondLookaheadOps),
                                 {},
                                 {},
                                 beyondArtifact) == Result::SUCCESS);
        const auto beyondRootOffset = beyondArtifact.ptx.find("sqrt.rn.f32");
        REQUIRE(beyondRootOffset != std::string::npos);
        REQUIRE(CountOccurrences(beyondArtifact.ptx, "ld.global.f32", beyondRootOffset) == 1);
        REQUIRE(CountOccurrences(beyondArtifact.ptx, "ld.global.f32", beyondArtifact.ptx.size()) == 2);
    }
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
            RequireGpuDevice<D>();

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

    constexpr const char* kF16TupleKernel = R"samurai(
(fn widen ((pair (Tuple (Tuple F32) (Tuple F16)))) (Tuple (Tuple F32) (Tuple F32)) pair)
(kernel f16_tuple
  (workgroup 64 1 1)
  (params (input (Buf F16)) (output (MutBuf F32)))
  (let ((i (* 2u64 gid.x)) (j (+ i 1u64))
        ((left right) (widen (tuple (tuple (load input i)) (tuple (load input j)))))
        ((x) left) ((y) right))
    (store output i x)
    (store output j y)))
)samurai";

    constexpr const char* kF16DivideKernel = R"samurai(
(kernel f16_divide
  (workgroup 64 1 1)
  (params (input (Buf F16)) (output (MutBuf F16)))
  (let ((i (* 2u64 gid.x)))
    (store output gid.x (/ (load input i) (load input (+ i 1u64))))))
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
    (outF (MutBuf F32))
    (outP (MutBuf U32)))
  (store outH gid.x S)
  (store outF gid.x (cast F16 S))
  (store outP gid.x (pack-f16x2 S S)))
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

        options.preserveFloat16Denorms = true;
        for (const bool optimize : {false, true}) {
            CAPTURE(optimize);
            auto divideOptions = options;
            divideOptions.optimize = optimize;
            REQUIRE(Samurai::Compile(kF16DivideKernel, {}, divideOptions, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::SPIRV) {
                CHECK(HasSpirvCapability(artifact.spirv, spv::CapDenormPreserve));
            } else if (target == Samurai::Target::MSL) {
                CHECK(artifact.msl.find("const volatile float quotient_") != std::string::npos);
                CHECK(artifact.msl.find("static_cast<half>(quotient_") != std::string::npos);
            }
        }

        REQUIRE(Samurai::Compile(kF16TupleKernel, {}, options, artifact) == Result::SUCCESS);
        if (target == Samurai::Target::SPIRV) {
            CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFConvert) == 2);
        }

        REQUIRE(Samurai::Compile(kF16CopyKernel, {}, options, artifact) == Result::SUCCESS);
        if (target == Samurai::Target::PTX) {
            CHECK(artifact.ptx.find("cvt.f32.f16") == std::string::npos);
            CHECK(artifact.ptx.find("cvt.rn.f16.f32") == std::string::npos);
        } else if (target == Samurai::Target::SPIRV) {
            CHECK_FALSE(HasSpirvCapability(artifact.spirv, spv::CapRoundingModeRTE));
            CHECK_FALSE(HasSpirvCapability(artifact.spirv, spv::CapDenormPreserve));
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

TEST_CASE("Samurai pairs independent half expressions and preserves scalar dependencies",
          "[core][samurai][compiler][f16][f16x2]") {
    constexpr const char* kHalfKernel = R"samurai(
(fn square ((x F16)) F16 (* x x))
(fn offset ((x F32)) F32 (+ x 0.25f))
(fn pair ((xy (Tuple F16 F32))) (Tuple F16 F32) xy)
(kernel half_math
  (workgroup 32 1 1)
  (params (input (Buf F16)) (output (MutBuf F32)))
  (let ((i (* gid.x 2u64)) (j (+ i 1u64))
        (a (load-streaming input i)) (b (load input j))
        (p (square a)) (q (square b))
        (one (cast F16 1.0f))
        (x (+ p one)) (y (+ q one))
        ((lo hi) (pair (tuple (abs (- x y)) y))))
    (store output i (offset lo))
    (store output j hi)))
)samurai";
    constexpr const char* kOrderedKernel = R"samurai(
(kernel ordered
  (workgroup 32 1 1)
  (params (data (MutBuf F16)))
  (let ((i gid.x) (a (load data i)) (b (cast F16 1.0f))
        (x (+ a b)) (y (+ x b)))
    (store data i y)
    (store data i (+ (load data i) b))
    (barrier)
    (store data i (+ a a))))
)samurai";
    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        for (const bool optimize : {false, true}) {
            CAPTURE(target, optimize);
            Samurai::Options options;
            options.target = target;
            options.optimize = optimize;
            Samurai::Artifact artifact;
            REQUIRE(Samurai::Compile(kHalfKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                CHECK(artifact.ptx.find(optimize ? "mul.rn.f16x2 " : "mul.rn.f16 ") != std::string::npos);
                CHECK(artifact.ptx.find(optimize ? "add.rn.f16x2 " : "add.rn.f16 ") != std::string::npos);
                CHECK(artifact.ptx.find("sub.rn.f16 ") != std::string::npos);
                CHECK(artifact.ptx.find("abs.f16 ") != std::string::npos);
                CHECK(artifact.ptx.find("add.rn.f32 ") != std::string::npos);
            } else if (target == Samurai::Target::SPIRV) {
                CHECK(HasSpirvCapability(artifact.spirv, spv::CapFloat16));
                CHECK(HasSpirvCapability(artifact.spirv, spv::CapStorageBuffer16BitAccess));
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFMul) == (optimize ? 1 : 2));
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFAdd) == (optimize ? 2 : 3));
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFSub) == 1);
            } else {
                CHECK((artifact.msl.find("const half2 ") != std::string::npos) == optimize);
                CHECK(artifact.msl.find("const half ") != std::string::npos);
                CHECK(artifact.msl.find("fabs(") != std::string::npos);
            }

            REQUIRE(Samurai::Compile(kOrderedKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                CHECK(artifact.ptx.find("add.rn.f16x2") == std::string::npos);
            } else if (target == Samurai::Target::SPIRV) {
                CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFAdd) == 4);
            } else {
                CHECK(artifact.msl.find("half2") == std::string::npos);
            }
        }
    }
}

TEST_CASE("Samurai lowers packed half arithmetic without half storage", "[core][samurai][compiler][f16x2]") {
    constexpr const char* kPackedKernel = R"samurai(
(kernel packed
  (workgroup 32 1 1)
  (params (input (Buf U32)) (output (MutBuf U32)))
  (let ((a (load input gid.x)) (b (load input (+ gid.x 1u64)))
        (sum (f16x2-add a b)) (diff (f16x2-sub a b))
        (product (f16x2-mul sum diff))
        (result (f16x2-mul-add a b product))
        ((lo hi) (unpack-f16x2 result)))
    (store output gid.x (pack-f16x2 hi lo))))
)samurai";

    for (const bool optimize : {false, true}) {
        CAPTURE(optimize);
        Samurai::Options options;
        options.optimize = optimize;
        options.useCache = false;
        Samurai::Artifact artifact;
        options.target = Samurai::Target::PTX;
        options.arch = "sm_52";
        REQUIRE(Samurai::Compile(kPackedKernel, {}, options, artifact) == Result::ERROR);
        options.arch = "sm_53";
        REQUIRE(Samurai::Compile(kPackedKernel, {}, options, artifact) == Result::SUCCESS);
        CHECK(artifact.ptx.find("add.rn.f16x2") != std::string::npos);
        CHECK(artifact.ptx.find("sub.rn.f16x2") != std::string::npos);
        CHECK(artifact.ptx.find("mul.rn.f16x2") != std::string::npos);
        CHECK(artifact.ptx.find("fma.rn.f16x2") != std::string::npos);

        options.target = Samurai::Target::SPIRV;
        REQUIRE(Samurai::Compile(kPackedKernel, {}, options, artifact) == Result::SUCCESS);
        CHECK(HasSpirvCapability(artifact.spirv, spv::CapFloat16));
        CHECK(HasSpirvCapability(artifact.spirv, spv::CapRoundingModeRTE));
        CHECK_FALSE(HasSpirvCapability(artifact.spirv, spv::CapStorageBuffer16BitAccess));
        CHECK_FALSE(HasSpirvCapability(artifact.spirv, spv::CapDenormPreserve));
        CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFAdd) == 1);
        CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFSub) == 1);
        CHECK(CountSpirvOpcode(artifact.spirv, spv::OpFMul) == 1);
        CHECK(CountSpirvDecoration(artifact.spirv, spv::DecNoContraction) == (optimize ? 3 : 5));
        CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Fma) == 1);

        options.target = Samurai::Target::MSL;
        REQUIRE(Samurai::Compile(kPackedKernel, {}, options, artifact) == Result::SUCCESS);
        CHECK(artifact.msl.find("as_type<half2>") != std::string::npos);
        CHECK(artifact.msl.find("as_type<uint32_t>") != std::string::npos);
        CHECK(artifact.msl.find("fma(") != std::string::npos);
    }

    constexpr const char* kPackedOnlyKernel = R"samurai(
(kernel packed_square
  (workgroup 32 1 1)
  (params (input (Buf U32)) (output (MutBuf U32)))
  (let ((a (load input gid.x)))
    (store output gid.x (f16x2-mul a a))))
)samurai";
    Samurai compiler;
    Samurai::Options options;
    options.target = Samurai::Target::SPIRV;
    Samurai::Artifact portable;
    Samurai::Artifact preserved;
    REQUIRE(compiler.compile(kPackedOnlyKernel, {}, options, portable) == Result::SUCCESS);
    CHECK(CountSpirvOpcode(portable.spirv, spv::OpFConvert) == 0);
    CHECK(HasSpirvCapability(portable.spirv, spv::CapFloat16));
    CHECK(HasSpirvCapability(portable.spirv, spv::CapRoundingModeRTE));
    CHECK_FALSE(HasSpirvCapability(portable.spirv, spv::CapDenormPreserve));
    options.preserveFloat16Denorms = true;
    REQUIRE(compiler.compile(kPackedOnlyKernel, {}, options, preserved) == Result::SUCCESS);
    CHECK(HasSpirvCapability(preserved.spirv, spv::CapDenormPreserve));
    CHECK(CountSpirvOpcode(preserved.spirv, spv::OpExecutionMode) ==
          CountSpirvOpcode(portable.spirv, spv::OpExecutionMode) + 1);
    CHECK(preserved.hash != portable.hash);
    CHECK(compiler.cacheStats().entries == 2);
    REQUIRE(compiler.compile(kF16SharedAndCopyKernel, {}, options, preserved) == Result::SUCCESS);
    CHECK(HasSpirvCapability(preserved.spirv, spv::CapDenormPreserve));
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

namespace {

bool HasPtxLine(const std::string& ptx, const std::string& prefix, const std::string& needle) {
    U64 start = 0;
    while (start < ptx.size()) {
        const std::size_t end = ptx.find('\n', start);
        const std::string line = end == std::string::npos ? ptx.substr(start)
                                                          : ptx.substr(start, end - start);
        if (line.starts_with(prefix) && line.find(needle) != std::string::npos) {
            return true;
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    return false;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
void CheckConstDivModCuda() {
    RequireGpuDevice<DeviceType::CUDA>();

    constexpr U64 kLaneCount = 32;
    constexpr U64 kDivideOutputStride = 4;
    constexpr U64 kRemainderOutputStride = 2;

    constexpr const char* kDivideKernel = R"samurai(
(kernel divide
  (workgroup 32 1 1)
  (spec (D U64))
  (params (x (Buf U64)) (out (MutBuf U64)))
  (let ((i gid.x) (v (load x i)) (j (* 4u64 i)) (w (cast U32 v)))
    (store out j (/ v D))
    (store out (+ j 1u64) (% v D))
    (store out (+ j 2u64) (cast U64 (/ w (cast U32 D))))
    (store out (+ j 3u64) (cast U64 (% w (cast U32 D))))))
)samurai";
    constexpr const char* kRemainderKernel = R"samurai(
(kernel remainder_only
  (workgroup 32 1 1)
  (spec (D U64))
  (params (x (Buf U64)) (out (MutBuf U64)))
  (let ((i gid.x) (v (load x i)) (j (* 2u64 i)) (w (cast U32 v)))
    (store out j (% v D))
    (store out (+ j 1u64) (cast U64 (% w (cast U32 D))))))
)samurai";

    const U64 maxU64 = std::numeric_limits<U64>::max();
    const U32 maxU32 = std::numeric_limits<U32>::max();
    const std::vector<U64> divisors = {
        1, 2, 3, 5, 6, 7, 14, 31, 137,
        0x80000001ULL, 0xE0000000E0000000ULL, 0xE0000000E0000001ULL, 0xFFFFFFFBULL,
        (U64{1} << 63) + 1, (U64{1} << 63) + 3, maxU64,
    };

    for (const U64 divisor : divisors) {
        CAPTURE(divisor);
        const U32 smallDivisor = static_cast<U32>(divisor);
        const U64 multiple = maxU64 - maxU64 % divisor;
        const U32 smallMultiple = maxU32 - maxU32 % smallDivisor;
        std::vector<U64> inputs = {
            0, 1, divisor - 1, divisor, divisor + 1, multiple - 1, multiple, maxU64 - 1, maxU64,
            0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF, 0x100000000ULL,
            static_cast<U64>(smallDivisor - 1), static_cast<U64>(smallDivisor), static_cast<U64>(smallDivisor + 1),
            static_cast<U64>(smallMultiple - 1), static_cast<U64>(smallMultiple),
            (U64{1} << 63) - 1, U64{1} << 63, (U64{1} << 63) + 1,
        };
        inputs.resize(kLaneCount);

        Tensor inputTensor;
        Tensor divideOutput;
        Tensor remainderOutput;
        const Buffer::Config shared{.residency = Residency::Shared};
        REQUIRE(inputTensor.create(DeviceType::CUDA, DataType::U64, {kLaneCount}, shared) == Result::SUCCESS);
        REQUIRE(divideOutput.create(DeviceType::CUDA,
                                    DataType::U64,
                                    {kLaneCount * kDivideOutputStride},
                                    shared) == Result::SUCCESS);
        REQUIRE(remainderOutput.create(DeviceType::CUDA,
                                       DataType::U64,
                                       {kLaneCount * kRemainderOutputStride},
                                       shared) == Result::SUCCESS);
        Tensor inputHost(DeviceType::CPU, inputTensor);
        Tensor divideHost(DeviceType::CPU, divideOutput);
        Tensor remainderHost(DeviceType::CPU, remainderOutput);
        std::copy(inputs.begin(), inputs.end(), inputHost.data<U64>());

        NativeCudaRuntimeContext runtime;
        const Samurai::SpecMap specs{{"D", divisor}};
        REQUIRE(runtime.createKernelFromSamurai("divide", kDivideKernel, specs) == Result::SUCCESS);
        REQUIRE(runtime.createKernelFromSamurai("remainder_only", kRemainderKernel, specs) == Result::SUCCESS);

        auto inputData = inputTensor.buffer().data();
        auto divideData = divideOutput.buffer().data();
        auto remainderData = remainderOutput.buffer().data();
        void* divideArgs[] = {&inputData, &divideData};
        void* remainderArgs[] = {&inputData, &remainderData};
        const Extent3D<U64> blockSize = {kLaneCount, 1, 1};
        REQUIRE(runtime.scheduleKernel("divide", nullptr, {1, 1, 1}, blockSize, divideArgs) == Result::SUCCESS);
        REQUIRE(runtime.scheduleKernel("remainder_only", nullptr, {1, 1, 1}, blockSize, remainderArgs) == Result::SUCCESS);
        REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

        for (U64 index = 0; index < inputs.size(); ++index) {
            CAPTURE(index);
            const U64 dividend = inputs[index];
            const U32 smallDividend = static_cast<U32>(dividend);
            const U64* actualDivide = divideHost.data<U64>() + kDivideOutputStride * index;
            const U64* actualRemainder = remainderHost.data<U64>() + kRemainderOutputStride * index;
            REQUIRE(actualDivide[0] == dividend / divisor);
            REQUIRE(actualDivide[1] == dividend % divisor);
            REQUIRE(actualDivide[2] == smallDividend / smallDivisor);
            REQUIRE(actualDivide[3] == smallDividend % smallDivisor);
            REQUIRE(actualRemainder[0] == dividend % divisor);
            REQUIRE(actualRemainder[1] == smallDividend % smallDivisor);
        }

        REQUIRE(runtime.destroyKernel("remainder_only") == Result::SUCCESS);
        REQUIRE(runtime.destroyKernel("divide") == Result::SUCCESS);
    }
}
#else
void CheckConstDivModCuda() {
    SKIP("CUDA backend unavailable in this build.");
}
#endif

}  // namespace

TEST_CASE("Samurai optimizes only eligible unsigned PTX divisions", "[core][samurai][ptx]") {
    constexpr const char* kQuotientsKernel = R"samurai(
(kernel quotients
  (workgroup 32 1 1)
  (params (a (Buf U32)) (b (Buf U64)) (q (MutBuf U32)) (r (MutBuf U64)))
  (let ((i gid.x) (x (load a i)) (y (load b i)))
    (store q i (/ x 7u32))
    (store r i (% y 3u64))))
)samurai";
    Samurai compiler;
    Samurai::Options options;
    options.target = Samurai::Target::PTX;
    Samurai::Artifact artifact;
    REQUIRE(compiler.compile(kQuotientsKernel, {}, options, artifact) == Result::SUCCESS);
    REQUIRE(artifact.ptx.find("mul.hi.u32") != std::string::npos);
    REQUIRE(artifact.ptx.find("sub.u32 %tu1,") != std::string::npos);
    REQUIRE(artifact.ptx.find("shr.u32 %tu1, %tu1, 1;") != std::string::npos);
    REQUIRE(artifact.ptx.find("add.u32 %tu0, %tu0, %tu1;") != std::string::npos);
    REQUIRE(artifact.ptx.find("mul.hi.u64") != std::string::npos);
    REQUIRE(artifact.ptx.find("sub.u64 %td1,") == std::string::npos);
    REQUIRE(HasPtxLine(artifact.ptx, "    mad.lo.u64 ", ", %td0, 18446744073709551613, "));
    REQUIRE(artifact.ptx.find("div.u32") == std::string::npos);
    REQUIRE(artifact.ptx.find("rem.u64") == std::string::npos);

    options.optimize = false;
    REQUIRE(compiler.compile(kQuotientsKernel, {}, options, artifact) == Result::SUCCESS);
    REQUIRE(artifact.ptx.find("mul.hi.u32") == std::string::npos);
    REQUIRE(artifact.ptx.find("mul.hi.u64") == std::string::npos);
    REQUIRE_FALSE(HasPtxLine(artifact.ptx, "    mad.lo.u64 ", ", %td0, 18446744073709551613, "));
    REQUIRE(artifact.ptx.find("div.u32") != std::string::npos);
    REQUIRE(artifact.ptx.find("rem.u64") != std::string::npos);

    SECTION("U32 standalone remainder and U64 correction path emit expected PTX") {
        constexpr const char* kSwappedKernel = R"samurai(
(kernel swapped_quotients
  (workgroup 32 1 1)
  (params (a (Buf U32)) (b (Buf U64)) (r32 (MutBuf U32)) (q64 (MutBuf U64)))
  (let ((i gid.x) (x (load a i)) (y (load b i)))
    (store r32 i (% x 3u32))
    (store q64 i (/ y 7u64))))
)samurai";
        Samurai::Options ptxOptions;
        ptxOptions.target = Samurai::Target::PTX;
        Samurai::Artifact ptxArtifact;
        REQUIRE(compiler.compile(kSwappedKernel, {}, ptxOptions, ptxArtifact) == Result::SUCCESS);
        REQUIRE(ptxArtifact.ptx.find("mul.hi.u32") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("sub.u32 %tu1,") == std::string::npos);
        REQUIRE(HasPtxLine(ptxArtifact.ptx, "    mad.lo.u32 ", ", %tu0, 4294967293, "));
        REQUIRE(ptxArtifact.ptx.find("mul.hi.u64") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("sub.u64 %td1,") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("shr.u64 %td1, %td1, 1;") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("add.u64 %td0, %td0, %td1;") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("rem.u32") == std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("div.u64") == std::string::npos);
    }

    SECTION("Powers of two, zero, dynamic, signed, narrow unsigned, and float divisions keep existing paths") {
        constexpr const char* kPow2Kernel = R"samurai(
(kernel pow2_divmod
  (workgroup 32 1 1)
  (params (a (Buf U32)) (b (Buf U64)) (q (MutBuf U32)) (r (MutBuf U64)))
  (let ((i gid.x))
    (store q i (/ (load a i) 8u32))
    (store r i (% (load b i) 16u64))))
)samurai";
        constexpr const char* kZeroKernel = R"samurai(
(kernel zero_divmod
  (workgroup 32 1 1)
  (params (a (Buf U32)) (b (Buf U64)) (q (MutBuf U32)) (r (MutBuf U64)))
  (let ((i gid.x))
    (store q i (/ (load a i) 0u32))
    (store r i (% (load b i) 0u64))))
)samurai";
        constexpr const char* kDynamicKernel = R"samurai(
(kernel dynamic_divmod
  (workgroup 32 1 1)
  (params (a (Buf U32)) (da (Buf U32)) (b (Buf U64)) (db (Buf U64))
          (q (MutBuf U32)) (r (MutBuf U64)))
  (let ((i gid.x))
    (store q i (/ (load a i) (load da i)))
    (store r i (% (load b i) (load db i)))))
)samurai";
        constexpr const char* kOtherTypesKernel = R"samurai(
(kernel other_types_divmod
  (workgroup 32 1 1)
  (params (si (Buf I32)) (sl (Buf I64)) (bu (Buf U8)) (wu (Buf U16))
          (fx (Buf F32)) (fd (Buf F64))
          (oi (MutBuf I32)) (ol (MutBuf I64)) (ob (MutBuf U8)) (ow (MutBuf U16))
          (ofx (MutBuf F32)) (ofd (MutBuf F64)))
  (let ((i gid.x))
    (store oi i (/ (load si i) 7i32))
    (store ol i (% (load sl i) (cast I64 3i32)))
    (store ob i (/ (load bu i) 7u8))
    (store ow i (% (load wu i) (cast U16 3u32)))
    (store ofx i (/ (load fx i) 7.0f))
    (store ofd i (/ (load fd i) 3.0))))
)samurai";
        Samurai::Options ptxOptions;
        ptxOptions.target = Samurai::Target::PTX;
        Samurai::Artifact ptxArtifact;

        REQUIRE(compiler.compile(kPow2Kernel, {}, ptxOptions, ptxArtifact) == Result::SUCCESS);
        REQUIRE(ptxArtifact.ptx.find("mul.hi.") == std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("div.u32") == std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("rem.u64") == std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("shr.u32") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("and.b64") != std::string::npos);

        REQUIRE(compiler.compile(kZeroKernel, {}, ptxOptions, ptxArtifact) == Result::SUCCESS);
        REQUIRE(ptxArtifact.ptx.find("mul.hi.") == std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("div.u32") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("rem.u64") != std::string::npos);

        REQUIRE(compiler.compile(kDynamicKernel, {}, ptxOptions, ptxArtifact) == Result::SUCCESS);
        REQUIRE(ptxArtifact.ptx.find("mul.hi.") == std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("div.u32") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("L_rem64_") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("rem.u64") != std::string::npos);

        REQUIRE(compiler.compile(kOtherTypesKernel, {}, ptxOptions, ptxArtifact) == Result::SUCCESS);
        REQUIRE(ptxArtifact.ptx.find("mul.hi.") == std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("div.s32") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("rem.s64") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("div.u32") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("rem.u32") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("div.rn.f32") != std::string::npos);
        REQUIRE(ptxArtifact.ptx.find("div.rn.f64") != std::string::npos);
    }

    SECTION("SPIR-V and MSL lowering remain unaffected") {
        Samurai::Options spirvOptions;
        spirvOptions.target = Samurai::Target::SPIRV;
        Samurai::Artifact spirvArtifact;
        REQUIRE(compiler.compile(kQuotientsKernel, {}, spirvOptions, spirvArtifact) == Result::SUCCESS);
        REQUIRE(spirvArtifact.spirv.size() > 20);
        REQUIRE(spirvArtifact.spirv[0] == spv::MagicNumber);
        CHECK(CountSpirvOpcode(spirvArtifact.spirv, spv::OpUDiv) == 1);
        CHECK(CountSpirvOpcode(spirvArtifact.spirv, spv::OpUMod) == 2);

        Samurai::Options mslOptions;
        mslOptions.target = Samurai::Target::MSL;
        Samurai::Artifact mslArtifact;
        REQUIRE(compiler.compile(kQuotientsKernel, {}, mslOptions, mslArtifact) == Result::SUCCESS);
        REQUIRE(mslArtifact.msl.find("kernel void _samurai_entry(") != std::string::npos);
        CHECK(mslArtifact.msl.find(" / ") != std::string::npos);
        CHECK(mslArtifact.msl.find(" % ") != std::string::npos);
        CHECK(mslArtifact.msl.find("mulhi(") == std::string::npos);
    }
}

TEST_CASE("Samurai PTX constant division and remainder are exact at unsigned boundaries",
          "[core][samurai][cuda]") {
    CheckConstDivModCuda();
}

namespace {

constexpr const char* kFloorKernel = R"samurai(
(kernel floor_scalar
  (workgroup 64 1 1)
  (spec (N U64) (T Type))
  (params
    (input  (Buf T))
    (output (MutBuf T)))
  (let ((idx gid.x))
    (when (< idx N)
      (store output idx (floor (load input idx))))))
)samurai";

constexpr F32 kFloorShadowBias = 10.0f;

constexpr const char* kFloorShadowKernel = R"samurai(
(fn floor ((x F32)) F32
  (+ x 10.0f))

(kernel floor_shadow
  (workgroup 64 1 1)
  (spec (N U64))
  (params
    (input  (Buf F32))
    (output (MutBuf F32)))
  (let ((idx gid.x))
    (when (< idx N)
      (store output idx (floor (load input idx))))))
)samurai";

struct FloorParityReference {
    std::vector<F32> f32Inputs;
    std::vector<F32> f32Expected;
    U64 f32NormalCount = 0;
    U64 f32IeeeEdgeEnd = 0;

    std::vector<F32> shadowInputs;
    std::vector<F32> shadowExpected;

    std::vector<F64> f64Inputs;
    std::vector<F64> f64Expected;
    U64 f64NormalCount = 0;

    std::vector<F16> f16Inputs;
    std::vector<F32> f16ExpectedF32;
    std::vector<F16> f16Expected;
    U64 f16NormalCount = 0;
    U64 f16SubnormalEnd = 0;
};

FloorParityReference BuildFloorParityReference() {
    FloorParityReference reference;

    const F32 qnanF32 = std::numeric_limits<F32>::quiet_NaN();
    const F32 infF32 = std::numeric_limits<F32>::infinity();
    const F32 denormF32 = std::numeric_limits<F32>::denorm_min();
    reference.f32Inputs = {
        -1.5f, -1.0f, -0.5f, -0.0f, 0.0f, 0.5f, 1.0f, 1.5f,
        -1e-6f, 1e-6f, -4194304.5f, 4194304.5f, -8388608.0f, 8388608.0f,
        -1e20f, 1e20f,
    };
    reference.f32NormalCount = reference.f32Inputs.size();
    reference.f32Inputs.insert(reference.f32Inputs.end(), {infF32, -infF32, qnanF32});
    reference.f32IeeeEdgeEnd = reference.f32Inputs.size();
    reference.f32Inputs.insert(reference.f32Inputs.end(), {-denormF32, denormF32});
    reference.f32Expected.reserve(reference.f32Inputs.size());
    for (const F32 value : reference.f32Inputs) {
        reference.f32Expected.push_back(std::floor(value));
    }

    // Exact dyadic values so (+ x 10.0f) has zero rounding error under any IEEE rounding mode.
    reference.shadowInputs = {-1.5f, -1.0f, -0.5f, -0.0f, 0.0f, 0.5f, 1.0f, 1.5f};
    reference.shadowExpected.reserve(reference.shadowInputs.size());
    for (const F32 value : reference.shadowInputs) {
        reference.shadowExpected.push_back(value + kFloorShadowBias);
    }

    const F64 qnanF64 = std::numeric_limits<F64>::quiet_NaN();
    const F64 infF64 = std::numeric_limits<F64>::infinity();
    const F64 denormF64 = std::numeric_limits<F64>::denorm_min();
    reference.f64Inputs = {
        -1.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1.5,
        -4503599627370495.5, 4503599627370495.5,
        -4503599627370496.0, 4503599627370496.0,
        -1e308, 1e308,
    };
    reference.f64NormalCount = reference.f64Inputs.size();
    reference.f64Inputs.insert(reference.f64Inputs.end(),
                               {-denormF64, denormF64, -1e-310, 1e-310, infF64, -infF64, qnanF64});
    reference.f64Expected.reserve(reference.f64Inputs.size());
    for (const F64 value : reference.f64Inputs) {
        reference.f64Expected.push_back(std::floor(value));
    }

    reference.f16Inputs = {
        F16(-1.5f), F16(-1.0f), F16(-0.5f),
        F16::FromBits(0x8000u), F16::FromBits(0x0000u),
        F16(0.5f), F16(1.0f), F16(1.5f),
        F16::FromBits(0x8400u), F16::FromBits(0x0400u),
        F16::FromBits(0xFBFFu), F16::FromBits(0x7BFFu),
    };
    reference.f16NormalCount = reference.f16Inputs.size();
    reference.f16Inputs.insert(reference.f16Inputs.end(),
                               {F16::FromBits(0x8001u), F16::FromBits(0x0001u)});
    reference.f16SubnormalEnd = reference.f16Inputs.size();
    reference.f16Inputs.insert(reference.f16Inputs.end(),
                               {F16::FromBits(0xFC00u), F16::FromBits(0x7C00u), F16::FromBits(0x7E00u)});
    reference.f16ExpectedF32.reserve(reference.f16Inputs.size());
    reference.f16Expected.reserve(reference.f16Inputs.size());
    for (const F16 value : reference.f16Inputs) {
        const F32 expectedF32 = std::floor(static_cast<F32>(value));
        reference.f16ExpectedF32.push_back(expectedF32);
        reference.f16Expected.push_back(F16(expectedF32));
    }

    return reference;
}

struct FloorParityTestConfig : public Module::Config {
    JST_MODULE_TYPE(test_floor_samurai);
    JST_MODULE_PARAMS();
};

template<DeviceType D>
struct FloorParityRunner : public Module::Impl,
                           public DynamicConfig<FloorParityTestConfig>,
                           public SamuraiRuntimeContext<D>,
                           public Scheduler::Context {
    static constexpr U64 kWorkgroupSize = 64;

    U64 f32Count = 0;
    U64 shadowCount = 0;
    U64 f64Count = 0;
    U64 f16Count = 0;
    bool runF64 = false;
    bool runF16 = false;

    Tensor inputF32;
    Tensor outputF32;
    Tensor inputShadow;
    Tensor outputShadow;
    Tensor inputF64;
    Tensor outputF64;
    Tensor inputF16;
    Tensor outputF16;

    Result define() override {
        return this->defineTaint(Module::Taint::STATELESS);
    }

    Result create() override {
        const Buffer::Config shared{.residency = Residency::Shared};
        JST_CHECK(inputF32.create(D, DataType::F32, {f32Count}, shared));
        JST_CHECK(outputF32.create(D, DataType::F32, {f32Count}, shared));
        JST_CHECK(inputShadow.create(D, DataType::F32, {shadowCount}, shared));
        JST_CHECK(outputShadow.create(D, DataType::F32, {shadowCount}, shared));
        if (runF64) {
            JST_CHECK(inputF64.create(D, DataType::F64, {f64Count}, shared));
            JST_CHECK(outputF64.create(D, DataType::F64, {f64Count}, shared));
        }
        if (runF16) {
            JST_CHECK(inputF16.create(D, DataType::F16, {f16Count}, shared));
            JST_CHECK(outputF16.create(D, DataType::F16, {f16Count}, shared));
        }

        return Result::SUCCESS;
    }

    Result computeInitialize() override {
        JST_CHECK(this->createKernel("floor_f32", kFloorKernel, {{"N", f32Count}, {"T", DataType::F32}}));
        JST_CHECK(this->createKernel("floor_shadow", kFloorShadowKernel, {{"N", shadowCount}}));
        if (runF64) {
            JST_CHECK(this->createKernel("floor_f64", kFloorKernel, {{"N", f64Count}, {"T", DataType::F64}}));
        }
        if (runF16) {
            JST_CHECK(this->createKernel("floor_f16", kFloorKernel, {{"N", f16Count}, {"T", DataType::F16}}));
        }

        return Result::SUCCESS;
    }

    void computePlan(Samurai::Plan& plan) const override {
        plan.dispatch("floor_f32",
                      {(f32Count + kWorkgroupSize - 1) / kWorkgroupSize, 1, 1},
                      {&inputF32, &outputF32});
        plan.dispatch("floor_shadow",
                      {(shadowCount + kWorkgroupSize - 1) / kWorkgroupSize, 1, 1},
                      {&inputShadow, &outputShadow});
        if (runF64) {
            plan.dispatch("floor_f64",
                          {(f64Count + kWorkgroupSize - 1) / kWorkgroupSize, 1, 1},
                          {&inputF64, &outputF64});
        }
        if (runF16) {
            plan.dispatch("floor_f16",
                          {(f16Count + kWorkgroupSize - 1) / kWorkgroupSize, 1, 1},
                          {&inputF16, &outputF16});
        }
    }

    Result computeDeinitialize() override {
        JST_CHECK(this->destroyKernel("floor_f32"));
        JST_CHECK(this->destroyKernel("floor_shadow"));
        if (runF64) {
            JST_CHECK(this->destroyKernel("floor_f64"));
        }
        if (runF16) {
            JST_CHECK(this->destroyKernel("floor_f16"));
        }

        return Result::SUCCESS;
    }
};

template<DeviceType D>
void RunFloorParity(const FloorParityReference& reference) {
    if constexpr (Backend::GetBackend<D>::enabled) {
        DYNAMIC_SECTION("Device: " << D << " Runtime: " << RuntimeType::NATIVE << " Provider: samurai") {
            RequireGpuDevice<D>();

            auto impl = std::make_shared<FloorParityRunner<D>>();
            if (!impl->supportsInt64()) {
                SKIP("Device does not support required 64-bit integer indexing.");
            }

            constexpr bool kStrictIeeeEdges = (D != DeviceType::Vulkan);
            constexpr bool kPreserveF32Denorms = (D == DeviceType::CUDA);
            bool preserveHalfDenorms = (D == DeviceType::CUDA);
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
            if constexpr (D == DeviceType::Vulkan) {
                preserveHalfDenorms = Backend::State<DeviceType::Vulkan>()->supportsShaderDenormPreserveFloat16();
            }
#endif

            impl->f32Count = kPreserveF32Denorms ? reference.f32Inputs.size()
                                                 : (kStrictIeeeEdges ? reference.f32IeeeEdgeEnd : reference.f32NormalCount);
            impl->shadowCount = reference.shadowInputs.size();
            impl->f64Count = kStrictIeeeEdges ? reference.f64Inputs.size() : reference.f64NormalCount;
            impl->f16Count = kStrictIeeeEdges ? reference.f16Inputs.size()
                                              : (preserveHalfDenorms ? reference.f16SubnormalEnd : reference.f16NormalCount);
            impl->runF64 = impl->supportsFloat64();
            impl->runF16 = impl->supportsFloat16();

            // The module owns the runner. Its context and staged config point back to it.
            const std::shared_ptr<FloorParityRunner<D>> borrowed(std::shared_ptr<void>{}, impl.get());
            auto context = std::make_shared<Module::Context>(
                std::static_pointer_cast<Runtime::Context>(borrowed),
                std::static_pointer_cast<Scheduler::Context>(borrowed),
                nullptr,
                nullptr);
            auto staged = std::static_pointer_cast<Module::Config>(borrowed);
            auto candidate = std::static_pointer_cast<Module::Config>(impl->candidate());
            auto module = std::make_shared<Module>(D, RuntimeType::NATIVE, "samurai", impl, context, staged, candidate);
            Parser::Map config;
            REQUIRE(module->create("floor_test", config, {}) == Result::SUCCESS);

            Tensor hostF32Input(DeviceType::CPU, DataType::F32, {impl->f32Count});
            for (U64 i = 0; i < impl->f32Count; ++i) {
                hostF32Input.at<F32>(i) = reference.f32Inputs[i];
            }
            REQUIRE(impl->inputF32.copyFrom(hostF32Input) == Result::SUCCESS);

            Tensor hostShadowInput(DeviceType::CPU, DataType::F32, {impl->shadowCount});
            for (U64 i = 0; i < impl->shadowCount; ++i) {
                hostShadowInput.at<F32>(i) = reference.shadowInputs[i];
            }
            REQUIRE(impl->inputShadow.copyFrom(hostShadowInput) == Result::SUCCESS);

            if (impl->runF64) {
                Tensor hostF64Input(DeviceType::CPU, DataType::F64, {impl->f64Count});
                for (U64 i = 0; i < impl->f64Count; ++i) {
                    hostF64Input.at<F64>(i) = reference.f64Inputs[i];
                }
                REQUIRE(impl->inputF64.copyFrom(hostF64Input) == Result::SUCCESS);
            }
            if (impl->runF16) {
                Tensor hostF16Input(DeviceType::CPU, DataType::F16, {impl->f16Count});
                for (U64 i = 0; i < impl->f16Count; ++i) {
                    hostF16Input.at<F16>(i) = reference.f16Inputs[i];
                }
                REQUIRE(impl->inputF16.copyFrom(hostF16Input) == Result::SUCCESS);
            }

            Runtime runtime("floor_runtime", D, RuntimeType::NATIVE);
            REQUIRE(runtime.create({{"floor_test", module}}) == Result::SUCCESS);
            std::unordered_set<std::string> skipped;
            std::unordered_set<std::string> stalled;
            std::unordered_set<std::string> failed;
            REQUIRE(runtime.compute({"floor_test"}, skipped, stalled, failed) == Result::SUCCESS);
            REQUIRE(failed.empty());

            Tensor outputF32Host(DeviceType::CPU, impl->outputF32);
            for (U64 i = 0; i < impl->f32Count; ++i) {
                CAPTURE(i, reference.f32Inputs[i]);
                const F32 expected = reference.f32Expected[i];
                const F32 actual = outputF32Host.at<F32>(i);
                if (std::isnan(expected)) {
                    REQUIRE(std::isnan(actual));
                } else {
                    REQUIRE(actual == expected);
                    if (kStrictIeeeEdges && expected == 0.0f) {
                        REQUIRE(std::signbit(actual) == std::signbit(expected));
                    }
                }
            }

            Tensor outputShadowHost(DeviceType::CPU, impl->outputShadow);
            for (U64 i = 0; i < impl->shadowCount; ++i) {
                CAPTURE(i, reference.shadowInputs[i]);
                REQUIRE(outputShadowHost.at<F32>(i) == reference.shadowExpected[i]);
            }

            if (impl->runF64) {
                Tensor outputF64Host(DeviceType::CPU, impl->outputF64);
                for (U64 i = 0; i < impl->f64Count; ++i) {
                    CAPTURE(i, reference.f64Inputs[i]);
                    const F64 expected = reference.f64Expected[i];
                    const F64 actual = outputF64Host.at<F64>(i);
                    if (std::isnan(expected)) {
                        REQUIRE(std::isnan(actual));
                    } else {
                        REQUIRE(actual == expected);
                        if (kStrictIeeeEdges && expected == 0.0) {
                            REQUIRE(std::signbit(actual) == std::signbit(expected));
                        }
                    }
                }
            }

            if (impl->runF16) {
                Tensor outputF16Host(DeviceType::CPU, impl->outputF16);
                for (U64 i = 0; i < impl->f16Count; ++i) {
                    if (i >= reference.f16NormalCount && i < reference.f16SubnormalEnd && !preserveHalfDenorms) {
                        continue;
                    }
                    CAPTURE(i, reference.f16Inputs[i].bits);
                    const F32 expectedF32 = reference.f16ExpectedF32[i];
                    const F16 actual = outputF16Host.at<F16>(i);
                    if (std::isnan(expectedF32)) {
                        REQUIRE(std::isnan(static_cast<F32>(actual)));
                    } else if (kStrictIeeeEdges) {
                        REQUIRE(actual.bits == reference.f16Expected[i].bits);
                    } else {
                        REQUIRE(static_cast<F32>(actual) == expectedF32);
                    }
                }
            }

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

}  // namespace

TEST_CASE("Samurai lowers floor across PTX, SPIR-V, and MSL and allows user function shadowing",
          "[core][samurai][compiler][floor]") {
    constexpr U64 kFloorElementCount = 64;
    constexpr const char* kFloorAllTypesKernel = R"samurai(
(fn require_f16 ((x F16)) F16 x)

(kernel floor_all_types
  (workgroup 64 1 1)
  (params
    (inH  (Buf F16))
    (inF  (Buf F32))
    (inD  (Buf F64))
    (outH (MutBuf F16))
    (outF (MutBuf F32))
    (outD (MutBuf F64)))
  (let ((i gid.x))
    (store outH i (require_f16 (floor (load inH i))))
    (store outF i (floor (load inF i)))
    (store outD i (floor (load inD i)))))
)samurai";

    constexpr const char* kFloorShadowMultiArgKernel = R"samurai(
(fn floor ((x F32) (y F32)) F32
  (+ x y))

(kernel floor_shadow_two
  (workgroup 64 1 1)
  (params (inA (Buf F32)) (inB (Buf F32)) (out (MutBuf F32)))
  (store out gid.x (floor (load inA gid.x) (load inB gid.x))))
)samurai";

    constexpr const char* kFloorShadowIntKernel = R"samurai(
(fn floor ((x I32)) I32
  (+ x 1i32))

(kernel floor_shadow_int
  (workgroup 64 1 1)
  (params (input (Buf I32)) (output (MutBuf I32)))
  (store output gid.x (floor (load input gid.x))))
)samurai";

    constexpr const char* kFloorShadowForwardKernel = R"samurai(
(fn helper ((x F32)) F32
  (floor x))

(fn floor ((x F32)) F32
  (* x 2.0f))

(kernel floor_shadow_forward
  (workgroup 64 1 1)
  (params (input (Buf F32)) (output (MutBuf F32)))
  (store output gid.x (helper (load input gid.x))))
)samurai";

    for (const auto target : {Samurai::Target::PTX, Samurai::Target::SPIRV, Samurai::Target::MSL}) {
        for (const bool optimize : {false, true}) {
            CAPTURE(target, optimize);
            Samurai::Options options;
            options.target = target;
            options.optimize = optimize;
            options.useCache = false;
            Samurai::Artifact artifact;

            REQUIRE(Samurai::Compile(kFloorAllTypesKernel, {}, options, artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                CHECK(artifact.ptx.find("cvt.f32.f16") != std::string::npos);
                CHECK(CountOccurrences(artifact.ptx, "cvt.rmi.f32.f32", artifact.ptx.size()) == 2);
                CHECK(artifact.ptx.find("cvt.rn.f16.f32") != std::string::npos);
                CHECK(CountOccurrences(artifact.ptx, "cvt.rmi.f64.f64", artifact.ptx.size()) == 1);
            } else if (target == Samurai::Target::SPIRV) {
                CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Floor) == 3);
                CHECK(HasSpirvCapability(artifact.spirv, spv::CapFloat16));
                CHECK(HasSpirvCapability(artifact.spirv, spv::CapFloat64));
                CHECK(HasSpirvCapability(artifact.spirv, spv::CapRoundingModeRTE));
            } else {
                CHECK(CountOccurrences(artifact.msl, "= floor(", artifact.msl.size()) == 2);
                CHECK(CountOccurrences(artifact.msl, "= samurai_f64_floor(", artifact.msl.size()) == 1);
                CHECK(artifact.msl.find("inline uint64_t samurai_f64_floor(uint64_t a)") != std::string::npos);
            }

            REQUIRE(Samurai::Compile(kFloorKernel,
                                     {{"N", kFloorElementCount}, {"T", DataType::F32}},
                                     options,
                                     artifact) == Result::SUCCESS);
            if (target == Samurai::Target::PTX) {
                CHECK(artifact.ptx.find("cvt.rmi.f32.f32") != std::string::npos);
                CHECK(artifact.ptx.find("cvt.rmi.f64.f64") == std::string::npos);
            } else if (target == Samurai::Target::SPIRV) {
                CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Floor) == 1);
                CHECK_FALSE(HasSpirvCapability(artifact.spirv, spv::CapFloat16));
                CHECK_FALSE(HasSpirvCapability(artifact.spirv, spv::CapFloat64));
            } else {
                CHECK(artifact.msl.find("= floor(") != std::string::npos);
                CHECK(artifact.msl.find("samurai_f64_floor") == std::string::npos);
            }

            for (const auto* shadowKernel : {kFloorShadowKernel, kFloorShadowMultiArgKernel,
                                             kFloorShadowIntKernel, kFloorShadowForwardKernel}) {
                CAPTURE(shadowKernel);
                const Samurai::SpecMap specs = (shadowKernel == kFloorShadowKernel)
                    ? Samurai::SpecMap{{"N", kFloorElementCount}}
                    : Samurai::SpecMap{};
                REQUIRE(Samurai::Compile(shadowKernel, specs, options, artifact) == Result::SUCCESS);
                if (target == Samurai::Target::PTX) {
                    CHECK(artifact.ptx.find("cvt.rmi") == std::string::npos);
                } else if (target == Samurai::Target::SPIRV) {
                    CHECK(CountSpirvGlslExtInst(artifact.spirv, spv::GLSL_Floor) == 0);
                } else {
                    CHECK(artifact.msl.find("= floor(") == std::string::npos);
                    CHECK(artifact.msl.find("= samurai_f64_floor(") == std::string::npos);
                }
            }
        }
    }
}

TEST_CASE("Samurai executes floor across GPU backends and honors user function shadowing",
          "[core][samurai][floor][parity]") {
    if constexpr (!Backend::GetBackend<DeviceType::CUDA>::enabled &&
                  !Backend::GetBackend<DeviceType::Vulkan>::enabled &&
                  !Backend::GetBackend<DeviceType::Metal>::enabled) {
        SKIP("No Samurai GPU backend is enabled in this build.");
    }
    const FloorParityReference reference = BuildFloorParityReference();
    RunFloorParity<DeviceType::CUDA>(reference);
    RunFloorParity<DeviceType::Vulkan>(reference);
    RunFloorParity<DeviceType::Metal>(reference);
}
