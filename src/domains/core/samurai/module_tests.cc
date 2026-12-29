#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "jetstream/backend/base.hh"
#include "jetstream/detail/module_impl.hh"
#include "jetstream/domains/core/samurai/block.hh"
#include "jetstream/domains/core/samurai/module.hh"
#include "jetstream/memory/axis.hh"
#include "jetstream/module.hh"
#include "jetstream/platform.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/runtime_context_samurai.hh"
#include "jetstream/testing.hh"

using namespace Jetstream;

namespace {

constexpr U64 kElementCount = 64;
constexpr U64 kSubgroupSize = 32;

bool SupportsWideIndexing(const DeviceType device) {
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    if (device == DeviceType::Vulkan) {
        return Backend::State<DeviceType::Vulkan>()->supportsShaderInt64();
    }
#endif
    return true;
}

bool SupportsHalfArithmetic(const DeviceType device, const DataType storage) {
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
    if (device == DeviceType::CUDA) {
        constexpr U32 kMinSmVersion = 53;
        const auto arch = Backend::State<DeviceType::CUDA>()->getComputeCapability();
        U32 version = 0;
        const auto [end, error] = std::from_chars(arch.data(), arch.data() + arch.size(), version);
        return error == std::errc() && end == arch.data() + arch.size() && version >= kMinSmVersion;
    }
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    if (device == DeviceType::Vulkan) {
        const auto& state = Backend::State<DeviceType::Vulkan>();
        return state->supportsShaderInt64() && state->supportsShaderFloat16() &&
               state->supportsShaderRoundingModeRTEFloat16() &&
               (storage != DataType::F16 || state->supportsStorageBuffer16BitAccess());
    }
#endif
    return device == DeviceType::Metal;
}

U32 PackHalf(const F32 lo, const F32 hi) {
    constexpr U32 kLaneBits = 16;
    return F16(lo).bits | (static_cast<U32>(F16(hi).bits) << kLaneBits);
}

bool SupportsSubgroupArithmetic(const DeviceType device) {
    if (device != DeviceType::Vulkan) {
        return true;
    }
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    const auto& state = Backend::State<DeviceType::Vulkan>();
    VkPhysicalDeviceSubgroupProperties subgroupProps{};
    subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(state->getPhysicalDevice(), &props2);

    constexpr VkSubgroupFeatureFlags kRequiredOps = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                                    VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    return state->supportsShaderInt64() &&
           subgroupProps.subgroupSize == kSubgroupSize &&
           (subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
           (subgroupProps.supportedOperations & kRequiredOps) == kRequiredOps;
#else
    return false;
#endif
}

bool IsDeviceAvailable(const DeviceType device) {
    try {
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
        if (device == DeviceType::CUDA) {
            return Backend::State<DeviceType::CUDA>()->isAvailable();
        }
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
        if (device == DeviceType::Vulkan) {
            return Backend::State<DeviceType::Vulkan>()->isAvailable();
        }
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
        if (device == DeviceType::Metal) {
            return Backend::State<DeviceType::Metal>()->isAvailable();
        }
#endif
    } catch (...) {
        return false;
    }

    return false;
}

auto ListUsableSamuraiModules() {
    auto available = Registry::ListAvailableModules("samurai");
    const auto hasRegistration = [&](const DeviceType device) {
        for (const auto& impl : available) {
            if (impl.device == device && impl.runtime == RuntimeType::NATIVE && impl.provider == "samurai") {
                return true;
            }
        }
        return false;
    };
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
    REQUIRE(hasRegistration(DeviceType::CUDA));
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    REQUIRE(hasRegistration(DeviceType::Vulkan));
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
    REQUIRE(hasRegistration(DeviceType::Metal));
#endif
    decltype(available) usable;
    for (const auto& impl : available) {
        if (IsDeviceAvailable(impl.device)) {
            usable.push_back(impl);
        }
    }
    return usable;
}

class SamuraiSourceFiles {
 public:
    SamuraiSourceFiles() {
        static std::atomic<U64> sequence{0};
        const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
        root = std::filesystem::temp_directory_path() /
               ("jetstream-samurai-source-" + std::to_string(timestamp) + "-" +
                std::to_string(sequence.fetch_add(1)));
        if (!std::filesystem::create_directory(root)) {
            throw std::runtime_error("Can't create Samurai source test directory");
        }
    }

    ~SamuraiSourceFiles() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }

    void write(const std::string& name, const std::string& contents) const {
        std::ofstream stream(root / Platform::PathFromUtf8(name), std::ios::binary);
        stream << contents;
        REQUIRE(stream.good());
    }

    std::string path(const std::string& name) const {
        return Platform::PathToUtf8(root / Platform::PathFromUtf8(name));
    }

 private:
    std::filesystem::path root;
};

struct RecordingPlan final : public Jetstream::Samurai::Plan {
    std::vector<Extent3D<U64>> grids;

    void barrier() override {}

 private:
    void append(const std::string&, const Extent3D<U64>& grid, Bindings, const void*, U32) override {
        grids.push_back(grid);
    }
};

template<DeviceType D>
std::vector<Extent3D<U64>> PlannedGrids(const Module& module) {
    const auto* context = module.getImpl<SamuraiRuntimeContext<D>>();
    REQUIRE(context != nullptr);
    RecordingPlan plan;
    context->computePlan(plan);
    return plan.grids;
}

std::vector<Extent3D<U64>> PlannedGrids(const Module& module) {
#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
    if (module.device() == DeviceType::CUDA) {
        return PlannedGrids<DeviceType::CUDA>(module);
    }
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    if (module.device() == DeviceType::Vulkan) {
        return PlannedGrids<DeviceType::Vulkan>(module);
    }
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
    if (module.device() == DeviceType::Metal) {
        return PlannedGrids<DeviceType::Metal>(module);
    }
#endif
    return {};
}

constexpr const char* kCountThreadsKernel = R"samurai(
(kernel count_threads
  (workgroup 16 1 1)
  (params (marks (MutBuf U32)) (threads (MutBuf U32)))
  (when (< gid.x 64u64)
    (store marks gid.x 1u32))
  (atomic-add threads 0u64 1u32))
)samurai";

Modules::Samurai MakeCountThreadsConfig(const U64 workItemCount) {
    Modules::Samurai config;
    config.code = kCountThreadsKernel;
    config.inputCount = 0;
    config.outputCount = 2;
    config.outputTensorSpecs = {{.shape = "[64]", .dtype = "U32"},
                                {.shape = "[1]", .dtype = "U32"}};
    config.workItemCount = workItemCount;
    return config;
}

}  // namespace

TEST_CASE("Samurai - Default Pass-Through F32", "[modules][samurai][f32]") {
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);

            Modules::Samurai config;
            config.outputTensorSpecs = {{.shape = "[64]", .dtype = "F32"}};
            ctx.setConfig(config);

            Tensor input = ctx.createTensor<F32>({kElementCount});
            for (U64 i = 0; i < kElementCount; ++i) {
                input.at<F32>(i) = static_cast<F32>(i) * 1.5f - 10.0f;
            }
            ctx.setInput("input0", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("output0");
            REQUIRE(output.shape() == Shape{kElementCount});
            REQUIRE(output.dtype() == DataType::F32);
            for (U64 i = 0; i < kElementCount; ++i) {
                CHECK(output.at<F32>(i) == Catch::Approx(input.at<F32>(i)));
            }
        }
    }
}

TEST_CASE("Samurai - Three-way boolean truth table", "[modules][samurai][logic]") {
    constexpr const char* kLogicKernel = R"samurai(
(kernel logic
  (workgroup 8 1 1)
  (params (out (MutBuf U32)))
  (let ((a (!= (& gid.x 1) 0))
        (b (!= (& gid.x 2) 0))
        (c (!= (& gid.x 4) 0)))
    (store out gid.x (select (and a b c) 2u32 (select (or a b c) 1u32 0u32)))))
)samurai";
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
            Modules::Samurai config;
            config.code = kLogicKernel;
            config.inputCount = 0;
            config.outputTensorSpecs = {{.shape = "[8]", .dtype = "U32"}};
            ctx.setConfig(config);
            REQUIRE(ctx.run() == Result::SUCCESS);

            constexpr U32 kExpected[] = {0, 1, 1, 1, 1, 1, 1, 2};
            const Tensor& output = ctx.output("output0");
            REQUIRE(output.size() == std::size(kExpected));
            for (U64 i = 0; i < output.size(); ++i) {
                CHECK(output.at<U32>(i) == kExpected[i]);
            }
        }
    }
}

TEST_CASE("Samurai - Multiple Inputs, Helpers, and Specs", "[modules][samurai][f32]") {
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);

            Modules::Samurai config;
            config.inputCount = 2;
            config.outputCount = 1;
            config.outputTensorSpecs = {{.shape = "[64]", .axes = "[S]", .dtype = "F32"}};
            config.code = R"samurai(
(fn linear_mix ((a F32) (b F32)) F32
  (+ (* a 2.0f) b))

(kernel mix_two
  (workgroup 64 1 1)
  (spec (IN0_N U64) (OUT0_N U64))
  (params
    (first  (Buf F32))
    (second (Buf F32))
    (result (MutBuf F32)))
  (let ((idx gid.x))
    (when (and (< idx IN0_N) (< idx OUT0_N))
      (store result idx (linear_mix (load first idx) (load second idx))))))
)samurai";
            ctx.setConfig(config);

            Tensor first = ctx.createTensor<F32>({kElementCount});
            Tensor second = ctx.createTensor<F32>({kElementCount});
            for (U64 i = 0; i < kElementCount; ++i) {
                first.at<F32>(i) = static_cast<F32>(i);
                second.at<F32>(i) = static_cast<F32>(kElementCount - i);
            }
            ctx.setInput("input0", first);
            ctx.setInput("input1", second);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("output0");
            REQUIRE(output.shape() == Shape{kElementCount});
            for (U64 i = 0; i < kElementCount; ++i) {
                const F32 expected = first.at<F32>(i) * 2.0f + second.at<F32>(i);
                CHECK(output.at<F32>(i) == Catch::Approx(expected));
            }
        }
    }
}

TEST_CASE("Samurai - Half arithmetic rounds each result and widens mixed operands", "[modules][samurai][f16]") {
    constexpr const char* kHalfKernel = R"samurai(
(fn scale ((x F16) (gain F16)) F16 (* x gain))
(kernel half_math
  (workgroup 64 1 1)
  (spec (IN0_N U64))
  (params (input (Buf F16)) (output (MutBuf F32)))
  (shared tile (Array F16 64))
  (local values (Array F16 2))
  (when (< gid.x IN0_N)
    (set! (at tile lid.x) (load input gid.x))
    (let ((a (at tile lid.x)) (b (cast F16 0.984375f))
          (x (scale a b)) (y (scale a a))
          (one (cast F16 1.0f))
          (p (- x one)) (q (- y one))
          (base (* gid.x 6u64)))
      (set! (at values 0u64) p)
      (+= (at values 1u64) q)
      (store output base (at values 0u64))
      (store output (+ base 1u64) (at values 1u64))
      (store output (+ base 2u64) (- (* a 0.984375f) 1.0f))
      (store output (+ base 3u64) (/ a b))
      (store output (+ base 4u64) (select (< p q) p q))
      (store output (+ base 5u64) (- (+ a b) a)))))
)samurai";
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            if (!SupportsHalfArithmetic(impl.device, DataType::F16)) {
                SKIP("Device lacks half arithmetic, storage, or the required indexing and rounding features.");
            }
            constexpr U64 kStride = 6;
            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
            Modules::Samurai config;
            config.code = kHalfKernel;
            config.outputTensorSpecs = {{.shape = "[384]", .dtype = "F32"}};
            ctx.setConfig(config);

            Tensor input = ctx.createTensor<F16>({kElementCount});
            for (U64 i = 0; i < kElementCount; ++i) {
                input.at<F16>(i) = F16(1.0f + static_cast<F32>(i) / 64.0f);
            }
            ctx.setInput("input0", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("output0");
            REQUIRE(output.shape() == Shape{kElementCount * kStride});
            REQUIRE(output.dtype() == DataType::F32);
            constexpr F32 kGain = 0.984375f;
            const auto half = [](F32 x) { return static_cast<F32>(F16(x)); };
            for (U64 i = 0; i < kElementCount; ++i) {
                CAPTURE(i);
                const U64 base = i * kStride;
                const F32 a = static_cast<F32>(input.at<F16>(i));
                const F32 p = half(half(a * kGain) - 1.0f);
                const F32 q = half(half(a * a) - 1.0f);
                CHECK(output.at<F32>(base) == p);
                CHECK(output.at<F32>(base + 1) == q);
                CHECK(output.at<F32>(base + 2) == a * kGain - 1.0f);
                CHECK(output.at<F32>(base + 3) == half(a / kGain));
                CHECK(output.at<F32>(base + 4) == (p < q ? p : q));
                CHECK(output.at<F32>(base + 5) == half(half(a + kGain) - a));
            }
        }
    }
}

TEST_CASE("Samurai - Packed half arithmetic and rounding", "[modules][samurai][f16x2]") {
    constexpr const char* kPackedKernel = R"samurai(
(kernel packed_math
  (workgroup 64 1 1)
  (spec (IN0_N U64))
  (params (input (Buf U32)) (output (MutBuf U32)))
  (when (< gid.x IN0_N)
    (let ((a (load input gid.x))
          (b (pack-f16x2 0.984375f -0.5f))
          (c (pack-f16x2 -1.0f 1.5f))
          (product (f16x2-mul a b))
          ((lo hi) (unpack-f16x2 a))
          (base (* gid.x 6u64)))
      (store output base (f16x2-add a b))
      (store output (+ base 1u64) (f16x2-sub a b))
      (store output (+ base 2u64) product)
      (store output (+ base 3u64) (f16x2-add product c))
      (store output (+ base 4u64) (f16x2-mul-add a b c))
      (store output (+ base 5u64) (pack-f16x2 hi lo)))))
)samurai";
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            if (!SupportsHalfArithmetic(impl.device, DataType::U32)) {
                SKIP("Device lacks packed half arithmetic or the required indexing and rounding features.");
            }
            bool preserveDenorms = impl.device == DeviceType::CUDA;
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
            if (impl.device == DeviceType::Vulkan) {
                preserveDenorms = Backend::State<DeviceType::Vulkan>()->supportsShaderDenormPreserveFloat16();
            }
#endif
            constexpr U64 kStride = 6;
            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
            Modules::Samurai config;
            config.code = kPackedKernel;
            config.outputTensorSpecs = {{.shape = "[384]", .dtype = "U32"}};
            ctx.setConfig(config);

            const auto low = [](U64 i) { return 1.0f + static_cast<F32>(i) / 64.0f; };
            const auto high = [preserveDenorms](U64 i) {
                return i == 0 && preserveDenorms ? 0x1p-14f : -2.0f - static_cast<F32>(i) / 8.0f;
            };
            Tensor input = ctx.createTensor<U32>({kElementCount});
            for (U64 i = 0; i < kElementCount; ++i) {
                input.at<U32>(i) = PackHalf(low(i), high(i));
            }
            ctx.setInput("input0", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("output0");
            REQUIRE(output.shape() == Shape{kElementCount * kStride});
            REQUIRE(output.dtype() == DataType::U32);
            for (U64 i = 0; i < kElementCount; ++i) {
                CAPTURE(i);
                const U64 base = i * kStride;
                const F32 x = low(i);
                const F32 y = high(i);
                const F32 px = x * 0.984375f;
                const F32 py = y * -0.5f;
                const U32 separate = PackHalf(static_cast<F32>(F16(px)) - 1.0f, static_cast<F32>(F16(py)) + 1.5f);
                const U32 fused = PackHalf(px - 1.0f, py + 1.5f);
                CHECK(output.at<U32>(base) == PackHalf(x + 0.984375f, y - 0.5f));
                CHECK(output.at<U32>(base + 1) == PackHalf(x - 0.984375f, y + 0.5f));
                CHECK(output.at<U32>(base + 2) == PackHalf(px, py));
                CHECK(output.at<U32>(base + 3) == separate);
                const U32 result = output.at<U32>(base + 4);
                if (impl.device == DeviceType::Vulkan) {
                    CHECK((result == fused || result == separate));
                } else {
                    CHECK(result == fused);
                }
                CHECK(output.at<U32>(base + 5) == PackHalf(y, x));
            }
        }
    }
}

TEST_CASE("Samurai - Multiply-add rounding with a reused product", "[modules][samurai][f32][mul-add]") {
    constexpr const char* kRoundingKernel = R"samurai(
(kernel rounding
  (workgroup 64 1 1)
  (params (x (Buf F32)) (product (MutBuf F32)) (reused (MutBuf F32)) (single (MutBuf F32)))
  (let ((a (load x gid.x))
        (b (- 2.0f a))
        (p (* a b)))
    (store product gid.x p)
    (store reused gid.x (+ p -1.0f))
    (store single gid.x (+ 1.0f (* (- a) b)))))
)samurai";
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
            if (impl.device == DeviceType::Vulkan && !Backend::State<DeviceType::Vulkan>()->supportsShaderInt64()) {
                SKIP("The rounding kernel uses gid.x, which requires shaderInt64 on Vulkan.");
            }
#endif
            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
            Modules::Samurai config;
            config.code = kRoundingKernel;
            config.outputCount = 3;
            config.outputTensorSpecs = {{.shape = "[64]", .dtype = "F32"},
                                        {.shape = "[64]", .dtype = "F32"},
                                        {.shape = "[64]", .dtype = "F32"}};
            ctx.setConfig(config);

            constexpr F32 kEpsilon = std::numeric_limits<F32>::epsilon();
            constexpr F32 kFusedResidual = kEpsilon * kEpsilon;
            Tensor input = ctx.createTensor<F32>({kElementCount});
            for (U64 i = 0; i < kElementCount; ++i) {
                input.at<F32>(i) = 1.0f + kEpsilon;
            }
            ctx.setInput("input0", input);
            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& product = ctx.output("output0");
            const Tensor& reused = ctx.output("output1");
            const Tensor& single = ctx.output("output2");
            REQUIRE(product.shape() == Shape{kElementCount});
            REQUIRE(reused.shape() == Shape{kElementCount});
            REQUIRE(single.shape() == Shape{kElementCount});
            for (U64 i = 0; i < kElementCount; ++i) {
                CHECK(product.at<F32>(i) == 1.0f);
                if (impl.device == DeviceType::CUDA || impl.device == DeviceType::Vulkan) {
                    CHECK(reused.at<F32>(i) == 0.0f);
                }
                const F32 residual = single.at<F32>(i);
                if (impl.device == DeviceType::CUDA) {
                    CHECK(residual == kFusedResidual);
                } else {
                    CHECK((residual == 0.0f || residual == kFusedResidual));
                }
            }
        }
    }
}

TEST_CASE("Samurai - Generator Kernel With Zero Inputs and File Source", "[modules][samurai][file]") {
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    SamuraiSourceFiles files;
    files.write("ramp_\xCE\xB1.samurai", R"samurai(
(kernel ramp
  (workgroup 64 1 1)
  (spec (OUT0_N U64))
  (params
    (output (MutBuf F32)))
  (let ((idx gid.x))
    (when (< idx OUT0_N)
      (store output idx (+ (cast F32 idx) 1.0f)))))
)samurai");

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);

            Modules::Samurai config;
            config.source = "file";
            config.file = files.path("ramp_\xCE\xB1.samurai");
            config.inputCount = 0;
            config.outputCount = 1;
            config.outputTensorSpecs = {{.shape = "[64]", .dtype = "F32"}};
            ctx.setConfig(config);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("output0");
            REQUIRE(output.shape() == Shape{kElementCount});
            for (U64 i = 0; i < kElementCount; ++i) {
                CHECK(output.at<F32>(i) == Catch::Approx(static_cast<F32>(i + 1)));
            }
        }
    }
}

std::vector<std::string> ExtractSamuraiDocKernels() {
    const std::string description = Blocks::Samurai().description();
    const std::string openFence = "```samurai\n";
    const std::string closeFence = "\n```";
    std::vector<std::string> kernels;
    std::size_t pos = 0;
    while ((pos = description.find(openFence, pos)) != std::string::npos) {
        pos += openFence.size();
        const std::size_t end = description.find(closeFence, pos);
        REQUIRE(end != std::string::npos);
        kernels.push_back(description.substr(pos, end - pos));
        pos = end + closeFence.size();
    }
    return kernels;
}

TEST_CASE("Samurai - Documentation Reference Kernels Compile and Run", "[modules][samurai][docs]") {
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    const auto docKernels = ExtractSamuraiDocKernels();
    constexpr U64 kDocKernelCount = 9;
    REQUIRE(docKernels.size() == kDocKernelCount);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            SECTION("scale") {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[64]", .dtype = "F32"}};
                config.code = docKernels[0];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<F32>({kElementCount});
                for (U64 i = 0; i < kElementCount; ++i) {
                    input.at<F32>(i) = static_cast<F32>(i + 1);
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                CHECK(ctx.output("output0").at<F32>(0) == Catch::Approx(2.0f));
                CHECK(ctx.output("output0").at<F32>(63) == Catch::Approx(128.0f));
            }

            SECTION("gain_or_mag with complex input") {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[32]", .dtype = "F32"}};
                config.code = docKernels[1];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<CF32>({kElementCount});
                for (U64 i = 0; i < kElementCount; ++i) {
                    input.at<CF32>(i) = CF32{3.0f, 4.0f};
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                CHECK(ctx.output("output0").at<F32>(0) == Catch::Approx(5.0f));
                CHECK(ctx.output("output0").at<F32>(31) == Catch::Approx(5.0f));
            }

            SECTION("gain_or_mag with real input") {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[32]", .dtype = "F32"}};
                config.code = docKernels[1];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<F32>({kElementCount});
                for (U64 i = 0; i < kElementCount; ++i) {
                    input.at<F32>(i) = -7.5f;
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                CHECK(ctx.output("output0").at<F32>(0) == Catch::Approx(7.5f));
                CHECK(ctx.output("output0").at<F32>(31) == Catch::Approx(7.5f));
            }

            SECTION("complex_rotate") {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[64]", .dtype = "CF32"}};
                config.code = docKernels[2];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<CF32>({kElementCount});
                for (U64 i = 0; i < kElementCount; ++i) {
                    input.at<CF32>(i) = CF32{1.0f, 0.0f};
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                CHECK(ctx.output("output0").at<CF32>(0).real() == Catch::Approx(1.0f));
                CHECK(ctx.output("output0").at<CF32>(0).imag() == Catch::Approx(0.0f));
                CHECK(ctx.output("output0").at<CF32>(10).real() == Catch::Approx(std::cos(0.1f)).margin(1e-4f));
                CHECK(ctx.output("output0").at<CF32>(10).imag() == Catch::Approx(std::sin(0.1f)).margin(1e-4f));
            }

            SECTION("moving_sum") {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[64]", .dtype = "F32"}};
                config.code = docKernels[3];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<F32>({kElementCount});
                for (U64 i = 0; i < kElementCount; ++i) {
                    input.at<F32>(i) = 0.2f;
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                CHECK(ctx.output("output0").at<F32>(0) == Catch::Approx(0.8f));
            }

            SECTION("block_reverse") {
                constexpr U64 kInputCount = 300;
                constexpr U64 kOutputCount = 270;
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[270]", .dtype = "F32"}};
                config.code = docKernels[4];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<F32>({kInputCount});
                for (U64 i = 0; i < kInputCount; ++i) {
                    input.at<F32>(i) = static_cast<F32>(i);
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                REQUIRE(ctx.output("output0").shape() == Shape{kOutputCount});
                CHECK(ctx.output("output0").at<F32>(0) == Catch::Approx(255.0f));
                CHECK(ctx.output("output0").at<F32>(255) == Catch::Approx(0.0f));
                CHECK(ctx.output("output0").at<F32>(256) == Catch::Approx(269.0f));
                CHECK(ctx.output("output0").at<F32>(269) == Catch::Approx(256.0f));
            }

            SECTION("subgroup_offsets") {
                if (!SupportsSubgroupArithmetic(impl.device)) {
                    SKIP("The subgroup example requires shaderInt64 and arithmetic on 32-lane compute subgroups.");
                }

                constexpr U64 kCount = kSubgroupSize + kSubgroupSize / 2;
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputCount = 2;
                config.outputTensorSpecs = {{.shape = "[48]", .dtype = "U32"},
                                            {.shape = "[48]", .dtype = "U32"}};
                config.code = docKernels[5];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<U32>({kCount});
                for (U64 i = 0; i < kCount; ++i) {
                    input.at<U32>(i) = static_cast<U32>(i + 1);
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                const Tensor& offsets = ctx.output("output0");
                const Tensor& totals = ctx.output("output1");
                REQUIRE(offsets.shape() == Shape{kCount});
                REQUIRE(totals.shape() == Shape{kCount});
                U32 total = 0;
                for (U64 i = 0; i < kCount; ++i) {
                    if (i % kSubgroupSize == 0) {
                        total = 0;
                    }
                    CHECK(offsets.at<U32>(i) == total);
                    total += input.at<U32>(i);
                    CHECK(totals.at<U32>(i) == total);
                }
            }

            SECTION("packed_gain") {
                if (!SupportsHalfArithmetic(impl.device, DataType::U32)) {
                    SKIP("The packed gain example requires packed half arithmetic and 64-bit indexing.");
                }

                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[64]", .dtype = "CF32"}};
                config.code = docKernels[6];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<U32>({kElementCount});
                for (U64 i = 0; i < kElementCount; ++i) {
                    input.at<U32>(i) = PackHalf(static_cast<F32>(i), static_cast<F32>(i + 1));
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                const Tensor& output = ctx.output("output0");
                REQUIRE(output.shape() == Shape{kElementCount});
                REQUIRE(output.dtype() == DataType::CF32);
                for (U64 i = 0; i < kElementCount; ++i) {
                    CHECK(output.at<CF32>(i) == CF32(2.0f * i, -0.5f * (i + 1)));
                }
            }

            SECTION("pair_energy") {
                if (!SupportsHalfArithmetic(impl.device, DataType::F16)) {
                    SKIP("The pair energy example requires half arithmetic, storage, and 64-bit indexing.");
                }

                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[64]", .dtype = "F32"}};
                config.code = docKernels[7];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<F16>({2 * kElementCount});
                for (U64 i = 0; i < input.size(); ++i) {
                    input.at<F16>(i) = F16(static_cast<F32>(i) / 64.0f);
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                const Tensor& output = ctx.output("output0");
                REQUIRE(output.shape() == Shape{kElementCount});
                REQUIRE(output.dtype() == DataType::F32);
                for (U64 i = 0; i < kElementCount; ++i) {
                    const F32 x = static_cast<F32>(input.at<F16>(2 * i));
                    const F32 y = static_cast<F32>(input.at<F16>(2 * i + 1));
                    CHECK(output.at<F32>(i) == static_cast<F32>(F16(x * x)) + static_cast<F32>(F16(y * y)));
                }
            }

            SECTION("histogram") {
                if (!SupportsWideIndexing(impl.device)) {
                    SKIP("The kernel uses 64-bit indexing, which the device lacks.");
                }

                constexpr U64 kBinCount = 8;
                constexpr U64 kInputCount = 1000;
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[8]", .dtype = "U32"}};
                config.workItemCount = kInputCount;
                config.code = docKernels[8];
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<U32>({kInputCount});
                std::vector<U32> expected(kBinCount);
                for (U64 i = 0; i < kInputCount; ++i) {
                    input.at<U32>(i) = static_cast<U32>(i * i);
                    ++expected[(i * i) % kBinCount];
                }
                ctx.setInput("input0", input);

                REQUIRE(ctx.start() == Result::SUCCESS);
                for (U32 cycle = 1; cycle <= 2; ++cycle) {
                    CAPTURE(cycle);
                    REQUIRE(ctx.compute() == Result::SUCCESS);
                    const Tensor& bins = ctx.output("output0");
                    REQUIRE(bins.shape() == Shape{kBinCount});
                    for (U64 i = 0; i < kBinCount; ++i) {
                        CHECK(bins.at<U32>(i) == cycle * expected[i]);
                    }
                }
                REQUIRE(ctx.stop() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("Samurai - Validation Rejects Bad Config and Mismatched Kernel Params", "[modules][samurai][validation]") {
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    SamuraiSourceFiles files;
    files.write("copy.samurai", Modules::Samurai{}.code);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.source = "invalid";
                config.file = files.path("copy.samurai");
                config.outputTensorSpecs = {{.shape = "[8]", .dtype = "F32"}};
                ctx.setConfig(config);
                Tensor input = ctx.createTensor<F32>({8});
                ctx.setInput("input0", input);
                CHECK(ctx.run() == Result::ERROR);
            }

            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[8]", .dtype = "F32"}};
                ctx.setConfig(config);
                Tensor input = ctx.createTensor<F32>({8});
                ctx.setInput("input0", input);
                ctx.setInput("input1", input);
                CHECK(ctx.run() == Result::ERROR);
            }

            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.code = "   ";
                config.outputTensorSpecs = {{.shape = "[8]", .dtype = "F32"}};
                ctx.setConfig(config);
                Tensor input = ctx.createTensor<F32>({8});
                ctx.setInput("input0", input);
                CHECK(ctx.run() == Result::ERROR);
            }

            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[8]", .dtype = "F32"}};
                config.code = R"samurai(
(kernel bad_scalar
  (workgroup 64 1 1)
  (params
    (input  (Buf F32))
    (output (MutBuf F32))
    (gain   F32))
  (when (< gid.x 8u64)
    (store output gid.x (* (load input gid.x) gain))))
)samurai";
                ctx.setConfig(config);
                Tensor input = ctx.createTensor<F32>({8});
                ctx.setInput("input0", input);
                CHECK(ctx.start() == Result::ERROR);
            }

            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[8]", .dtype = "CF32"}};
                config.code = R"samurai(
(kernel wrong_type
  (workgroup 64 1 1)
  (params
    (input  (Buf F32))
    (output (MutBuf F32)))
  (when (< gid.x 8u64)
    (store output gid.x (load input gid.x))))
)samurai";
                ctx.setConfig(config);
                Tensor input = ctx.createTensor<F32>({8});
                ctx.setInput("input0", input);
                CHECK(ctx.start() == Result::ERROR);
            }

            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[8,]", .dtype = "F32"}};
                ctx.setConfig(config);
                Tensor input = ctx.createTensor<F32>({8});
                ctx.setInput("input0", input);
                CHECK(ctx.run() == Result::ERROR);
            }

            {
                Tensor full;
                REQUIRE(full.create(impl.device, DataType::F32, {16}) == Result::SUCCESS);
                Tensor sliced = full.clone();
                REQUIRE(sliced.slice({Token(4, 12)}) == Result::SUCCESS);
                REQUIRE(sliced.contiguous());
                REQUIRE(sliced.offset() == 4);

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("samurai", impl.device, impl.runtime, impl.provider, module) == Result::SUCCESS);
                auto config = std::make_shared<Modules::Samurai>();
                config->outputTensorSpecs = {{.shape = "[8]", .dtype = "F32"}};
                TensorMap inputs;
                inputs["input0"].requested("src", "out");
                inputs["input0"].tensor = sliced;
                CHECK(module->create("samurai_offset", *config, inputs) == Result::ERROR);
                CHECK(module->state() == Module::State::ERRORED);
            }
        }
    }
}

TEST_CASE("Samurai - Work Items Set the Launched Thread Count", "[modules][samurai][work-items]") {
    struct LaunchCase {
        U64 workItemCount;
        U32 threadCount;
    };
    constexpr LaunchCase kLaunchCases[] = {
        {0, 64}, {1, 16}, {16, 16}, {17, 32}, {64, 64}, {1000, 1008},
    };

    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            if (!SupportsWideIndexing(impl.device)) {
                SKIP("The kernel uses 64-bit indexing, which the device lacks.");
            }

            for (const auto& [workItemCount, threadCount] : kLaunchCases) {
                CAPTURE(workItemCount);
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                ctx.setConfig(MakeCountThreadsConfig(workItemCount));
                REQUIRE(ctx.run() == Result::SUCCESS);

                CHECK(ctx.output("output1").at<U32>(0) == threadCount);
                const Tensor& marks = ctx.output("output0");
                REQUIRE(marks.shape() == Shape{kElementCount});
                for (U64 i = 0; i < kElementCount; ++i) {
                    CHECK(marks.at<U32>(i) == (i < threadCount ? 1 : 0));
                }
            }
        }
    }
}

TEST_CASE("Samurai - Work Items Reduce Many Inputs Into One Output", "[modules][samurai][work-items]") {
    constexpr U64 kInputCount = 1000;
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            if (!SupportsWideIndexing(impl.device)) {
                SKIP("The kernel uses 64-bit indexing, which the device lacks.");
            }

            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
            Modules::Samurai config;
            config.outputTensorSpecs = {{.shape = "[1]", .dtype = "U32"}};
            config.workItemCount = kInputCount;
            config.code = R"samurai(
(kernel sum
  (workgroup 64 1 1)
  (spec (IN0_N U64))
  (params (input (Buf U32)) (total (MutBuf U32)))
  (when (< gid.x IN0_N)
    (atomic-add total 0u64 (load input gid.x))))
)samurai";
            ctx.setConfig(config);

            Tensor input = ctx.createTensor<U32>({kInputCount});
            for (U64 i = 0; i < kInputCount; ++i) {
                input.at<U32>(i) = static_cast<U32>(i + 1);
            }
            ctx.setInput("input0", input);

            REQUIRE(ctx.run() == Result::SUCCESS);
            CHECK(ctx.output("output0").at<U32>(0) == kInputCount * (kInputCount + 1) / 2);
        }
    }
}

TEST_CASE("Samurai - Work Items Write Several Outputs per Thread", "[modules][samurai][work-items]") {
    constexpr U64 kInputCount = 24;
    constexpr U64 kRecordCount = 16;
    constexpr U64 kRecordSize = 4;
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            if (!SupportsWideIndexing(impl.device)) {
                SKIP("The kernel uses 64-bit indexing, which the device lacks.");
            }

            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
            Modules::Samurai config;
            config.outputCount = 2;
            config.outputTensorSpecs = {{.shape = "[16, 4]", .dtype = "U32"},
                                        {.shape = "[1]", .dtype = "U32"}};
            config.workItemCount = kRecordCount;
            config.code = R"samurai(
(kernel records
  (workgroup 8 1 1)
  (params (input (Buf U32)) (output (MutBuf U32)) (threads (MutBuf U32)))
  (atomic-add threads 0u64 1u32)
  (when (< gid.x 16u64)
    (let ((seed (load input gid.x)) (base (* gid.x 4u64)))
      (for (field 0u32 4u32)
        (store output (+ base (cast U64 field)) (+ seed field))))))
)samurai";
            ctx.setConfig(config);

            Tensor input = ctx.createTensor<U32>({kInputCount});
            for (U64 i = 0; i < kInputCount; ++i) {
                input.at<U32>(i) = static_cast<U32>(100 * (i + 1));
            }
            ctx.setInput("input0", input);

            REQUIRE(ctx.run() == Result::SUCCESS);
            CHECK(ctx.output("output1").at<U32>(0) == kRecordCount);
            const Tensor& output = ctx.output("output0");
            REQUIRE(output.shape() == Shape{kRecordCount, kRecordSize});
            for (U64 i = 0; i < kRecordCount; ++i) {
                for (U64 field = 0; field < kRecordSize; ++field) {
                    CHECK(output.at<U32>(i, field) == 100 * (i + 1) + field);
                }
            }
        }
    }
}

TEST_CASE("Samurai - Work Items Recreate on Change and Respect the Device Limit",
          "[modules][samurai][work-items][validation]") {
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            if (!SupportsWideIndexing(impl.device)) {
                SKIP("The kernel uses 64-bit indexing, which the device lacks.");
            }

            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
            ctx.setConfig(MakeCountThreadsConfig(0));
            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            CHECK(ctx.output("output1").at<U32>(0) == kElementCount);

            CHECK(ctx.reconfigure(MakeCountThreadsConfig(0)) == Result::SUCCESS);
            CHECK(ctx.reconfigure(MakeCountThreadsConfig(128)) == Result::RECREATE);
            REQUIRE(ctx.stop() == Result::SUCCESS);
            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            CHECK(ctx.output("output1").at<U32>(0) == 128);
            REQUIRE(ctx.stop() == Result::SUCCESS);

            ctx.setConfig(MakeCountThreadsConfig(std::numeric_limits<U64>::max()));
            CHECK(ctx.start() == Result::ERROR);

            constexpr U64 kThreadLimit = U64{1} << 32;
            ctx.setConfig(MakeCountThreadsConfig(kThreadLimit + 1));
            CHECK(ctx.start() == Result::ERROR);
        }
    }
}

TEST_CASE("Samurai - Work Items Need a One-Dimensional Workgroup", "[modules][samurai][work-items][validation]") {
    constexpr U32 kDefaultThreadCount = 128;
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            if (!SupportsWideIndexing(impl.device)) {
                SKIP("The kernel uses 64-bit indexing, which the device lacks.");
            }

            TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
            Modules::Samurai config;
            config.inputCount = 0;
            config.outputTensorSpecs = {{.shape = "[64]", .dtype = "U32"}};
            config.code = R"samurai(
(kernel plane
  (workgroup 16 2 1)
  (params (threads (MutBuf U32)))
  (atomic-add threads 0u64 1u32))
)samurai";
            ctx.setConfig(config);
            REQUIRE(ctx.run() == Result::SUCCESS);
            CHECK(ctx.output("output0").at<U32>(0) == kDefaultThreadCount);

            config.workItemCount = 16;
            ctx.setConfig(config);
            CHECK(ctx.start() == Result::ERROR);
        }
    }
}

TEST_CASE("Samurai - Work Items Default to the First Input Without Outputs", "[modules][samurai][work-items]") {
    struct GridCase {
        U64 workItemCount;
        U64 groupCount;
    };
    constexpr GridCase kGridCases[] = {{0, 2}, {1, 1}, {1000, 16}};
    constexpr U64 kInputCount = 100;

    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (const auto& [workItemCount, groupCount] : kGridCases) {
                CAPTURE(workItemCount);
                Modules::Samurai config;
                config.outputCount = 0;
                config.workItemCount = workItemCount;
                config.code = "(kernel sink (workgroup 64 1 1) (params (input (Buf U32))))";

                TensorMap inputs;
                inputs["input0"].requested("test", "input0");
                REQUIRE(inputs["input0"].tensor.create(impl.device, DataType::U32, {kInputCount}) == Result::SUCCESS);

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("samurai", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("sink", config, inputs) == Result::SUCCESS);
                Runtime runtime("sink", impl.device, impl.runtime);
                REQUIRE(runtime.create({{"sink", module}}) == Result::SUCCESS);

                const auto grids = PlannedGrids(*module);
                REQUIRE(grids.size() == 1);
                CHECK(grids[0].x == groupCount);
                CHECK(grids[0].y == 1);
                CHECK(grids[0].z == 1);

                REQUIRE(runtime.destroy() == Result::SUCCESS);
                REQUIRE(module->destroy() == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("Samurai - Output Axes Replace Inherited Roles and Clear Incompatible Shapes", "[modules][samurai][axes]") {
    const auto implementations = ListUsableSamuraiModules();
    if (implementations.empty()) {
        SKIP("No Samurai module implementations are available on this host.");
    }

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[4, 8]", .axes = "[S, _]", .dtype = "F32"}};
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<F32>({4, 8});
                REQUIRE(SetSignalAxes(input, {.sample = 1, .batch = 0}) == Result::SUCCESS);
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                const Tensor& output = ctx.output("output0");
                CHECK_FALSE(output.hasAttribute(std::string(BatchAxisAttribute)));
                REQUIRE(output.hasAttribute(std::string(SampleAxisAttribute)));
                CHECK(std::any_cast<Index>(output.attribute(std::string(SampleAxisAttribute))) == 0);
            }

            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[4, 8]", .axes = "[_, _]", .dtype = "F32"}};
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<F32>({4, 8});
                REQUIRE(SetSignalAxes(input, {.sample = 1, .batch = 0}) == Result::SUCCESS);
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                const Tensor& output = ctx.output("output0");
                CHECK_FALSE(output.hasAttribute(std::string(BatchAxisAttribute)));
                CHECK_FALSE(output.hasAttribute(std::string(SampleAxisAttribute)));
            }

            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[32]", .axes = "", .dtype = "F32"}};
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<F32>({4, 8});
                REQUIRE(SetSignalAxes(input, {.sample = 1, .batch = 0}) == Result::SUCCESS);
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                const Tensor& output = ctx.output("output0");
                CHECK_FALSE(output.hasAttribute(std::string(BatchAxisAttribute)));
                CHECK_FALSE(output.hasAttribute(std::string(SampleAxisAttribute)));
            }

            {
                TestContext ctx("samurai", impl.device, impl.runtime, impl.provider);
                Modules::Samurai config;
                config.outputTensorSpecs = {{.shape = "[4, 8]", .axes = "", .dtype = "F32"}};
                ctx.setConfig(config);

                Tensor input = ctx.createTensor<F32>({4, 8});
                REQUIRE(SetSignalAxes(input, {.sample = 1, .batch = 0}) == Result::SUCCESS);
                ctx.setInput("input0", input);

                REQUIRE(ctx.run() == Result::SUCCESS);
                const Tensor& output = ctx.output("output0");
                REQUIRE(output.hasAttribute(std::string(BatchAxisAttribute)));
                REQUIRE(output.hasAttribute(std::string(SampleAxisAttribute)));
                CHECK(std::any_cast<Index>(output.attribute(std::string(BatchAxisAttribute))) == 0);
                CHECK(std::any_cast<Index>(output.attribute(std::string(SampleAxisAttribute))) == 1);
            }
        }
    }
}
