#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include <jetstream/backend/base.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/domains/core/ones_tensor/block.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include "flowgraph_fixture.hh"
#include "samurai/fusion.hh"

using namespace Jetstream;

namespace {

constexpr std::array kTargets{
    std::pair{Samurai::Target::PTX, "PTX"},
    std::pair{Samurai::Target::SPIRV, "SPIR-V"},
    std::pair{Samurai::Target::MSL, "MSL"},
};
constexpr U64 kCount = 129;
constexpr U64 kWidth = 64;
constexpr U64 kGroups = 3;
constexpr U64 kSmallGroups = 2;
constexpr U64 kSmallWidth = 32;
constexpr U32 kSentinel = 1000;
constexpr U32 kWideScalarCount = 16;
constexpr U32 kPackedBytes = sizeof(U64) * (1 + kWideScalarCount);
constexpr U64 kGridCount = 40;
constexpr U64 kChainStageCount = 9;
constexpr U64 kChainPackedBytes = 2 * (kChainStageCount - 1) * sizeof(U64) + sizeof(U32);
constexpr U64 kTransformSize = 8192;
constexpr U64 kLargestMappedTransform = 32768;
constexpr U64 kTransformLaunches = 5;
constexpr U64 kMappedSavings = 3;
constexpr F32 kGain = 0.5f;
constexpr F32 kShiftValue = 3.0f;
constexpr const char* kProduce = R"samurai(
(kernel produce
  (workgroup 64 1 1)
  (params (output (MutBuf U32)) (bias U32))
  (when (< gid.x 129u64)
    (store output gid.x (+ (cast U32 gid.x) bias))))
)samurai";
constexpr const char* kConsume = R"samurai(
(kernel consume
  (workgroup 64 1 1)
  (params (input (Buf U32)) (output (MutBuf U32)) (offset U64) (bias U32))
  (when (< gid.x 129u64)
    (store output gid.x (+ (load input (+ offset gid.x)) bias))))
)samurai";
constexpr const char* kPointwiseStep = R"samurai(
(kernel step
  (workgroup 64 1 1)
  (params (output (MutBuf U32)) (input (Buf U32)))
  (when (< gid.x 129u64)
    (store output gid.x (+ (load input gid.x) 1u32))))
)samurai";
constexpr const char* kLaneConsumer = R"samurai(
(kernel lane
  (workgroup 64 1 1)
  (params (input (Buf U32)) (output (MutBuf U32)))
  (when (< gid.x 129u64)
    (store output gid.x (+ (load input gid.x) (cast U32 lid.x)))))
)samurai";
constexpr const char* kProduceByte = R"samurai(
(kernel produce_byte
  (workgroup 64 1 1)
  (params (output (MutBuf U8)))
  (store output gid.x 255u8))
)samurai";
constexpr const char* kWidenByteSum = R"samurai(
(kernel widen_byte_sum
  (workgroup 64 1 1)
  (params (input (Buf U8)) (output (MutBuf U32)))
  (store output gid.x (cast U32 (+ (load input gid.x) 1u8))))
)samurai";
constexpr const char* kIndependent = R"samurai(
(kernel independent
  (workgroup 32 1 1)
  (params (output (MutBuf U32)))
  (store output gid.x (cast U32 (+ gid.x wdim.x))))
)samurai";
constexpr const char* kWide = R"samurai(
(kernel wide
  (workgroup 64 1 1)
  (params (output (MutBuf U32))
          (a U64) (b U64) (c U64) (d U64) (e U64) (f U64) (g U64) (h U64)
          (i U64) (j U64) (k U64) (l U64) (m U64) (n U64) (o U64) (p U64))
  (when (< gid.x 129u64)
    (store output gid.x (cast U32 (+ gid.x a p)))))
)samurai";
constexpr const char* kGather = R"samurai(
(kernel gather
  (workgroup 64 1 1)
  (params (input (Buf U32)) (output (MutBuf U32)))
  (when (< gid.x 129u64)
    (store output gid.x (load input (- 128u64 gid.x)))))
)samurai";
constexpr const char* kPartial = R"samurai(
(kernel partial
  (workgroup 64 1 1)
  (params (output (MutBuf U32)))
  (when (< gid.x 129u64)
    (when (== lid.x 0u64)
      (store output gid.x 1u32))))
)samurai";
constexpr const char* kIncrement = R"samurai(
(kernel increment
  (workgroup 64 1 1)
  (params (output (MutBuf U32)))
  (when (< gid.x 129u64)
    (atomic-add output gid.x 1u32)))
)samurai";
constexpr const char* kComplexMap = R"samurai(
(kernel map_complex
  (workgroup 64 1 1)
  (spec (N U64) (LANE Bool))
  (params (output (MutBuf CF32)))
  (when (< gid.x N)
    (when-const (== LANE 0)
      (store output gid.x (cf32 (cast F32 gid.x) 1.0f)))
    (when-const (== LANE 1)
      (store output gid.x (cf32 (cast F32 lid.x) 1.0f)))))
)samurai";
constexpr const char* kReadPass = R"samurai(
(kernel read_pass
  (workgroup 32 1 1)
  (spec (HALF U64))
  (params (input (Buf CF32)) (output (MutBuf CF32)) (offset U64))
  (let ((i (- (- HALF 1u64) gid.x))
        (a (load input (+ offset i)))
        (b (load input (+ offset i HALF))))
    (barrier)
    (store output gid.x (+ a b))
    (store output (+ gid.x HALF) (- a b))))
)samurai";
constexpr const char* kWritePass = R"samurai(
(kernel write_pass
  (workgroup 32 1 1)
  (spec (HALF U64))
  (params (input (Buf CF32)) (output (MutBuf CF32)))
  (let ((i (* gid.x 2u64))
        (a (load input gid.x))
        (b (load input (+ gid.x HALF))))
    (barrier)
    (store output i (+ a b))
    (store output (+ i 1u64) (- a b))))
)samurai";
constexpr const char* kRepeatedRead = R"samurai(
(kernel repeated_read
  (workgroup 32 1 1)
  (params (input (Buf CF32)) (output (MutBuf CF32)))
  (let ((a (load input gid.x))
        (b (load input (- 63u64 gid.x))))
    (barrier)
    (store output gid.x (+ a b))))
)samurai";
constexpr const char* kRepeatedWrite = R"samurai(
(kernel repeated_write
  (workgroup 32 1 1)
  (params (input (Buf CF32)) (output (MutBuf CF32)))
  (let ((a (load input gid.x)))
    (barrier)
    (store output gid.x a)
    (store output (- 63u64 gid.x) a)))
)samurai";
constexpr const char* kProject = R"samurai(
(kernel project
  (workgroup 64 1 1)
  (spec (N U64))
  (params (input (Buf CF32)) (output (MutBuf F32)) (gain F32))
  (when (< gid.x N)
    (let ((v (load input gid.x)))
      (store output gid.x (* v.re gain)))))
)samurai";
constexpr const char* kShift = R"samurai(
(kernel shift
  (workgroup 64 1 1)
  (spec (N U64))
  (params (input (Buf F32)) (output (MutBuf F32)) (offset U64) (shift F32))
  (when (< gid.x N)
    (store output gid.x (+ (load input (+ offset gid.x)) shift))))
)samurai";

std::shared_ptr<const detail::samurai::Kernel> CompileProgram(const Samurai::Options& options,
                                                              const char* source,
                                                              const Samurai::SpecMap& specs = {}) {
    Samurai::Artifact artifact;
    REQUIRE(Samurai::Compile(source, specs, options, artifact) == Result::SUCCESS);
    auto program = detail::samurai::Kernel::FromArtifact(artifact);
    REQUIRE(program);

    return program;
}

struct FusionConfig : Module::Config {
    JST_MODULE_TYPE(test_fusion);
    JST_MODULE_PARAMS();
};

template<DeviceType D>
struct FusionStage : Module::Impl, DynamicConfig<FusionConfig>, SamuraiRuntimeContext<D>, Scheduler::Context {
    using Handle = typename SamuraiRuntimeContext<D>::Handle;
    Tensor input;
    Tensor output;
    Tensor extra;
    Tensor hostOutput;
    Tensor hostExtra;
    U64 offset = 0;
    U32 bias = 0;
    U64 calls = 0;
    U64 submissions = 0;
    U64 groups = kGroups;
    bool independent = false;
    bool wide = false;
    bool copy = false;
    bool boundary = false;
    bool invalid = false;
    Tensor missing;
    Result outcome = Result::SUCCESS;

    Result define() override {
        return this->defineTaint(Module::Taint::STATELESS);
    }

    Result create() override {
        const Buffer::Config shared{.residency = Residency::Shared};
        JST_CHECK(output.create(D, DataType::U32, {kCount + 1}, shared));
        JST_CHECK(extra.create(D, DataType::U32, {kCount + 1}, shared));
        JST_CHECK(hostOutput.create(DeviceType::CPU, output));
        JST_CHECK(hostExtra.create(DeviceType::CPU, extra));
        hostOutput.at<U32>(kCount) = kSentinel;
        for (U64 i = 0; i <= kCount; ++i) {
            hostExtra.at<U32>(i) = kSentinel;
        }

        return Result::SUCCESS;
    }

    Result computeInitialize() override {
        if (input.size()) {
            return this->createKernel("consume", kConsume);
        }
        JST_CHECK(this->createKernel("produce", kProduce));
        JST_CHECK(this->createKernel("increment", kIncrement));
        JST_CHECK(this->createKernel("wide", kWide));

        return this->createKernel("independent", kIndependent);
    }

    void computePlan(Samurai::Plan& plan) const override {
        if (copy || outcome != Result::SUCCESS) {
            return;
        }
        if (input.size()) {
            const struct {
                U64 offset;
                U32 bias;
            } scalars{offset, bias};
            plan.dispatch("consume", {groups, 1, 1}, {&input, &output}, scalars);
            return;
        }
        plan.dispatch("produce", {groups, 1, 1}, {invalid ? &missing : &output}, bias);
        if (boundary) {
            plan.barrier();
        }
        if (wide) {
            std::array<U64, kWideScalarCount> scalars{};
            scalars.front() = bias;
            scalars.back() = groups;
            plan.dispatch("wide", {groups, 1, 1}, {&extra}, scalars);
        }
        if (independent) {
            plan.dispatch("independent", {kSmallGroups, 1, 1}, {&extra});
        }
    }

    Result computeSubmit(const Handle& handle) override {
        ++submissions;
        if (!copy) {
            return outcome;
        }
        JST_CHECK(this->scheduleKernel("produce", handle, {groups, 1, 1}, {&output}, &bias, sizeof(bias)));
        JST_CHECK(this->scheduleKernel("increment", handle, {kGroups, 1, 1}, {&output}));
        JST_CHECK(extra.copyFrom(output, handle));

        return this->scheduleKernel("increment", handle, {kGroups, 1, 1}, {&output});
    }

    void computeCommit() override {
        ++calls;
    }

    Result computeDeinitialize() override {
        if (input.size()) {
            return this->destroyKernel("consume");
        }
        JST_CHECK(this->destroyKernel("independent"));
        JST_CHECK(this->destroyKernel("wide"));
        JST_CHECK(this->destroyKernel("increment"));

        return this->destroyKernel("produce");
    }
};

template<DeviceType D, typename Stage>
std::shared_ptr<Module> MakeStage(const std::shared_ptr<Stage>& stage, const std::string& name) {
    auto context = std::make_shared<Module::Context>(stage, stage, nullptr, nullptr);
    auto module = std::make_shared<Module>(D, RuntimeType::NATIVE, "samurai", stage, context, stage, stage->candidate());
    REQUIRE(module->create(name, Parser::Map{}, {}) == Result::SUCCESS);
    return module;
}

template<DeviceType D>
void RequireDevice() {
    try {
        if (Backend::Initialize<D>({}) != Result::SUCCESS || !Backend::State<D>()->isAvailable()) {
            SKIP("GPU backend unavailable on this host.");
        }
    } catch (Result) {
        SKIP("GPU backend unavailable on this host.");
    }
}

bool FusionEnabled() {
    const auto* option = std::getenv("JETSTREAM_SAMURAI_FUSION");
    return !option || std::string_view(option) != "0";
}

U64 CompletedCalls(const Runtime::Timing& timing, const std::string& name) {
    U64 calls = 0;
    for (const auto& entry : timing.entries) {
        if (std::ranges::find(entry.stages, name, &Runtime::Timing::Stage::module) != entry.stages.end()) {
            calls += entry.calls - entry.skipped;
        }
    }
    return calls;
}

U64 IncludedCalls(const Runtime::Timing& timing, const std::string& name) {
    U64 calls = 0;
    for (const auto& entry : timing.entries) {
        const auto stage = std::ranges::find(entry.stages, name, &Runtime::Timing::Stage::module);
        if (stage != entry.stages.begin() && stage != entry.stages.end()) {
            calls += entry.calls;
        }
    }
    return calls;
}

template<DeviceType D>
void CheckLongChain() {
    if constexpr (Backend::GetBackend<D>::enabled) {
        DYNAMIC_SECTION("Device: " << D << " Runtime: " << RuntimeType::NATIVE << " Provider: samurai") {
            RequireDevice<D>();
            bool supportsFullChain = true;
            if constexpr (D == DeviceType::Vulkan) {
                const auto& state = Backend::State<D>();
                if (!state->supportsShaderInt64()) {
                    SKIP("Vulkan device lacks shaderInt64.");
                }
                const auto& limits = state->getPhysicalDeviceProperties().limits;
                const auto bufferLimit = std::min(limits.maxPerStageDescriptorStorageBuffers,
                                                  limits.maxDescriptorSetStorageBuffers);
                if (bufferLimit < kChainStageCount - 1) {
                    SKIP("Device cannot bind the first eight stages.");
                }
                supportsFullChain = bufferLimit >= kChainStageCount && limits.maxPushConstantsSize >= kChainPackedBytes;
            }

            // One producer and eight consumers: 17 original, 9 retained buffers.
            Runtime::Modules modules;
            std::vector<std::string> names;
            std::array<std::shared_ptr<FusionStage<D>>, kChainStageCount> stages;
            for (U64 i = 0; i < kChainStageCount; ++i) {
                auto& stage = stages[i];
                stage = std::make_shared<FusionStage<D>>();
                stage->bias = 1;
                if (i) {
                    stage->input = stages[i - 1]->output.clone();
                }
                names.push_back("stage" + std::to_string(i));
                modules.emplace(names.back(), MakeStage<D>(stage, names.back()));
            }

            Runtime runtime("chain", D, RuntimeType::NATIVE);
            REQUIRE(runtime.create(modules) == Result::SUCCESS);
            const auto request = runtime.requestTiming();
            const auto run = [&](U64 expected) {
                std::unordered_set<std::string> skipped, stalled, failed;
                const auto before = Samurai::GetFusionStats();
                REQUIRE(runtime.compute(names, skipped, stalled, failed) == Result::SUCCESS);
                const auto after = Samurai::GetFusionStats();
                CHECK(after.launches - before.launches == (FusionEnabled() ? expected : kChainStageCount));
            };
            run(supportsFullChain ? 1 : 2);
            CHECK(IncludedCalls(runtime.timing(), names.back()) == (FusionEnabled() && supportsFullChain ? 1 : 0));
            for (U64 i = 0; i < kChainStageCount; ++i) {
                for (U64 j = 0; j < kCount; ++j) {
                    CHECK(stages[i]->hostOutput.template at<U32>(j) == j + i + 1);
                }
            }

            // Revalidate the last edge even when the full variant is cached.
            stages.back()->offset = 1;
            run(2);
            CHECK(stages.back()->hostOutput.template at<U32>(kCount - 1) == kSentinel + 1);
            stages.back()->offset = 0;
            stages.back()->output = stages.front()->output.clone();
            run(2);
            CHECK(stages.front()->hostOutput.template at<U32>(0) == kChainStageCount);

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            for (auto& [name, module] : modules) {
                REQUIRE(module->destroy() == Result::SUCCESS);
            }
        }
    }
}

template<DeviceType D>
void CheckExecution() {
    if constexpr (Backend::GetBackend<D>::enabled) {
        DYNAMIC_SECTION("Device: " << D << " Runtime: " << RuntimeType::NATIVE << " Provider: samurai") {
            RequireDevice<D>();
            const bool enabled = FusionEnabled();
            auto first = std::make_shared<FusionStage<D>>();
            auto second = std::make_shared<FusionStage<D>>();
            auto producer = MakeStage<D>(first, "producer");
            second->input = first->output.clone();
            auto consumer = MakeStage<D>(second, "consumer");
            auto third = std::make_shared<FusionStage<D>>();
            third->input = second->output.clone();
            auto finalStage = MakeStage<D>(third, "final");
            Runtime runtime("fusion", D, RuntimeType::NATIVE);
            REQUIRE(runtime.create({{"producer", producer},
                                    {"consumer", consumer},
                                    {"final", finalStage}}) == Result::SUCCESS);
            const auto timing = runtime.requestTiming();
            std::unordered_set<std::string> skipped;
            std::unordered_set<std::string> stalled;
            std::unordered_set<std::string> failed;
            for (const U64 offset : {0, 1, 0}) {
                first->bias += 3;
                second->bias += 7;
                second->offset = offset;
                const auto before = Samurai::GetFusionStats();
                REQUIRE(runtime.compute({"producer", "consumer"}, skipped, stalled, failed) == Result::SUCCESS);
                const auto after = Samurai::GetFusionStats();
                const bool fused = enabled && offset == 0;
                CHECK(after.vertical - before.vertical == (fused ? 1 : 0));
                CHECK(after.launches - before.launches == (fused ? 1 : 2));
                for (U64 i = 0; i < kCount; ++i) {
                    CHECK(first->hostOutput.template at<U32>(i) == i + first->bias);
                    const auto value = i + offset == kCount ? kSentinel : i + offset + first->bias;
                    CHECK(second->hostOutput.template at<U32>(i) == value + second->bias);
                }
            }
            CHECK(first->calls == 3);
            CHECK(second->calls == 3);
            CHECK(first->submissions == 0);
            CHECK(second->submissions == 0);
            const auto snapshot = runtime.timing();
            CHECK(CompletedCalls(snapshot, "producer") == 3);
            CHECK(CompletedCalls(snapshot, "consumer") == 3);
            CHECK(IncludedCalls(snapshot, "producer") == 0);
            CHECK(IncludedCalls(snapshot, "consumer") == (enabled ? 2 : 0));
            CHECK(snapshot.calls == (enabled ? 4 : 6));
            REQUIRE(snapshot.waits.contains("fusion"));
            const auto& wait = snapshot.waits.at("fusion");
            CHECK(wait.calls == 3);
            CHECK_FALSE(wait.label.empty());
            CHECK(wait.peakMs <= wait.totalMs);
            F64 work = 0.0;
            for (const auto& entry : snapshot.entries) {
                work += entry.totalMs;
            }
            CHECK(work == snapshot.totalMs);
            CHECK(snapshot.launches == snapshot.calls);
            CHECK(snapshot.savedLaunches == (enabled ? 2 : 0));
            CHECK(snapshot.entries.size() == (enabled ? 3 : 2));
            for (const auto& entry : snapshot.entries) {
                CHECK(entry.calls == (enabled ? (entry.fused() ? 2 : 1) : 3));
                if (entry.fused()) {
                    CHECK(entry.stages == std::vector<Runtime::Timing::Stage>{
                        {"", "producer", "produce", 1}, {"", "consumer", "consume", 1}});
                }
            }

            second->offset = 1;
            third->bias = 2;
            REQUIRE(runtime.compute({"producer", "consumer", "final"}, skipped, stalled, failed) == Result::SUCCESS);
            CHECK(second->calls == 4);
            CHECK(third->calls == 1);
            CHECK(IncludedCalls(runtime.timing(), "final") == (enabled ? 1 : 0));
            for (U64 i = 0; i < kCount; ++i) {
                const auto value = i + 1 == kCount ? kSentinel : i + 1 + first->bias;
                CHECK(third->hostOutput.template at<U32>(i) == value + second->bias + third->bias);
            }

            first->independent = true;
            skipped.insert("consumer");
            const auto before = Samurai::GetFusionStats();
            REQUIRE(runtime.compute({"producer", "consumer"}, skipped, stalled, failed) == Result::SUCCESS);
            const auto after = Samurai::GetFusionStats();
            CHECK(after.horizontal - before.horizontal == (enabled ? 1 : 0));
            CHECK(second->calls == 4);
            for (U64 i = 0; i <= kCount; ++i) {
                const auto value = i < kSmallGroups * kSmallWidth ? i + kSmallWidth : kSentinel;
                CHECK(first->hostExtra.template at<U32>(i) == value);
            }
            first->boundary = true;
            const auto separated = Samurai::GetFusionStats().launches;
            REQUIRE(runtime.compute({"producer"}, skipped, stalled, failed) == Result::SUCCESS);
            CHECK(Samurai::GetFusionStats().launches - separated == 2);
            first->boundary = false;
            first->independent = false;
            first->copy = true;
            first->bias += 1;
            const auto committed = first->calls;
            REQUIRE(runtime.compute({"producer"}, skipped, stalled, failed) == Result::SUCCESS);
            CHECK(first->calls == committed);
            CHECK(first->submissions == 1);
            const auto copied = runtime.timing();
            const auto imperative = std::ranges::find_if(copied.entries, [](const auto& entry) {
                return entry.launches() == 3;
            });
            REQUIRE(imperative != copied.entries.end());
            CHECK_FALSE(imperative->fused());
            CHECK(imperative->stages == std::vector<Runtime::Timing::Stage>{
                {"", "producer", "produce", 1}, {"", "producer", "increment", 2}, {"", "producer", "increment", 3}});
            for (U64 i = 0; i < kCount; ++i) {
                CHECK(first->hostExtra.template at<U32>(i) == i + first->bias + 1);
                CHECK(first->hostOutput.template at<U32>(i) == i + first->bias + 2);
            }

            first->copy = false;
            first->wide = true;
            bool supportsWide = enabled;
            if constexpr (D == DeviceType::Vulkan) {
                const auto& limits = Backend::State<D>()->getPhysicalDeviceProperties().limits;
                supportsWide = enabled && limits.maxPushConstantsSize >= kPackedBytes;
            }
            const auto wideBefore = Samurai::GetFusionStats();
            for (U64 groups = 1; groups <= kGridCount; ++groups) {
                first->groups = groups;
                ++first->bias;
                REQUIRE(runtime.compute({"producer"}, skipped, stalled, failed) == Result::SUCCESS);
                const U64 last = std::min(kCount, groups * kWidth) - 1;
                CHECK(first->hostOutput.template at<U32>(last) == last + first->bias);
                CHECK(first->hostExtra.template at<U32>(last) == last + first->bias + groups);
                CHECK(first->hostExtra.template at<U32>(kCount) == kSentinel);
            }
            const auto wideAfter = Samurai::GetFusionStats();
            CHECK(wideAfter.horizontal - wideBefore.horizontal == (supportsWide ? kGridCount : 0));
            CHECK(wideAfter.launches - wideBefore.launches == (supportsWide ? kGridCount : 2 * kGridCount));

            first->groups = kGroups;
            first->wide = false;
            first->independent = true;
            first->extra = first->output.clone();
            const auto launches = Samurai::GetFusionStats().launches;
            REQUIRE(runtime.compute({"producer"}, skipped, stalled, failed) == Result::SUCCESS);
            CHECK(Samurai::GetFusionStats().launches - launches == 2);
            for (U64 i = 0; i < kCount; ++i) {
                const auto value = i < kSmallGroups * kSmallWidth ? i + kSmallWidth : i + first->bias;
                CHECK(first->hostOutput.template at<U32>(i) == value);
            }

            skipped.clear();
            first->independent = false;
            first->invalid = true;
            second->outcome = Result::SKIP;
            const auto completed = first->calls;
            REQUIRE(runtime.compute({"producer", "consumer"}, skipped, stalled, failed) == Result::ERROR);
            CHECK(failed == std::unordered_set<std::string>{"producer"});
            CHECK(first->calls == completed);
            CHECK(second->submissions == 0);
            CHECK(skipped.empty());

            first->invalid = false;
            second->outcome = Result::ERROR;
            const auto beforeError = runtime.timing();
            REQUIRE(runtime.compute({"producer", "consumer", "final"}, skipped, stalled, failed) == Result::ERROR);
            CHECK(failed == std::unordered_set<std::string>{"consumer"});
            CHECK(first->calls == completed + 1);
            const auto afterError = runtime.timing();
            CHECK(CompletedCalls(afterError, "producer") == CompletedCalls(beforeError, "producer") + 1);
            CHECK(CompletedCalls(afterError, "consumer") == CompletedCalls(beforeError, "consumer"));
            CHECK(second->submissions == 1);
            CHECK(third->calls == 1);

            second->outcome = Result::SKIP;
            REQUIRE(runtime.compute({"producer", "consumer"}, skipped, stalled, failed) == Result::SUCCESS);
            CHECK(first->calls == completed + 2);
            CHECK(second->submissions == 2);
            CHECK(skipped.contains("consumer"));
            CHECK(second->calls == 4);

            skipped.clear();
            second->outcome = Result::YIELD;
            const auto beforeYield = runtime.timing();
            REQUIRE(runtime.compute({"consumer"}, skipped, stalled, failed) == Result::SUCCESS);
            const auto afterYield = runtime.timing();
            CHECK(afterYield.waits.at("fusion").calls == beforeYield.waits.at("fusion").calls + 1);
            CHECK(afterYield.calls == beforeYield.calls);
            CHECK(afterYield.totalMs == beforeYield.totalMs);
            CHECK(stalled.contains("consumer"));
            CHECK(second->calls == 4);
            CHECK(second->submissions == 3);
            stalled.clear();
            second->outcome = Result::SUCCESS;
            second->offset = 0;
            const auto chain = Samurai::GetFusionStats().launches;
            REQUIRE(runtime.compute({"producer", "consumer", "final"}, skipped, stalled, failed) == Result::SUCCESS);
            CHECK(Samurai::GetFusionStats().launches - chain == (enabled ? 1 : 3));
            CHECK(second->calls == 5);
            CHECK(third->calls == 2);
            for (U64 i = 0; i < kCount; ++i) {
                CHECK(third->hostOutput.template at<U32>(i) == i + first->bias + second->bias + third->bias);
            }

            third->outcome = Result::ERROR;
            ++first->bias;
            const auto included = IncludedCalls(runtime.timing(), "consumer");
            REQUIRE(runtime.compute({"producer", "consumer", "final"}, skipped, stalled, failed) == Result::ERROR);
            CHECK(failed == std::unordered_set<std::string>{"final"});
            CHECK(first->calls == completed + 4);
            CHECK(second->calls == 6);
            CHECK(third->calls == 2);
            const auto rejected = runtime.timing();
            CHECK(IncludedCalls(rejected, "consumer") == included + (enabled ? 1 : 0));
            CHECK(CompletedCalls(rejected, "consumer") == CompletedCalls(beforeError, "consumer") + 2);
            CHECK(CompletedCalls(rejected, "final") == 2);
            CHECK(second->hostOutput.template at<U32>(0) == first->bias + second->bias);

            const auto checkDeviceFailure = [&] {
                CAPTURE(third->outcome, third->groups);
                const auto before = runtime.timing();
                const auto calls = first->calls;
                const auto partnerCalls = second->calls;
                const auto finalCalls = third->calls;
                REQUIRE(runtime.compute({"producer", "consumer", "final"}, skipped, stalled, failed) == Result::ERROR);
                CHECK(failed == std::unordered_set<std::string>{"final"});
                const auto failure = runtime.timing();
                for (const auto* name : {"producer", "consumer", "final"}) {
                    CHECK(CompletedCalls(failure, name) == CompletedCalls(before, name));
                }
                CHECK(first->calls == calls);
                CHECK(second->calls == partnerCalls);
                CHECK(third->calls == finalCalls);

                third->outcome = Result::SUCCESS;
                third->groups = kGroups;
                REQUIRE(runtime.compute({"producer", "consumer", "final"}, skipped, stalled, failed) == Result::SUCCESS);
                CHECK(failed.empty());
                const auto recovered = runtime.timing();
                for (const auto* name : {"producer", "consumer", "final"}) {
                    CHECK(CompletedCalls(recovered, name) == CompletedCalls(before, name) + 1);
                }
                CHECK(first->calls == calls + 1);
                CHECK(second->calls == partnerCalls + 1);
                CHECK(third->calls == finalCalls + 1);
            };

            third->outcome = Result::DEVICE_ERROR;
            checkDeviceFailure();
            if constexpr (D == DeviceType::CUDA) {
                third->groups = third->maxGridSize().x + 1;
                checkDeviceFailure();
            }

            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(finalStage->destroy() == Result::SUCCESS);
            REQUIRE(consumer->destroy() == Result::SUCCESS);
            REQUIRE(producer->destroy() == Result::SUCCESS);
        }
    }
}

Tensor Snapshot(const Tensor& source) {
    Tensor staging;
    REQUIRE(staging.create(source.device(),
                           source.dtype(),
                           source.shape(),
                           {.residency = Residency::Shared}) == Result::SUCCESS);
    REQUIRE(staging.copyFrom(source) == Result::SUCCESS);
    Tensor host;
    REQUIRE(host.create(DeviceType::CPU, staging) == Result::SUCCESS);
    REQUIRE(host.data());
    return host;
}

template<DeviceType D>
struct PlannedStage : Module::Impl, DynamicConfig<FusionConfig>, SamuraiRuntimeContext<D>, Scheduler::Context {
    struct Kernel {
        const char* name;
        const char* source;
        Samurai::SpecMap specs;
    };

    std::vector<Kernel> kernels;
    std::function<void(Samurai::Plan&)> describe;
    U64 commits = 0;

    Result computeInitialize() override {
        for (const auto& kernel : kernels) {
            JST_CHECK(this->createKernel(kernel.name, kernel.source, kernel.specs));
        }

        return Result::SUCCESS;
    }

    void computePlan(Samurai::Plan& plan) const override {
        describe(plan);
    }

    void computeCommit() override {
        ++commits;
    }

    Result computeDeinitialize() override {
        for (const auto& kernel : kernels) {
            JST_CHECK(this->destroyKernel(kernel.name));
        }

        return Result::SUCCESS;
    }
};

template<DeviceType D>
void CheckTimingVariants() {
    if constexpr (Backend::GetBackend<D>::enabled) {
        DYNAMIC_SECTION("Device: " << D << " Runtime: " << RuntimeType::NATIVE << " Provider: samurai") {
            RequireDevice<D>();
            constexpr U64 kVariantLimit = 64;
            constexpr U64 kPatternBits = 7;
            constexpr U64 kLaunches = kPatternBits + 1;
            Tensor output;
            REQUIRE(output.create(D, DataType::U32, {kCount}) == Result::SUCCESS);
            U64 pattern = 0;
            auto stage = std::make_shared<PlannedStage<D>>();
            stage->kernels = {{"produce", kProduce}, {"increment", kIncrement}};
            stage->describe = [&](Samurai::Plan& plan) {
                plan.dispatch("produce", {kGroups, 1, 1}, {&output}, U32{0});
                for (U64 bit = 0; bit < kPatternBits; ++bit) {
                    plan.barrier();
                    if (pattern & (U64{1} << bit)) {
                        plan.dispatch("increment", {kGroups, 1, 1}, {&output});
                    } else {
                        plan.dispatch("produce", {kGroups, 1, 1}, {&output}, U32{0});
                    }
                }
            };
            auto module = MakeStage<D>(stage, "variable");
            Runtime runtime("dynamic", D, RuntimeType::NATIVE);
            REQUIRE(runtime.create({{"variable", module}}) == Result::SUCCESS);
            auto request = runtime.requestTiming();
            std::unordered_set<std::string> skipped, stalled, failed;
            for (pattern = 0; pattern <= kVariantLimit; ++pattern) {
                REQUIRE(runtime.compute({"variable"}, skipped, stalled, failed) == Result::SUCCESS);
            }
            pattern = 0;
            REQUIRE(runtime.compute({"variable"}, skipped, stalled, failed) == Result::SUCCESS);
            const auto snapshot = runtime.timing();
            CHECK(snapshot.entries.size() == kVariantLimit);
            CHECK(snapshot.calls == kVariantLimit + 2);
            CHECK(snapshot.launches == snapshot.calls * kLaunches);
            CHECK(snapshot.savedLaunches == 0);
            CHECK(snapshot.unlisted.calls == 1);
            CHECK(snapshot.unlisted.launches == kLaunches);
            CHECK(std::ranges::count_if(snapshot.entries, [](const auto& entry) { return entry.calls == 2; }) == 1);
            request.reset();
            request = runtime.requestTiming();
            CHECK(runtime.timing().unlisted.calls == 0);
            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

template<DeviceType D>
void CheckTransform(U64 size, bool mapped) {
    CAPTURE(size);
    Tensor input, scratch, transformed, projected, shifted, suffix;
    REQUIRE(input.create(D, DataType::CF32, {size}) == Result::SUCCESS);
    REQUIRE(scratch.create(D, DataType::CF32, {size}) == Result::SUCCESS);
    REQUIRE(transformed.create(D, DataType::CF32, {size}) == Result::SUCCESS);
    REQUIRE(projected.create(D, DataType::F32, {size}) == Result::SUCCESS);
    REQUIRE(shifted.create(D, DataType::F32, {size}) == Result::SUCCESS);
    REQUIRE(suffix.create(D, DataType::F32, {size - 1}) == Result::SUCCESS);
    auto slice = projected.clone();
    REQUIRE(slice.slice({Token(U64{1}, size)}) == Result::SUCCESS);
    REQUIRE(slice.offset() == 1);

    using Stage = PlannedStage<D>;
    Runtime::Modules modules;
    const auto add = [&](const std::string& name, std::vector<typename Stage::Kernel> kernels, auto describe) {
        auto stage = std::make_shared<Stage>();
        stage->kernels = std::move(kernels);
        stage->describe = describe;
        modules[name] = MakeStage<D>(stage, name);
        return stage;
    };
    const Extent3D<U64> grid{size / kWidth, 1, 1};
    const Extent3D<U64> passGrid{size / 2 / kSmallWidth, 1, 1};
    const Samurai::SpecMap passSpecs{{"HALF", size / 2}};
    add("map", {{"map_complex", kComplexMap, {{"N", size}, {"LANE", false}}}}, [&](Samurai::Plan& plan) {
        plan.dispatch("map_complex", grid, {&input});
    });
    const auto transform = add("transform",
                               {{"read_pass", kReadPass, passSpecs}, {"write_pass", kWritePass, passSpecs}},
                               [&](Samurai::Plan& plan) {
        plan.dispatch("read_pass", passGrid, {&input, &scratch}, input.offset());
        plan.barrier();
        plan.dispatch("write_pass", passGrid, {&scratch, &transformed});
    });
    add("project", {{"project", kProject, {{"N", size}}}}, [&](Samurai::Plan& plan) {
        plan.dispatch("project", grid, {&transformed, &projected}, kGain);
    });
    struct ShiftScalars {
        U64 offset;
        F32 shift;
    };
    add("shift", {{"shift", kShift, {{"N", size}}}}, [&](Samurai::Plan& plan) {
        plan.dispatch("shift", grid, {&projected, &shifted}, ShiftScalars{projected.offset(), kShiftValue});
    });
    add("suffix", {{"shift", kShift, {{"N", slice.size()}}}}, [&](Samurai::Plan& plan) {
        plan.dispatch("shift", grid, {&slice, &suffix}, ShiftScalars{slice.offset(), kShiftValue});
    });

    Runtime runtime("transform", D, RuntimeType::NATIVE);
    REQUIRE(runtime.create(modules) == Result::SUCCESS);
    auto timing = runtime.requestTiming();
    std::unordered_set<std::string> skipped, stalled, failed;
    const std::vector<std::string> chain{"map", "transform", "project", "shift"};
    const auto before = Samurai::GetFusionStats();
    REQUIRE(runtime.compute(chain, skipped, stalled, failed) == Result::SUCCESS);
    const auto after = Samurai::GetFusionStats();
    const bool enabled = FusionEnabled();
    const U64 saved = enabled ? (mapped ? kMappedSavings : 1) : 0;
    CHECK(after.vertical - before.vertical == saved);
    CHECK(after.launches - before.launches == kTransformLaunches - saved);
    const auto snapshot = runtime.timing();
    CHECK(snapshot.launches == after.launches - before.launches);
    CHECK(snapshot.savedLaunches == saved);
    CHECK(transform->commits == 1);
    const auto checkCalls = [&](const Runtime::Timing& timing) {
        for (const auto& name : chain) {
            CAPTURE(name);
            CHECK(CompletedCalls(timing, name) == (mapped && enabled && name == "transform" ? 2 : 1));
        }
    };
    checkCalls(snapshot);
    if (mapped && enabled) {
        REQUIRE(snapshot.entries.size() == 2);
        CHECK(snapshot.calls == 2);
        for (const auto& entry : snapshot.entries) {
            REQUIRE(entry.fused());
            if (entry.stages.front().module == "map") {
                CHECK(entry.stages == std::vector<Runtime::Timing::Stage>{
                    {"", "map", "map_complex", 1}, {"", "transform", "read_pass", 1}});
            } else {
                CHECK(entry.stages == std::vector<Runtime::Timing::Stage>{
                    {"", "transform", "write_pass", 1}, {"", "project", "project", 1}, {"", "shift", "shift", 1}});
            }
        }
    }

    const std::array outputs{&input, &transformed, &projected, &shifted};
    std::vector<Tensor> results;
    for (const auto* output : outputs) {
        results.push_back(Snapshot(*output));
    }
    for (U64 index = 0; index < chain.size(); ++index) {
        const auto& name = chain[index];
        CAPTURE(name);
        REQUIRE(runtime.compute({name}, skipped, stalled, failed) == Result::SUCCESS);
        const auto host = Snapshot(*outputs[index]);
        REQUIRE(host.sizeBytes() == results[index].sizeBytes());
        CHECK(std::memcmp(results[index].data(), host.data(), host.sizeBytes()) == 0);
    }

    const auto launches = Samurai::GetFusionStats().launches;
    REQUIRE(runtime.compute({"transform", "project", "suffix"}, skipped, stalled, failed) == Result::SUCCESS);
    const U64 singleMap = mapped && enabled ? 1 : 0;
    CHECK(Samurai::GetFusionStats().launches - launches == kTransformLaunches - 1 - singleMap);
    CHECK(IncludedCalls(runtime.timing(), "suffix") == 0);
    CHECK(CompletedCalls(runtime.timing(), "suffix") == 1);
    const auto hostSuffix = Snapshot(suffix);
    REQUIRE(hostSuffix.size() == size - 1);
    CHECK(std::memcmp(results.back().data<F32>() + 1, hostSuffix.data(), hostSuffix.sizeBytes()) == 0);

    timing.reset();
    CHECK(runtime.timing().entries.empty());
    const auto commits = transform->commits;
    const auto untimed = Samurai::GetFusionStats();
    REQUIRE(runtime.compute(chain, skipped, stalled, failed) == Result::SUCCESS);
    CHECK(Samurai::GetFusionStats().launches - untimed.launches == kTransformLaunches - saved);
    CHECK(transform->commits == commits + 1);
    CHECK(runtime.timing().entries.empty());
    timing = runtime.requestTiming();
    CHECK(runtime.timing().session != snapshot.session);
    CHECK(runtime.timing().calls == 0);
    REQUIRE(runtime.compute(chain, skipped, stalled, failed) == Result::SUCCESS);
    CHECK(transform->commits == commits + 2);
    checkCalls(runtime.timing());

    REQUIRE(runtime.destroy() == Result::SUCCESS);
    for (auto& [name, module] : modules) {
        REQUIRE(module->destroy() == Result::SUCCESS);
    }
}

template<DeviceType D>
void CheckTransformExecution() {
    if constexpr (Backend::GetBackend<D>::enabled) {
        DYNAMIC_SECTION("Device: " << D << " Runtime: " << RuntimeType::NATIVE << " Provider: samurai") {
            RequireDevice<D>();
            CheckTransform<D>(kTransformSize, true);
            CheckTransform<D>(kLargestMappedTransform, true);
            CheckTransform<D>(2 * kLargestMappedTransform, false);
        }
    }
}

}  // namespace

TEST_CASE("Samurai fuses aligned pointwise loads but preserves gather dependencies", "[core][samurai][fusion]") {
    using detail::samurai::CompileFusion;
    using detail::samurai::Fusion;
    for (const auto& [target, name] : kTargets) {
        DYNAMIC_SECTION("Target: " << name) {
            const Samurai::Options options{.target = target};
            const auto first = CompileProgram(options, kProduce);
            const auto second = CompileProgram(options, kConsume);
            const auto gather = CompileProgram(options, kGather);
            const auto partial = CompileProgram(options, kPartial);
            Samurai::Artifact combined;
            Fusion pair{{{first, kGroups, {}, 0}, {second, kGroups, 0, {}}}};
            REQUIRE(CompileFusion(pair, combined) == Result::SUCCESS);
            REQUIRE(combined.params.size() == 5);
            CHECK(combined.params[0].isMutable);
            CHECK(combined.params[1].isMutable);
            CHECK(combined.params[3].pushConstantOffset == sizeof(U64));
            pair.dispatches[1].program = gather;
            CHECK(CompileFusion(pair, combined) == Result::SKIP);
            pair.dispatches[1].program = second;
            pair.dispatches[0].program = partial;
            CHECK(CompileFusion(pair, combined) == Result::SKIP);
            pair.dispatches[0] = {first, kSmallGroups, {}, 0};
            CHECK(CompileFusion(pair, combined) == Result::SKIP);

            const auto wide = CompileProgram(options, kWide);
            const Fusion independent{{{first, kGroups}, {wide, kGroups}}};
            REQUIRE(CompileFusion(independent, combined) == Result::SUCCESS);
            CHECK(combined.pushConstantBytes == kPackedBytes);
            CHECK(combined.params.back().pushConstantOffset == kPackedBytes - sizeof(U64));
        }
    }
}

TEST_CASE("Samurai budgets retained buffers only for pointwise chains", "[core][samurai][fusion]") {
    using detail::samurai::CompileFusion;
    using detail::samurai::Fusion;
    for (const auto& [target, name] : kTargets) {
        DYNAMIC_SECTION("Target: " << name) {
            const Samurai::Options options{.target = target};
            const auto map = CompileProgram(options, kPointwiseStep);

            // Fifteen maps retain the initial input and every output. The
            // forwarded input is deliberately the second parameter.
            Fusion chain;
            for (U64 i = 0; i < Fusion::MaxBuffers - 1; ++i) {
                chain.dispatches.push_back({map, kGroups, 1, 0});
            }
            chain.dispatches.front().input.reset();
            chain.dispatches.back().output.reset();
            Samurai::Artifact combined;
            REQUIRE(CompileFusion(chain, combined) == Result::SUCCESS);
            REQUIRE(combined.params.size() == Fusion::MaxBuffers);
            for (U64 i = 0; i < combined.params.size(); ++i) {
                CHECK(combined.params[i].binding == i);
                CHECK(combined.params[i].isMutable == (i != 1));
            }
            chain.dispatches.back() = {CompileProgram(options, kGather), kGroups, 0, {}};
            CHECK(CompileFusion(chain, combined) == Result::SKIP);

            // A lane-dependent consumer can still forward in a short pair,
            // but the extended budget is reserved for elementwise maps.
            const auto lane = CompileProgram(options, kLaneConsumer);
            chain.dispatches.back() = {lane, kGroups, 0, {}};
            CHECK(CompileFusion(chain, combined) == Result::SKIP);
            const Fusion pair{{chain.dispatches.front(), chain.dispatches.back()}};
            CHECK(CompileFusion(pair, combined) == Result::SUCCESS);
            chain.dispatches.back() = {map, kGroups, 1, 0};
            chain.dispatches.push_back({map, kGroups, 1, {}});
            CHECK(CompileFusion(chain, combined) == Result::SKIP);
            chain.dispatches.assign(Fusion::MaxBuffers / 2 + 1, {map, kGroups});
            CHECK(CompileFusion(chain, combined) == Result::SKIP);
        }
    }
}

TEST_CASE("Samurai rechecks aliases and offsets beyond 16 original buffers", "[core][samurai][fusion]") {
    CheckLongChain<DeviceType::CUDA>();
    CheckLongChain<DeviceType::Vulkan>();
    CheckLongChain<DeviceType::Metal>();
}

TEST_CASE("Samurai preserves outputs and timing across changing dispatches", "[core][samurai][fusion]") {
    CheckExecution<DeviceType::CUDA>();
    CheckExecution<DeviceType::Vulkan>();
    CheckExecution<DeviceType::Metal>();
}

TEST_CASE("Timing bounds changing dispatch sequences while preserving totals and known rows",
          "[core][samurai][fusion][timing]") {
    CheckTimingVariants<DeviceType::CUDA>();
    CheckTimingVariants<DeviceType::Vulkan>();
    CheckTimingVariants<DeviceType::Metal>();
}

TEST_CASE_METHOD(FlowgraphFixture, "A shared launch appears once in the graph and in both contributing blocks",
                 "[core][samurai][fusion][timing]") {
    for (const auto& target : Registry::ListAvailableBlockTargets("multiply_constant")) {
        if (target.provider != "samurai") {
            continue;
        }
        DYNAMIC_SECTION("Device: " << target.device
                        << " Runtime: " << target.runtime
                        << " Provider: " << target.provider) {
            Blocks::OnesTensor source;
            source.shape = {kCount};
            REQUIRE(flowgraph->blockCreate("source", source, {}, target.device, target.runtime, target.provider) == Result::SUCCESS);
            TensorMap inputs;
            inputs["factor"].requested("source", "buffer");
            REQUIRE(flowgraph->blockCreate("gain", "multiply_constant", {}, inputs,
                                           target.device, target.runtime, target.provider) == Result::SUCCESS);
            const auto request = flowgraph->requestTiming();
            REQUIRE(flowgraph->compute() == Result::SUCCESS);
            const auto graph = flowgraph->view().timing();
            const auto producer = flowgraph->view().timing("source");
            const auto consumer = flowgraph->view().timing("gain");
            REQUIRE(producer.entries.size() == 1);
            REQUIRE(consumer.entries.size() == 1);
            REQUIRE(graph.nodes.size() == 2);
            REQUIRE(graph.links.size() == 1);
            CHECK(graph.nodes[0].block == "source");
            CHECK(graph.nodes[1].block == "gain");
            CHECK(graph.nodes[0].lastGroup == producer.entries.front().id);
            CHECK(graph.nodes[1].firstGroup == consumer.entries.front().id);
            CHECK((graph.nodes[0].lastGroup == graph.nodes[1].firstGroup) == FusionEnabled());
            const Runtime::Timing::Stage generate{"source", "ones_tensor", "ones_tensor_kernel", 1};
            const Runtime::Timing::Stage scale{"gain", "multiply_constant", "multiply_constant_kernel", 1};
            if (FusionEnabled()) {
                REQUIRE(graph.entries.size() == 1);
                CHECK(graph.entries.front().stages == std::vector<Runtime::Timing::Stage>{generate, scale});
                CHECK(graph.savedLaunches == 1);
                CHECK(producer.entries.front().stages == graph.entries.front().stages);
                CHECK(consumer.entries.front().stages == graph.entries.front().stages);
                CHECK(producer.totalMs == graph.totalMs);
                CHECK(consumer.totalMs == graph.totalMs);
            } else {
                REQUIRE(graph.entries.size() == 2);
                CHECK(graph.savedLaunches == 0);
                CHECK(producer.entries.front().stages == std::vector<Runtime::Timing::Stage>{generate});
                CHECK(consumer.entries.front().stages == std::vector<Runtime::Timing::Stage>{scale});
                CHECK(producer.totalMs + consumer.totalMs == graph.totalMs);
            }
            CHECK(graph.calls == graph.entries.size());
            CHECK(graph.launches == graph.calls);
        }
    }
}

TEST_CASE("Samurai keeps widened byte sums separate on PTX", "[core][samurai][fusion]") {
    using detail::samurai::CompileFusion;
    using detail::samurai::Fusion;
    using detail::samurai::Kernel;
    for (const auto& [target, name] : kTargets) {
        DYNAMIC_SECTION("Target: " << name) {
            const Samurai::Options options{.target = target};
            const auto producer = CompileProgram(options, kProduceByte);
            Samurai::Artifact consumer, combined;
            REQUIRE(Samurai::Compile(kWidenByteSum, {}, options, consumer) == Result::SUCCESS);
            const Fusion pair{{{producer, 1, {}, 0}, {Kernel::FromArtifact(consumer), 1, 0, {}}}};
            const auto expected = target == Samurai::Target::PTX ? Result::SKIP : Result::SUCCESS;
            CHECK(CompileFusion(pair, combined) == expected);
        }
    }
}

TEST_CASE("Samurai maps only complete lane-independent transforms", "[core][samurai][fusion]") {
    using detail::samurai::CompileFusion;
    using detail::samurai::Fusion;
    for (const auto& [target, name] : kTargets) {
        DYNAMIC_SECTION("Target: " << name) {
            const Samurai::Options options{.target = target};
            const auto map = CompileProgram(options, kComplexMap, {{"N", 2 * kWidth}, {"LANE", false}});
            const auto lane = CompileProgram(options, kComplexMap, {{"N", 2 * kWidth}, {"LANE", true}});
            const auto read = CompileProgram(options, kReadPass, {{"HALF", kWidth}});
            const auto write = CompileProgram(options, kWritePass, {{"HALF", kWidth}});
            const auto project = CompileProgram(options, kProject, {{"N", 2 * kWidth}});
            const auto shift = CompileProgram(options, kShift, {{"N", 2 * kWidth}});
            Samurai::Artifact combined;
            Fusion prologue{{{map, 2, {}, 0}, {read, 2, 0, {}}}};
            REQUIRE(CompileFusion(prologue, combined) == Result::SUCCESS);
            CHECK(combined.workgroupSize.x == kSmallWidth);
            prologue.dispatches.front().program = lane;
            CHECK(CompileFusion(prologue, combined) == Result::SKIP);
            prologue.dispatches.front() = {map, 1, {}, 0};
            CHECK(CompileFusion(prologue, combined) == Result::SKIP);
            prologue.dispatches.front().groups = 2;
            prologue.dispatches.back().program = CompileProgram(options, kRepeatedRead);
            CHECK(CompileFusion(prologue, combined) == Result::SKIP);
            Fusion epilogue{{{write, 2, {}, 1}, {project, 2, 0, 1}, {shift, 2, 0, {}}}};
            REQUIRE(CompileFusion(epilogue, combined) == Result::SUCCESS);
            CHECK(combined.workgroupSize.x == kSmallWidth);
            REQUIRE(combined.params.size() == 7);
            CHECK(combined.params[4].pushConstantOffset == 0);
            CHECK(combined.params[5].pushConstantOffset == sizeof(U64));
            epilogue.dispatches.front().groups = 1;
            CHECK(CompileFusion(epilogue, combined) == Result::SKIP);
            epilogue.dispatches.front() = {CompileProgram(options, kRepeatedWrite), 2, {}, 1};
            CHECK(CompileFusion(epilogue, combined) == Result::SKIP);
        }
    }
}

TEST_CASE("Samurai preserves each output across a two-pass transform", "[core][samurai][fusion][transform]") {
    CheckTransformExecution<DeviceType::CUDA>();
    CheckTransformExecution<DeviceType::Vulkan>();
    CheckTransformExecution<DeviceType::Metal>();
}

TEST_CASE("Samurai fuses packed half arithmetic with compatible float controls", "[core][samurai][fusion][f16x2]") {
    using detail::samurai::CompileFusion;
    using detail::samurai::Fusion;

    constexpr const char* kPackedGain = R"samurai(
(kernel packed_gain
  (workgroup 64 1 1)
  (params (input (Buf U32)) (output (MutBuf U32)))
  (store output gid.x (f16x2-mul (load input gid.x) (pack-f16x2 1.5f -2.0f))))
)samurai";

    for (const auto& [target, name] : kTargets) {
        DYNAMIC_SECTION("Target: " << name) {
            Samurai::Options options{.target = target};
            const auto gain = CompileProgram(options, kPackedGain);
            Fusion pair{{{gain, kGroups, {}, 1}, {gain, kGroups, 0, {}}}};
            Samurai::Artifact combined;
            REQUIRE(CompileFusion(pair, combined) == Result::SUCCESS);
            CHECK(combined.params.size() == 3);
            if (target == Samurai::Target::SPIRV) {
                options.preserveFloat16Denorms = true;
                pair.dispatches.back().program = CompileProgram(options, kPackedGain);
                CHECK(CompileFusion(pair, combined) == Result::SKIP);
                pair.dispatches.front().program = pair.dispatches.back().program;
                REQUIRE(CompileFusion(pair, combined) == Result::SUCCESS);
            }
        }
    }
}

TEST_CASE("Samurai vertically fuses F16 and CF16 stages", "[core][samurai][fusion][f16][cf16]") {
    using detail::samurai::CompileFusion;
    using detail::samurai::Fusion;

    constexpr const char* kProduceF16 = R"samurai(
(kernel produce_f16
  (workgroup 64 1 1)
  (params (output (MutBuf F16)) (bias F32))
  (store output gid.x (+ (* (cast F32 gid.x) 0.25f) bias)))
)samurai";
    constexpr const char* kConsumeF16 = R"samurai(
(kernel consume_f16
  (workgroup 64 1 1)
  (params (input (Buf F16)) (output (MutBuf F16)) (scale F32))
  (store output gid.x (* (load input gid.x) scale)))
)samurai";
    constexpr const char* kProduceCf16 = R"samurai(
(kernel produce_cf16
  (workgroup 64 1 1)
  (params (output (MutBuf CF16)) (bias F32))
  (store output gid.x (cf32 (+ (* (cast F32 gid.x) 0.25f) bias) (- bias (cast F32 gid.x)))))
)samurai";
    constexpr const char* kConsumeCf16 = R"samurai(
(kernel consume_cf16
  (workgroup 64 1 1)
  (params (input (Buf CF16)) (output (MutBuf CF16)) (scale F32))
  (store output gid.x (* (load input gid.x) scale)))
)samurai";

    for (const auto& [target, name] : kTargets) {
        DYNAMIC_SECTION("Target: " << name) {
            const Samurai::Options options{.target = target};
            Samurai::Artifact combined;

            const auto producerF16 = CompileProgram(options, kProduceF16);
            const auto consumerF16 = CompileProgram(options, kConsumeF16);
            const Fusion pairF16{{{producerF16, kGroups, {}, 0}, {consumerF16, kGroups, 0, {}}}};
            REQUIRE(CompileFusion(pairF16, combined) == Result::SUCCESS);
            REQUIRE(combined.params.size() == 4);

            const auto producerCf16 = CompileProgram(options, kProduceCf16);
            const auto consumerCf16 = CompileProgram(options, kConsumeCf16);
            const Fusion pairCf16{{{producerCf16, kGroups, {}, 0}, {consumerCf16, kGroups, 0, {}}}};
            REQUIRE(CompileFusion(pairCf16, combined) == Result::SUCCESS);
            REQUIRE(combined.params.size() == 4);
        }
    }
}
