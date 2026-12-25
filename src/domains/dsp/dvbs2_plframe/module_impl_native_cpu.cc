#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>

#include <jetstream/detail/module_impl.hh>
#include <jetstream/domains/dsp/dvbs2_plframe/module.hh>
#include <jetstream/memory/attributes.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/snapshot.hh>

#include "frontend.hh"

namespace Jetstream::Modules {

namespace {

using detail::dvbs2::Frontend;
using detail::dvbs2::Physical;
using detail::dvbs2::Profile;
using detail::dvbs2::ResolveProfile;

constexpr F64 kMinSps = 2.0;
constexpr F64 kMaxSps = 8.0;
constexpr F64 kConservativeTimingRatio = 0.9;
constexpr U64 kMaxChunkSamples = 1 << 20;

struct FrameCount {
    std::atomic<U64> value{0};
};

}  // namespace

struct Dvbs2PlframeImplNativeCpu : public Module::Impl,
                                  public DynamicConfig<Dvbs2Plframe>,
                                  public NativeCpuRuntimeContext,
                                  public Scheduler::Context {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result computeSubmit() override;

 private:
    std::optional<Profile> validatedProfile;
    Tensor signal;
    Tensor cells;
    Tensor sequence;
    std::unique_ptr<Frontend> frontend;
    std::shared_ptr<FrameCount> count;
    Profile profile{};
    U64 nextSequence = 0;
    Tools::Snapshot<bool> locked{false};
    Tools::Snapshot<U64> detected{0};
    Tools::Snapshot<F32> carrierHz{0.0f};
    Tools::Snapshot<F32> merDb{std::numeric_limits<F32>::quiet_NaN()};
};

Result Dvbs2PlframeImplNativeCpu::validate() {
    const auto& cfg = *candidate();
    validatedProfile = ResolveProfile(cfg.modcod, cfg.shortFrame, cfg.pilots);
    if (!validatedProfile || cfg.goldCode >= Physical::kGoldPeriod ||
        (cfg.rolloff != 0.20 && cfg.rolloff != 0.25 && cfg.rolloff != 0.35)) {
        JST_ERROR("[MODULE_DVBS2_PLFRAME] Invalid DVB-S2 profile, Gold code, or roll-off.");
        return Result::ERROR;
    }
    const F64 sps = cfg.sampleRate / cfg.symbolRate;
    if (!std::isfinite(sps) || sps < kMinSps || sps > kMaxSps || cfg.symbolRate <= 0) {
        JST_ERROR("[MODULE_DVBS2_PLFRAME] Input needs {} to {} samples per symbol.", kMinSps, kMaxSps);
        return Result::ERROR;
    }
    if (inputs().contains("signal")) {
        const auto& input = inputs().at("signal").tensor;
        if (input.validShape() && (input.rank() < 1 || input.rank() > 2 || !input.contiguous() ||
            input.dtype() != DataType::CF32 || input.size() > kMaxChunkSamples)) {
            JST_ERROR("[MODULE_DVBS2_PLFRAME] Input must be contiguous CF32, flat or rank 2, with at most {} samples.", kMaxChunkSamples);
            return Result::ERROR;
        }
    }
    return Result::SUCCESS;
}

Result Dvbs2PlframeImplNativeCpu::define() {
    JST_CHECK(defineInterfaceInput("signal"));
    JST_CHECK(defineInterfaceOutput("cells"));
    JST_CHECK(defineInterfaceOutput("sequence"));
    JST_CHECK(defineReadout("locked", [this]() -> std::any { return locked.get(); }));
    JST_CHECK(defineReadout("detected", [this]() -> std::any { return detected.get(); }));
    JST_CHECK(defineReadout("carrierHz", [this]() -> std::any { return carrierHz.get(); }));
    JST_CHECK(defineReadout("merDb", [this]() -> std::any { return merDb.get(); }));
    return Result::SUCCESS;
}

Result Dvbs2PlframeImplNativeCpu::create() {
    signal = inputs().at("signal").tensor;
    profile = *validatedProfile;
    const F64 sps = sampleRate / symbolRate;
    const auto minFrameSamples = static_cast<U64>(sps * profile.physicalSymbols() * kConservativeTimingRatio);
    const U64 rows = 1 + signal.size() / minFrameSamples;
    frontend = std::make_unique<Frontend>(sps, rolloff, goldCode);
    count = std::make_shared<FrameCount>();
    JST_CHECK(cells.create(device(), DataType::CF32, {rows, profile.dataSymbols()}));
    JST_CHECK(sequence.create(device(), DataType::U64, {rows}));
    JST_CHECK(cells.setDerivedAttribute("packetCount", [state = count]() -> std::any {
        return state->value.load(std::memory_order_relaxed);
    }));
    outputs()["cells"].produced(name(), "cells", cells);
    outputs()["sequence"].produced(name(), "sequence", sequence);
    return Result::SUCCESS;
}

Result Dvbs2PlframeImplNativeCpu::computeSubmit() {
    std::optional<U64> sampleCount;
    std::optional<bool> discontinuity;
    JST_CHECK(ReadAttribute(signal, "sampleCount", sampleCount));
    JST_CHECK(ReadAttribute(signal, "discontinuity", discontinuity));
    if (discontinuity.value_or(false)) {
        frontend->reset();
        ++nextSequence;
        locked.publish(false);
        merDb.publish(std::numeric_limits<F32>::quiet_NaN());
    }
    U64 rows = 0;
    const auto samples = std::span(signal.data<CF32>(), std::min(sampleCount.value_or(signal.size()), signal.size()));
    frontend->push(samples, [&](const Physical::Frame& frame) {
        locked.publish(frame.locked);
        if (!frame.locked) {
            merDb.publish(std::numeric_limits<F32>::quiet_NaN());
        }
        if (!frame.header.profile) {
            return;
        }
        detected.publish(frame.header.profile->pls());
        if (frame.header.profile->pls() != profile.pls()) {
            ++nextSequence;
            return;
        }
        if (frame.locked) {
            constexpr F32 kDecibelsPerBel = 10.0f;
            const F32 signalPower = frame.header.amplitude * frame.header.amplitude;
            merDb.publish(kDecibelsPerBel * std::log10(signalPower / frame.header.residualPower));
        }
        std::copy(frame.cells.begin(), frame.cells.end(), cells.data<CF32>() + rows * profile.dataSymbols());
        sequence.data<U64>()[rows++] = nextSequence++;
    }, [&] {
        ++nextSequence;
        locked.publish(false);
        merDb.publish(std::numeric_limits<F32>::quiet_NaN());
    });
    carrierHz.publish(static_cast<F32>(frontend->carrierState().applied() * sampleRate / (2 * std::numbers::pi_v<F64>)));
    count->value.store(rows, std::memory_order_relaxed);
    return rows == 0 ? Result::SKIP : Result::SUCCESS;
}

JST_REGISTER_MODULE(Dvbs2PlframeImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
