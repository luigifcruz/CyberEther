#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "domains/io/sdr/devices/device.hh"
#include "domains/io/sdr/devices/stream.hh"
#include "domains/io/sdr/devices/sweep.hh"
#include "domains/io/sdr_sweep/tools/sweep_plan.hh"
#include "jetstream/domains/io/sdr/module.hh"
#include "jetstream/logger.hh"
#include "jetstream/module.hh"
#include "jetstream/module_context.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime_context_native_cpu.hh"

using namespace Jetstream;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Plan = Radio::SweepPlan;
using Radio::Device;
using Radio::Stream;
using Radio::Sweep;

namespace {

constexpr F64 RateTolerance = 0.30;
constexpr F64 LostFraction = 0.01;
constexpr F64 GapsPerSecond = 2.0;
constexpr auto Warmup = 1s;
constexpr auto Measurement = 3s;

void Require(const bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void Success(const Result result, const std::string& operation) {
    Require(result == Result::SUCCESS, jst::fmt::format("{} failed", operation));
}

bool Near(const F64 actual, const F64 expected, const F64 relative = 1e-4) {
    return std::isfinite(actual) && std::abs(actual - expected) <=
        std::max(1.0, std::abs(expected) * relative);
}

struct Results {
    U64 passed = 0;
    U64 failed = 0;

    template<typename Function>
    void run(const std::string& name, Function function) {
        jst::fmt::print("[RUN] {}\n", name);
        try {
            function();
            ++passed;
            jst::fmt::print("[PASS] {}\n", name);
        } catch (const std::exception& error) {
            ++failed;
            jst::fmt::print("[FAIL] {}: {}\n", name, error.what());
        }
    }
};

void Ranges(const std::vector<Device::Range>& ranges, const std::string& name,
            const bool allowZeroMin = false) {
    Require(!ranges.empty(), jst::fmt::format("{} ranges are missing", name));
    for (const auto& range : ranges) {
        Require(std::isfinite(range.minimum) && std::isfinite(range.maximum) &&
                (allowZeroMin ? range.minimum >= 0.0 : range.minimum > 0.0) &&
                range.maximum > 0.0 && range.minimum <= range.maximum,
                jst::fmt::format("{} range is invalid", name));
    }
}

void Capabilities(const Device::Capabilities& caps) {
    Ranges(caps.frequencyRanges, "frequency", true);
    Ranges(caps.sampleRateRanges, "sample rate");
    Require(Device::Range::Contains(caps.sampleRateRanges, caps.sweepSampleRate),
            "default sweep rate is outside the advertised ranges");
    Require(std::isfinite(caps.usableBandwidth) && caps.usableBandwidth > 0.0 &&
            caps.usableBandwidth <= 1.0, "invalid usable bandwidth");
}

void GainRange(const std::optional<Device::Range>& range) {
    Require(range && std::isfinite(range->minimum) && std::isfinite(range->maximum) &&
            range->minimum <= range->maximum, "gain range is missing or invalid");
}

Device::Range FrequencyBand(const Device::Capabilities& caps) {
    Ranges(caps.frequencyRanges, "frequency", true);
    return *std::max_element(caps.frequencyRanges.begin(), caps.frequencyRanges.end(),
                            [](const auto& a, const auto& b) {
        return a.maximum - a.minimum < b.maximum - b.minimum;
    });
}

std::vector<F64> Rates(const Device::Capabilities& caps, const Device::Info* info = nullptr) {
    Capabilities(caps);
    std::set<F64> rates{caps.sweepSampleRate};
    for (const auto& range : caps.sampleRateRanges) {
        if (range.maximum == std::numeric_limits<F64>::max()) {
            if (info && info->driver == "soapy" &&
                std::getenv("CYBERETHER_SDR_TEST_HIGH_RATE") != nullptr &&
                (info->label.find("B210") != std::string::npos ||
                 info->label.find("B200") != std::string::npos)) {
                rates.insert(30.72e6);
            }
            continue;
        }
        rates.insert(range.minimum);
        rates.insert(std::round((range.minimum + range.maximum) / 2.0));
        rates.insert(range.maximum);
    }
    std::vector<F64> result;
    for (const auto rate : rates) {
        if (Device::Range::Contains(caps.sampleRateRanges, rate)) {
            result.push_back(rate);
        }
    }
    return result;
}

std::unique_ptr<Stream> OpenStream(const Device::Info& info) {
    std::unique_ptr<Stream> stream;
    Success(Stream::Open(info.selector(), stream), "open stream");
    Require(stream != nullptr, "open returned no stream");
    return stream;
}

std::unique_ptr<Sweep> OpenSweep(const Device::Info& info) {
    std::unique_ptr<Sweep> sweep;
    Success(Sweep::Open(info.selector(), sweep), "open sweep");
    Require(sweep != nullptr, "open returned no sweep");
    return sweep;
}

Stream::Settings Settings(const Device::Capabilities& caps) {
    const auto band = FrequencyBand(caps);
    Stream::Settings settings{
        .frequency = std::round(band.minimum + (band.maximum - band.minimum) * 0.4),
        .sampleRate = caps.sweepSampleRate,
        .automaticGain = false,
    };
    if (!caps.antennas.empty()) {
        const auto automatic = std::find(caps.antennas.begin(), caps.antennas.end(), "Auto");
        settings.antenna = automatic != caps.antennas.end() ? *automatic : caps.antennas.front();
    }
    return settings;
}

void Applied(const Stream& stream, const Stream::Settings& settings) {
    const auto& applied = stream.applied();
    Require(Near(applied.frequency, settings.frequency), "applied frequency mismatch");
    Require(std::isfinite(applied.sampleRate) && applied.sampleRate > 0.0,
            "applied sample rate is invalid");
    Require(Near(applied.sampleRate, settings.sampleRate,
                 stream.info().driver == "soapy" ? 0.15 : 0.05),
            jst::fmt::format("applied sample rate mismatch ({:.3f} vs requested {:.3f} MS/s)",
                             applied.sampleRate / 1e6, settings.sampleRate / 1e6));
    Require(applied.automaticGain == settings.automaticGain, "applied AGC mismatch");
    GainRange(applied.gainRange);
    if (!settings.automaticGain) {
        Require(Near(applied.gain, stream.resolveGain(settings.gain, applied.gainRange)),
                "applied gain mismatch");
    }
}

struct Delivery {
    U64 samples = 0;
    U64 gaps = 0;
    U64 lost = 0;
    U64 timestampGaps = 0;
    U64 timestampMissing = 0;
    F64 seconds = 0.0;
    F64 cpuPercent = 0.0;
    F64 firstSampleSeconds = 0.0;
};

bool BufferInRange(const Stream& stream, const std::byte* data, const U64 count) {
    const auto format = stream.settings().format;
    const F64 limit = stream.capabilities().format(format)->fullScale;
    switch (format) {
        case DataType::CF32: {
            const auto* samples = reinterpret_cast<const CF32*>(data);
            for (U64 i = 0; i < count; ++i) {
                if (!std::isfinite(samples[i].real()) || !std::isfinite(samples[i].imag())) {
                    return false;
                }
            }
            return true;
        }
        case DataType::CF64: {
            const auto* samples = reinterpret_cast<const CF64*>(data);
            for (U64 i = 0; i < count; ++i) {
                if (!std::isfinite(samples[i].real()) || !std::isfinite(samples[i].imag())) {
                    return false;
                }
            }
            return true;
        }
        case DataType::CI16: {
            const auto* values = reinterpret_cast<const I16*>(data);
            for (U64 i = 0; i < count * 2; ++i) {
                if (std::abs(static_cast<F64>(values[i])) > limit) {
                    return false;
                }
            }
            return true;
        }
        case DataType::CI8: {
            const auto* values = reinterpret_cast<const I8*>(data);
            for (U64 i = 0; i < count * 2; ++i) {
                if (std::abs(static_cast<F64>(values[i])) > limit) {
                    return false;
                }
            }
            return true;
        }
        case DataType::CU8: {
            const auto* values = reinterpret_cast<const U8*>(data);
            for (U64 i = 0; i < count * 2; ++i) {
                if (std::abs(static_cast<F64>(values[i]) - 128.0) > limit) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

Delivery Receive(Stream& stream, const Clock::duration duration) {
    const U64 bytes = stream.sampleBytes();
    std::vector<std::byte> buffer(65536 * bytes);
    Delivery delivery;
    std::optional<U64> expected;
    U64 epoch = 0;
    const auto begin = Clock::now();
    const auto cpuBegin = std::clock();
    auto progress = begin;
    while (Clock::now() - begin < duration || delivery.samples == 0) {
        const auto capture = stream.read(buffer, 100ms);
        Require(capture.status != Device::Status::Failure &&
                capture.status != Device::Status::Disconnected,
                jst::fmt::format("receive: {}", capture.error));
        delivery.lost += capture.lost;
        if (capture.status == Device::Status::Discontinuity) {
            ++delivery.gaps;
            expected.reset();
        }
        if (capture.status == Device::Status::Samples && capture.count > 0) {
            Require(capture.count <= buffer.size() / bytes, "capture exceeds receive buffer");
            Require(capture.generation == stream.generation(), "stale capture generation");
            Require(Near(capture.frequency, stream.applied().frequency), "capture frequency mismatch");
            Require(Near(capture.sampleRate, stream.applied().sampleRate), "capture rate mismatch");
            if (capture.timestamp) {
                if (expected && (epoch != capture.epoch || *expected != *capture.timestamp)) {
                    ++delivery.timestampGaps;
                    if (epoch == capture.epoch && *capture.timestamp > *expected) {
                        delivery.timestampMissing += *capture.timestamp - *expected;
                    }
                }
                expected = *capture.timestamp + capture.count;
                epoch = capture.epoch;
            } else {
                expected.reset();
            }
            Require(BufferInRange(stream, buffer.data(), capture.count), "IQ sample out of range");
            if (delivery.samples == 0) {
                delivery.firstSampleSeconds = std::chrono::duration<F64>(Clock::now() - begin).count();
            }
            delivery.samples += capture.count;
            progress = Clock::now();
        }
        Require(Clock::now() - progress < 3s, "stream stalled for three seconds");
    }
    delivery.seconds = std::chrono::duration<F64>(Clock::now() - begin).count();
    delivery.cpuPercent = 100.0 * (std::clock() - cpuBegin) / CLOCKS_PER_SEC / delivery.seconds;
    Require(delivery.samples > 0, "no samples delivered");
    return delivery;
}

void Throughput(const Device::Info& info, const F64 rate) {
    auto stream = OpenStream(info);
    auto settings = Settings(stream->capabilities());
    settings.sampleRate = rate;
    Success(stream->start(settings), "start stream");
    Applied(*stream, settings);
    Receive(*stream, Warmup);
    const auto delivery = Receive(*stream, Measurement);
    const F64 deliveredRate = delivery.samples / delivery.seconds;
    U64 allowedGaps = static_cast<U64>(std::max(1.0, GapsPerSecond * delivery.seconds));
#ifdef JST_OS_BROWSER
    if (info.driver == "bladerf") {
        if (Near(rate, 30.720e6)) {
            allowedGaps = 16;
        } else if (Near(rate, 30.980e6)) {
            allowedGaps = 32;
        } else if (Near(rate, 61.440e6)) {
            allowedGaps = 128;
        }
    }
#endif
    jst::fmt::print("  requested={:.3f} applied={:.3f} delivered={:.3f} MS/s, gaps={} "
                    "max_gaps={} timestamp_gaps={} timestamp_missing={} reported_lost={} samples={} "
                    "seconds={:.3f} cpu={:.1f}%\n",
                    rate / 1e6, stream->applied().sampleRate / 1e6, deliveredRate / 1e6,
                    delivery.gaps, allowedGaps, delivery.timestampGaps, delivery.timestampMissing, delivery.lost,
                    delivery.samples, delivery.seconds, delivery.cpuPercent);
    Require(std::abs(deliveredRate / stream->applied().sampleRate - 1.0) <= RateTolerance,
            "delivered throughput is outside +/-30% of applied rate");
    Require(delivery.gaps + delivery.timestampGaps <= allowedGaps,
            jst::fmt::format("gap count exceeds allowance of {}", allowedGaps));
    Require(delivery.lost + delivery.timestampMissing <=
                stream->applied().sampleRate * delivery.seconds * LostFraction,
            "combined loss exceeds 1% of expected samples");
}

void Controls(const Device::Info& info) {
    auto stream = OpenStream(info);
    const auto& caps = stream->capabilities();
    auto settings = Settings(caps);
    Success(stream->start(settings), "start controls stream");
    Applied(*stream, settings);
    Receive(*stream, Warmup);
    enum class GenExpect {
        Same,
        Advance,
    };
    const auto change = [&](const std::string& name, const GenExpect expect) {
        const auto before = stream->generation();
        Success(stream->update(settings), name);
        Applied(*stream, settings);
        if (expect == GenExpect::Same) {
            Require(stream->generation() == before,
                    jst::fmt::format("{} unexpectedly advanced generation ({} -> {})",
                                     name, before, stream->generation()));
        } else {
            Require(stream->generation() > before,
                    jst::fmt::format("{} did not advance generation ({})", name, before));
        }
        const auto delivery = Receive(*stream, 1s);
        jst::fmt::print("  {}: samples={}, first IQ={:.3f} s, generation={}, gaps={}, reported_lost={}\n",
                        name, delivery.samples, delivery.firstSampleSeconds, stream->generation(),
                        delivery.gaps, delivery.lost);
    };
    const auto band = FrequencyBand(caps);
    settings.frequency = std::round(band.minimum + (band.maximum - band.minimum) * 0.6);
    change("frequency update", GenExpect::Advance);
    if (band.minimum > 0.0 && (info.driver != "limesdr" || band.minimum >= 30.0e6)) {
        settings.frequency = band.minimum;
        change("band minimum endpoint tune", GenExpect::Advance);
    }
    settings.frequency = band.maximum;
    change("band maximum endpoint tune", GenExpect::Advance);
    settings.frequency = std::round(band.minimum + (band.maximum - band.minimum) * 0.6);
    change("frequency restore mid-band", GenExpect::Advance);
    const auto range = *stream->applied().gainRange;
    for (const F64 fraction : {0.25, 0.75}) {
        settings.gain = range.minimum + fraction * (range.maximum - range.minimum);
        change("gain update", GenExpect::Same);
    }
    if (caps.automaticGain) {
        settings.automaticGain = true;
        change("AGC on", GenExpect::Same);
        settings.automaticGain = false;
        change("AGC off", GenExpect::Same);
    } else {
        jst::fmt::print("  [SKIP] AGC is not supported\n");
    }
    for (const auto rate : Rates(caps, &info)) {
        if (rate != settings.sampleRate) {
            settings.sampleRate = rate;
            change(jst::fmt::format("sample-rate update to {:.3f} MS/s", rate / 1e6),
                   GenExpect::Advance);
        }
    }
    if (!caps.bandwidthRanges.empty()) {
        const auto& filter = caps.bandwidthRanges.front();
        settings.bandwidth = std::clamp(settings.sampleRate * 0.5, filter.minimum, filter.maximum);
        change(jst::fmt::format("filter bandwidth {:.3f} MHz", settings.bandwidth / 1e6),
               GenExpect::Advance);
        settings.bandwidth = 0.0;
        change("filter bandwidth back to automatic", GenExpect::Advance);
    } else {
        jst::fmt::print("  [SKIP] filter bandwidth is not adjustable\n");
    }
    bool switchedFormat = false;
    for (const auto& format : caps.formats) {
        if (format.type == DataType::CF32) {
            continue;
        }
        settings.format = format.type;
        change(jst::fmt::format("sample format {}", format.type), GenExpect::Advance);
        switchedFormat = true;
    }
    if (switchedFormat) {
        settings.format = DataType::CF32;
        change("sample format back to CF32", GenExpect::Advance);
    }
    const F64 lowestRate = Rates(caps).front();
    if (lowestRate != settings.sampleRate) {
        settings.sampleRate = lowestRate;
        change("lowest-rate restart preparation", GenExpect::Advance);
    }
    Success(stream->start(settings), "stop/restart at lowest rate");
    Applied(*stream, settings);
    Receive(*stream, Warmup);
    if (caps.sweepSampleRate != settings.sampleRate) {
        settings.sampleRate = caps.sweepSampleRate;
        change("restore default rate", GenExpect::Advance);
    }
    Success(stream->start(settings), "stop/restart stream");
    Applied(*stream, settings);
    Receive(*stream, Warmup);
}

void SweepRun(Sweep& sweep, const Plan& plan, Sweep::Settings& settings, const bool controls) {
    Radio::SweepAssembler assembler;
    Success(assembler.configure(plan), "configure sweep assembler");
    std::vector<CF32> output(plan.outputBins);
    std::vector<U64> captured(plan.hops.size());
    U64 completed = 0;
    U64 captures = 0;
    bool changed = false;
    std::optional<Clock::time_point> measured;
    std::clock_t cpuBegin = 0;
    Clock::time_point finished;
    const auto begin = Clock::now();
    const auto before = sweep.statistics().failedHops;
    const auto consume = [&](const Sweep::Capture& capture) {
        Require(capture.hop < plan.hops.size(), "invalid sweep hop index");
        Require(Near(capture.frequency, plan.hops[capture.hop].frequency), "sweep frequency mismatch");
        Require(capture.samples.size() == plan.captureSamples(), "incorrect sweep capture length");
        ++captures;
        ++captured[capture.hop];
        Success(assembler.add(capture), "assemble capture");
        if (!assembler.complete()) {
            return true;
        }
        Success(assembler.synthesize(output), "synthesize sweep");
        Require(std::all_of(output.begin(), output.end(), [](const auto& sample) {
            return std::isfinite(sample.real()) && std::isfinite(sample.imag());
        }), "nonfinite sweep output");
        assembler.begin();
        if (measured) {
            ++completed;
        } else {
            measured = Clock::now();
            cpuBegin = std::clock();
        }
        if (controls && !changed) {
            GainRange(sweep.applied().gainRange);
            const auto range = *sweep.applied().gainRange;
            settings.gain = range.minimum + 0.75 * (range.maximum - range.minimum);
            if (plan.mode == Plan::Mode::Retune) {
                settings.settlingTime = 0.01;
            }
            Success(sweep.update(settings), "live sweep gain/settling update");
            Require(Near(sweep.applied().gain,
                         sweep.resolveGain(settings.gain, sweep.applied().gainRange)),
                    "sweep gain mismatch after update");
            Require(sweep.settings().settlingTime == settings.settlingTime,
                    "sweep settling setting mismatch");
            changed = true;
        }
        finished = Clock::now();
        return completed < 2 || finished - *measured < Measurement;
    };
    std::exception_ptr failure;
    const auto result = sweep.run([&] { return Clock::now() - begin < 15s; },
                                 [&](const auto& capture) {
        try {
            return consume(capture);
        } catch (...) {
            failure = std::current_exception();
            return false;
        }
    });
    if (failure) {
        std::rethrow_exception(failure);
    }
    Success(result, "run sweep");
    Require(measured && completed >= 2, "sweep stalled or did not finish two measured spans");
    Require(std::all_of(captured.begin(), captured.end(), [](const auto count) { return count >= 3; }),
            "not every hop was captured in warmup and measured sweeps");
    Require(!controls || changed, "live sweep controls were not exercised");
    const F64 seconds = std::chrono::duration<F64>(finished - *measured).count();
    const F64 refresh = completed / seconds;
    const auto failed = sweep.statistics().failedHops - before;
    const F64 cpuPercent = 100.0 * (std::clock() - cpuBegin) / CLOCKS_PER_SEC / seconds;
    const auto settling = plan.mode == Plan::Mode::Firmware ? "firmware-fixed" :
        settings.settlingTime < 0.0 ? "driver-default" :
        jst::fmt::format("{:.3f} ms", settings.settlingTime * 1e3);
    jst::fmt::print("  {}: {:.3f} MHz, {} hops, {} samples/FFT, dwell={}, settling={}, "
                    "{:.3f} GHz/s ({:.3f} Hz), sweeps={} failed_hops={}, cpu={:.1f}%\n",
                    Plan::ModeName(plan.mode), plan.span() / 1e6, plan.hops.size(),
                    plan.segmentLength, plan.dwell, settling, plan.span() / 1e9 * refresh,
                    refresh, completed, failed, cpuPercent);
    jst::fmt::print("  sweep packet/sample loss: unavailable through the generic Sweep API\n");
    Require(failed <= std::max<U64>(1, captures / 100), "more than 1% failed sweep hops");
}

void Sweeps(const Device::Info& info, const Plan::Mode mode) {
    auto sweep = OpenSweep(info);
    const auto& caps = sweep->capabilities();
    Capabilities(caps);
    if (mode == Plan::Mode::Firmware && !caps.firmwareSweep) {
        jst::fmt::print("  [SKIP] firmware sweep is not advertised by this device/firmware\n");
        return;
    }
    const auto base = Settings(caps);
    const auto band = FrequencyBand(caps);
    const F64 rate = mode == Plan::Mode::Firmware ? caps.firmwareSweep->sampleRate : caps.sweepSampleRate;
    const F64 span = std::min(4.0 * rate, (band.maximum - band.minimum) / 4.0);
    Plan::Request request{
        .startFrequency = base.frequency,
        .endFrequency = base.frequency + span,
        .sampleRate = rate,
        .resolution = rate / 2048.0,
        .dwell = 2,
        .mode = mode,
    };
    Plan plan;
    Success(Plan::Create(request, caps, plan), "create multi-hop plan");
    Sweep::Settings settings{
        .sampleRate = plan.sampleRate,
        .antenna = base.antenna,
        .automaticGain = false,
        .gain = base.gain,
    };
    Success(sweep->configure(settings), "configure sweep");
    GainRange(sweep->applied().gainRange);
    const F64 appliedRate = sweep->applied().sampleRate;
    Require(std::isfinite(appliedRate) && appliedRate > 0.0, "sweep applied rate is invalid");
    Require(Near(appliedRate, rate, info.driver == "soapy" ? 0.15 : 0.05),
            jst::fmt::format("sweep applied rate mismatch ({:.3f} vs requested {:.3f} MS/s)",
                             appliedRate / 1e6, rate / 1e6));
    request.sampleRate = sweep->applied().sampleRate;
    Success(Plan::Create(request, caps, plan), "replan at applied sample rate");
    Require(plan.hops.size() > 1, "plan is not multi-hop");
    Success(sweep->start(plan.radioRequest()), "start sweep");
    SweepRun(*sweep, plan, settings, false);
    SweepRun(*sweep, plan, settings, true);
    Success(sweep->start(plan.radioRequest()), "stop/restart sweep");
    SweepRun(*sweep, plan, settings, false);
}

void SweepGains(const Device::Info& info) {
    auto stream = OpenStream(info);
    const auto base = Settings(stream->capabilities());
    const auto band = FrequencyBand(stream->capabilities());
    auto streamSettings = base;
    Success(stream->start(streamSettings), "start gain-range reference stream");
    std::vector<F64> frequencies;
    std::vector<Device::Range> ranges;
    for (const F64 position : {0.1, 0.3, 0.5, 0.7, 0.9}) {
        streamSettings.frequency = std::round(band.minimum + position * (band.maximum - band.minimum));
        Success(stream->update(streamSettings), "tune gain-range reference");
        GainRange(stream->applied().gainRange);
        frequencies.push_back(streamSettings.frequency);
        ranges.push_back(*stream->applied().gainRange);
    }
    const F64 requestedGain = std::min_element(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
        return a.minimum < b.minimum;
    })->minimum;
    std::vector<F64> gains;
    for (const auto& range : ranges) {
        gains.push_back(stream->resolveGain(requestedGain, range));
    }
    stream.reset();

    auto sweep = OpenSweep(info);
    Success(sweep->configure({.sampleRate = base.sampleRate, .antenna = base.antenna,
                              .automaticGain = false, .gain = requestedGain}), "configure cross-band sweep");
    const Sweep::Request request{
        .frequencies = frequencies,
        .sampleRate = sweep->applied().sampleRate,
        .captureLength = 2048,
    };
    Success(sweep->start(request), "start cross-band sweep");
    U64 captures = 0;
    const auto deadline = Clock::now() + 15s;
    Success(sweep->run([&] { return Clock::now() < deadline; }, [&](const auto& capture) {
        Require(capture.hop == captures % frequencies.size(), "cross-band hop mismatch");
        const auto& applied = sweep->applied();
        GainRange(applied.gainRange);
        const auto& expected = ranges[capture.hop];
        Require(std::abs(applied.gainRange->minimum - expected.minimum) < 1e-6 &&
                std::abs(applied.gainRange->maximum - expected.maximum) < 1e-6,
                "sweep/stream gain-range mismatch");
        Require(Near(applied.gain, gains[capture.hop]), "cross-band applied gain mismatch");
        if (captures < frequencies.size()) {
            jst::fmt::print("  {:.3f} MHz: gain range [{:.1f}, {:.1f}], applied gain {:.1f}\n",
                            capture.frequency / 1e6, applied.gainRange->minimum,
                            applied.gainRange->maximum, applied.gain);
        }
        return ++captures < frequencies.size() * 2;
    }), "capture cross-band sweep");
    Require(captures == frequencies.size() * 2, "cross-band sweep stalled");
    jst::fmt::print("  cross-band sweep: {} captures, matching stream gain ranges and clamped gain\n", captures);
}

void SweepRestarts(const Device::Info& info) {
    auto sweep = OpenSweep(info);
    const auto base = Settings(sweep->capabilities());
    const F64 lowRate = Rates(sweep->capabilities()).front();
    Sweep::Settings settings{
        .sampleRate = lowRate,
        .antenna = base.antenna,
        .automaticGain = false,
    };
    for (const auto rate : {lowRate, base.sampleRate}) {
        settings.sampleRate = rate;
        Success(sweep->configure(settings), "configure sweep restart rate");
        const Sweep::Request request{
            .frequencies = {base.frequency, base.frequency + lowRate},
            .sampleRate = sweep->applied().sampleRate,
            .captureLength = 2048,
        };
        for (U64 restart = 0; restart < 3; ++restart) {
            Success(sweep->start(request), "start/restart sweep");
            U64 captures = 0;
            const auto deadline = Clock::now() + 10s;
            Success(sweep->run([&] { return Clock::now() < deadline; }, [&](const auto& capture) {
                Require(capture.hop == captures % request.frequencies.size(), "restart hop mismatch");
                Require(capture.samples.size() == request.captureLength, "short restart capture");
                return ++captures < 6;
            }), "capture after sweep restart");
            Require(captures == 6, "sweep restart stalled");
            jst::fmt::print("  sweep restart {} at {:.3f} MS/s: {} captures\n",
                            restart + 1, rate / 1e6, captures);
        }
    }
}

void MultiChannelRx(const Device::Info& info) {
    auto stream = OpenStream(info);
    const auto& caps = stream->capabilities();
    if (caps.receiveChannels < 2) {
        jst::fmt::print("[SKIP] multi-channel RX: device has one receive channel\n");
        return;
    }
    const bool supportsBelow30MHz = FrequencyBand(caps).minimum < 30.0e6;
    auto settings = Settings(caps);
    settings.sampleRate = 2.0e6;
    settings.receiveChannels = 2;
    settings.automaticGain = false;
    settings.gain = 15.0;
    Success(stream->start(settings), "start multi-channel RX");
    std::array<CF32, 16384> first;
    std::array<CF32, 16384> second;
    std::array<std::span<std::byte>, 2> destinations{std::as_writable_bytes(std::span(first)),
                                                     std::as_writable_bytes(std::span(second))};
    const auto receive = [&](const std::string& stage) {
        U64 count = 0;
        U64 gaps = 0;
        U64 lost = 0;
        std::optional<U64> expected;
        const auto begin = Clock::now();
        const auto deadline = begin + 1s;
        while (Clock::now() < deadline) {
            const auto capture = stream->readChannels(destinations, 100ms);
            if (capture.status == Device::Status::Timeout) {
                continue;
            }
            if (capture.status == Device::Status::Discontinuity) {
                ++gaps;
                lost += capture.lost;
                expected.reset();
                continue;
            }
            Require(capture.status == Device::Status::Samples,
                    "multi-channel RX read failed");
            Require(capture.count > 0 && capture.count <= first.size(),
                    "invalid multi-channel RX count");
            Require(info.driver == "soapy" || capture.timestamp.has_value(),
                    "multi-channel RX timestamp missing");
            Require(!expected || !capture.timestamp || *expected == *capture.timestamp,
                    "multi-channel RX timestamp discontinuity");
            Require(capture.generation == stream->generation(),
                    "stale multi-channel RX generation");
            Require(Near(capture.frequency, stream->applied().frequency),
                    "stale multi-channel RX frequency");
            Require(Near(capture.sampleRate, stream->applied().sampleRate),
                    "stale multi-channel RX rate");
            const auto finite = [](const CF32 value) {
                return std::isfinite(value.real()) && std::isfinite(value.imag());
            };
            Require(std::all_of(first.begin(), first.begin() + capture.count, finite) &&
                    std::all_of(second.begin(), second.begin() + capture.count, finite),
                    "invalid multi-channel RX IQ");
            if (capture.timestamp) {
                expected = *capture.timestamp + capture.count;
            }
            count += capture.count;
        }
        const F64 seconds = std::chrono::duration<F64>(Clock::now() - begin).count();
        const F64 rate = count / seconds;
        jst::fmt::print(
            "  {}: {:.3f} / {:.3f} MS/s per channel, {} gaps, {} lost samples\n", stage,
            rate / 1e6, stream->applied().sampleRate / 1e6, gaps, lost);
        Require(count > 0 && Near(rate, stream->applied().sampleRate, RateTolerance),
                "multi-channel RX throughput is outside tolerance");
        Require(gaps <= static_cast<U64>(std::max(1.0, GapsPerSecond * seconds)),
                "excessive multi-channel RX gaps");
        Require(static_cast<F64>(lost) / count <= LostFraction,
                "excessive multi-channel RX sample loss");
    };
    receive("multi-channel RX start");
    settings.gain = 30.0;
    Success(stream->update(settings), "change multi-channel RX gain");
    Require(stream->applied().gain ==
                stream->resolveGain(settings.gain, stream->applied().gainRange),
            "multi-channel RX gain readback mismatch");
    receive("multi-channel RX manual gain");
    settings.channelGains = {settings.gain, settings.gain + 6.0};
    Success(stream->update(settings), "apply multi-channel RX gain per receiver");
    Require(stream->applied().channelGains.size() == 2 &&
                stream->applied().channelGains[0] ==
                    stream->resolveGain(settings.channelGains[0], stream->applied().gainRange) &&
                stream->applied().channelGains[1] ==
                    stream->resolveGain(settings.channelGains[1], stream->applied().gainRange),
            "multi-channel RX gain per receiver readback mismatch");
    receive("multi-channel RX gain per receiver");
    if (caps.automaticGain) {
        settings.automaticGain = true;
        Success(stream->update(settings), "enable multi-channel RX automatic gain");
        Require(stream->applied().automaticGain, "multi-channel RX automatic gain not applied");
        receive("multi-channel RX automatic gain");
        settings.automaticGain = false;
        Success(stream->update(settings), "restore multi-channel RX manual gain");
    } else {
        jst::fmt::print("  [SKIP] multi-channel RX AGC is not supported\n");
    }
    settings.frequency += 1.0e6;
    Success(stream->update(settings), "retune multi-channel RX");
    receive("multi-channel RX retune");
    settings.sampleRate = 4.0e6;
    Success(stream->update(settings), "change multi-channel RX rate");
    receive("multi-channel RX sample-rate change");
    Success(stream->start(settings), "restart multi-channel RX");
    receive("multi-channel RX restart");
    if (info.driver == "bladerf") {
        auto overBudget = settings;
        overBudget.sampleRate = 60.0e6;
        Require(stream->update(overBudget) != Result::SUCCESS,
                "multi-channel RX update accepted a total rate above the USB budget");
        receive("multi-channel RX survived over-budget rejection");
        Require(stream->start(overBudget) != Result::SUCCESS,
                "multi-channel RX accepted a total rate above the USB budget");
    }
    if (info.driver == "limesdr" && supportsBelow30MHz) {
        auto belowMin = settings;
        belowMin.frequency = 25.0e6;
        Require(stream->update(belowMin) != Result::SUCCESS,
                "LimeSDR 2-RX accepted frequency below 30 MHz");
        receive("LimeSDR 2-RX survived <30 MHz rejection");
        auto singleLow = settings;
        singleLow.receiveChannels = 1;
        singleLow.channelGains.clear();
        singleLow.sampleRate = 2.0e6;
        singleLow.frequency = 25.0e6;
        Success(stream->update(singleLow), "LimeSDR 2-RX -> 1-RX <30 MHz transition");
        Applied(*stream, singleLow);
        Receive(*stream, 1s);
    }
}

void Recovery(const Device::Info& info) {
    for (U64 cycle = 0; cycle < 3; ++cycle) {
        {
            auto stream = OpenStream(info);
            const auto settings = Settings(stream->capabilities());
            Success(stream->start(settings), "start reopened stream");
            Applied(*stream, settings);
            Receive(*stream, 1s);
            Success(stream->start(settings), "restart reopened stream");
            Receive(*stream, 1s);
        }
        {
            auto sweep = OpenSweep(info);
            const auto base = Settings(sweep->capabilities());
            const Sweep::Settings settings{
                .sampleRate = base.sampleRate,
                .antenna = base.antenna,
                .automaticGain = false,
            };
            Success(sweep->configure(settings), "configure reopened sweep");
            const Sweep::Request request{
                .frequencies = {base.frequency},
                .sampleRate = sweep->applied().sampleRate,
                .captureLength = 2048,
            };
            for (U64 restart = 0; restart < 2; ++restart) {
                Success(sweep->start(request), "start/restart reopened sweep");
                bool captured = false;
                const auto deadline = Clock::now() + 5s;
                Success(sweep->run([&] { return Clock::now() < deadline; }, [&](const auto& capture) {
                    Require(capture.samples.size() == request.captureLength, "short recovery capture");
                    captured = true;
                    return false;
                }), "run reopened sweep");
                Require(captured, "reopened sweep stalled");
            }
        }
        jst::fmt::print("  close/reopen cycle {} passed\n", cycle + 1);
    }
}

void DiscoveryEdgeCases(const std::vector<Device::Info>& devices) {
    std::unique_ptr<Stream> stream;
    std::unique_ptr<Sweep> sweep;
    Require(Stream::Open("not-a-selector", stream) == Result::ERROR && !stream,
            "malformed stream selector did not return ERROR");
    Require(Stream::Open("driver=rtlsdr,unknown=1,serial=0", stream) == Result::ERROR && !stream,
            "unknown key in stream selector did not return ERROR");
    Require(Sweep::Open("not-a-selector", sweep) == Result::ERROR && !sweep,
            "malformed sweep selector did not return ERROR");
    Require(Sweep::Open("driver=rtlsdr,unknown=1,serial=0", sweep) == Result::ERROR && !sweep,
            "unknown key in sweep selector did not return ERROR");
    Require(Stream::Open("driver=__unknown_driver__,serial=0000", stream) != Result::SUCCESS && !stream,
            "unknown driver selector unexpectedly succeeded");
    if (!devices.empty()) {
        const auto missing = jst::fmt::format("driver={},serial=__nonexistent_serial_9999__",
                                              devices.front().driver);
        Require(Stream::Open(missing, stream) == Result::INCOMPLETE && !stream,
                "missing stream serial did not return INCOMPLETE");
        Require(Sweep::Open(missing, sweep) == Result::INCOMPLETE && !sweep,
                "missing sweep serial did not return INCOMPLETE");
    }
}

void ConfigValidation(const Device::Info& info) {
    auto stream = OpenStream(info);
    const auto& caps = stream->capabilities();
    const auto valid = Settings(caps);
    Success(stream->start(valid), "start validation stream");
    Applied(*stream, valid);
    Receive(*stream, 500ms);
    const auto beforeGen = stream->generation();

    const auto reject = [&](const std::string& label, Stream::Settings bad) {
        const auto res = stream->update(bad);
        Require(res == Result::ERROR,
                jst::fmt::format("invalid {} did not return ERROR", label));
        Require(stream->generation() == beforeGen,
                jst::fmt::format("invalid {} mutated stream generation", label));
    };

    {
        auto bad = valid;
        bad.frequency = std::numeric_limits<F64>::quiet_NaN();
        reject("NaN frequency", bad);
    }
    {
        auto bad = valid;
        bad.frequency = std::numeric_limits<F64>::infinity();
        reject("+Inf frequency", bad);
    }
    {
        auto bad = valid;
        bad.frequency = -1.0;
        reject("negative frequency", bad);
    }
    {
        auto bad = valid;
        bad.sampleRate = std::numeric_limits<F64>::quiet_NaN();
        reject("NaN sampleRate", bad);
    }
    {
        auto bad = valid;
        bad.sampleRate = 0.0;
        reject("zero sampleRate", bad);
    }
    {
        auto bad = valid;
        bad.bandwidth = -1.0;
        reject("negative bandwidth", bad);
    }
    {
        auto bad = valid;
        bad.gain = std::numeric_limits<F64>::quiet_NaN();
        reject("NaN gain", bad);
    }
    {
        auto bad = valid;
        bad.settlingTime = std::numeric_limits<F64>::quiet_NaN();
        reject("NaN settlingTime", bad);
    }
    if (caps.receiveChannels > 1) {
        auto bad = valid;
        bad.channelGains = {10.0, std::numeric_limits<F64>::quiet_NaN()};
        reject("NaN channelGains", bad);
    }
    {
        auto bad = valid;
        bad.receiveChannels = 0;
        reject("zero receiveChannels", bad);
    }
    {
        auto bad = valid;
        bad.format = DataType::F32;
        reject("unsupported format F32", bad);
    }
    {
        auto bad = valid;
        bad.antenna = "__invalid_antenna_name__";
        reject("unknown antenna", bad);
    }
    if (caps.receiveChannels == 1) {
        auto bad = valid;
        bad.channelGains = {10.0};
        reject("channelGains on single-channel device", bad);
    }

    // Stream must still be healthy and delivering valid samples after all rejections.
    Applied(*stream, valid);
    Receive(*stream, 500ms);
    jst::fmt::print("  rejected all invalid configs without mutating running stream\n");
}

void ModuleLifecycle(const Device::Info& info) {
    const auto implementations = Registry::ListAvailableModules("sdr");
    Require(!implementations.empty(), "no registered sdr module implementation");
    const auto& impl = implementations.front();
    std::shared_ptr<Module> module;
    Success(Registry::BuildModule("sdr", impl.device, impl.runtime, impl.provider, module),
            "build sdr module");
    Require(module != nullptr, "BuildModule returned null");

    Device::Capabilities caps;
    {
        auto probe = OpenStream(info);
        caps = probe->capabilities();
    }
    const auto base = Settings(caps);
    const auto band = FrequencyBand(caps);

    Modules::Sdr config;
    config.deviceString = info.selector();
    config.antenna = base.antenna;
    config.channels = 1;
    config.frequency = base.frequency;
    config.sampleRate = static_cast<F32>(base.sampleRate);
    config.bandwidth = 0.0f;
    config.sampleFormat = "CF32";
    config.automaticGain = false;
    config.manualGain = 20.0f;
    config.biasTee = false;
    config.numberOfBatches = 4;
    config.numberOfTimeSamples = 4096;

    struct Cleanup {
        std::shared_ptr<Module> m;
        bool destroyed = false;
        ~Cleanup() {
            if (m && !destroyed) {
                (void)m->destroy();
            }
        }
    } cleanup{module};

    Success(module->create("hil-sdr", config, {}), "create sdr module");
    std::this_thread::sleep_for(300ms);

    // Live in-place reconfigure (must return SUCCESS, not RECREATE)
    const F64 newFreq = std::round(band.minimum + (band.maximum - band.minimum) * 0.65);
    Require(module->reconfigure({{"frequency", newFreq}}) == Result::SUCCESS,
            "module live frequency reconfigure did not return SUCCESS");
    Require(module->reconfigure({{"manualGain", 15.0f}}) == Result::SUCCESS,
            "module live manualGain reconfigure did not return SUCCESS");
    if (caps.automaticGain) {
        Require(module->reconfigure({{"automaticGain", true}}) == Result::SUCCESS,
                "module live automaticGain on did not return SUCCESS");
        Require(module->reconfigure({{"automaticGain", false}}) == Result::SUCCESS,
                "module live automaticGain off did not return SUCCESS");
    }

    // Structural changes must request RECREATE
    Require(module->reconfigure({{"numberOfBatches", U64{8}}}) == Result::RECREATE,
            "module numberOfBatches change did not return RECREATE");
    Require(module->reconfigure({{"deviceString", std::string("driver=none,serial=0")}}) == Result::RECREATE,
            "module deviceString change did not return RECREATE");
    for (const auto& fmt : caps.formats) {
        if (fmt.type != DataType::CF32) {
            const std::string fmtName = jst::fmt::format("{}", fmt.type);
            Require(module->reconfigure({{"sampleFormat", fmtName}}) == Result::RECREATE,
                    "module sampleFormat change did not return RECREATE");
            break;
        }
    }

    // Invalid reconfigure must return ERROR and leave module alive
    Require(module->reconfigure({{"bandwidth", -1.0f}}) == Result::ERROR,
            "module negative bandwidth reconfigure did not return ERROR");

    // Verify receiver thread stays alive and produces fresh frames after rejected reconfigure
    auto runtime = std::dynamic_pointer_cast<NativeCpuRuntimeContext>(module->context()->runtime());
    Require(runtime != nullptr, "module runtime is not NativeCpuRuntimeContext");
    const U64 targetFrames = config.numberOfBatches + config.bufferMultiplier + 2;
    U64 deliveredFrames = 0;
    const auto liveDeadline = Clock::now() + 3s;
    while (deliveredFrames < targetFrames && Clock::now() < liveDeadline) {
        const auto step = runtime->computeSubmit();
        Require(step != Result::ERROR && step != Result::FATAL,
                "module computeSubmit failed after rejected reconfigure");
        if (step == Result::SUCCESS) {
            ++deliveredFrames;
        } else {
            std::this_thread::sleep_for(2ms);
        }
    }
    Require(deliveredFrames >= targetFrames,
            "module stopped producing fresh samples after rejected reconfigure");

    const auto t0 = Clock::now();
    Success(module->destroy(), "destroy sdr module");
    cleanup.destroyed = true;
    const F64 destroySec = std::chrono::duration<F64>(Clock::now() - t0).count();
    jst::fmt::print("  SdrImpl live/RECREATE/ERROR checks passed; destroy() took {:.3f} s\n", destroySec);
    Require(destroySec < 3.0, "module destroy() exceeded 3s latency bound");
}

}

int main(const int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    JST_LOG_SET_DEBUG_LEVEL(2);
    JST_LOG_COLOR(false);
    bool soapyOnly = false;
    bool allDrivers = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--soapy") {
            soapyOnly = true;
        } else if (arg == "--all-drivers") {
            allDrivers = true;
        } else {
            jst::fmt::print("Unknown argument '{}'. Supported flags: --soapy, --all-drivers\n",
                            arg);
            return 2;
        }
    }
    if (soapyOnly) {
        std::vector<Device::Driver> filtered;
        for (const auto& driver : Device::Drivers()) {
            if (driver.name == "soapy") {
                filtered.push_back(driver);
            }
        }
        Device::Override(std::move(filtered));
    }
    jst::fmt::print("SDR hardware checks: +/-30% throughput, per-rate gap limits, <=1% combined loss, "
                    "full-buffer IQ checks, strict live/restart generation invariants.\n"
                    "Loss counters and applied readbacks have driver-specific coverage; this is not "
                    "an independent RF freshness or lossless-FFT proof.\n");
    Results results;
    std::vector<Device::Info> devices;
    results.run("discovery", [&] { devices = Device::List(true, soapyOnly || allDrivers); });
    results.run("discovery edge cases", [&] { DiscoveryEdgeCases(devices); });
    for (const auto& driver : Device::Drivers()) {
        if (std::none_of(devices.begin(), devices.end(), [&](const auto& info) {
            return info.driver == driver.name;
        })) {
            jst::fmt::print("[SKIP] {}: no connected device\n", driver.name);
        }
    }
    if (devices.empty()) {
        jst::fmt::print("[SKIP] No SDR hardware found\n");
        return results.failed ? 1 : 77;
    }
    std::set<std::string> selectors;
    for (const auto& info : devices) {
        jst::fmt::print("\nDEVICE {} [{}]\n", info.label, info.selector());
        std::vector<F64> rates;
        results.run("enumeration and capabilities", [&] {
            Require(!info.label.empty() && !info.serial.empty() && !info.driver.empty(),
                    "device label, serial or driver is missing");
            Require(selectors.insert(info.selector()).second, "duplicate device selector");
            {
                auto stream = OpenStream(info);
                rates = Rates(stream->capabilities(), &info);
                const auto settings = Settings(stream->capabilities());
                Success(stream->start(settings), "start capability check");
                Applied(*stream, settings);
            }
            auto sweep = OpenSweep(info);
            Capabilities(sweep->capabilities());
            const auto& firmware = sweep->capabilities().firmwareSweep;
            Require(!firmware || info.driver == "hackrf", "unexpected firmware sweep driver");
            if (firmware) {
                Require(firmware->layout && firmware->maxDwell > 0 && firmware->captureStep > 0 &&
                        firmware->maxCaptureLength >= firmware->captureBase &&
                        Device::Range::Contains(sweep->capabilities().sampleRateRanges,
                                                firmware->sampleRate), "invalid firmware capabilities");
            }
        });
        results.run("negative config validation", [&] { ConfigValidation(info); });
        for (const auto rate : rates) {
            results.run(jst::fmt::format("throughput {:.3f} MS/s", rate / 1e6),
                        [&] { Throughput(info, rate); });
        }
        results.run("streaming controls and restart", [&] { Controls(info); });
        results.run("SdrImpl module live/RECREATE lifecycle", [&] { ModuleLifecycle(info); });
        results.run("retune sweep and restart", [&] { Sweeps(info, Plan::Mode::Retune); });
        results.run("sweep/stream cross-band gain consistency", [&] { SweepGains(info); });
        results.run("low-rate sweep restart and rate recovery", [&] { SweepRestarts(info); });
        if (info.driver == "hackrf") {
            results.run("firmware sweep and restart", [&] { Sweeps(info, Plan::Mode::Firmware); });
        }
        results.run("multi-channel RX controls and restart", [&] { MultiChannelRx(info); });
        results.run("stream/sweep close and reopen", [&] { Recovery(info); });
    }
    jst::fmt::print("\nHardware results: {} passed, {} failed, {} devices\n",
                    results.passed, results.failed, devices.size());
    return results.failed ? 1 : 0;
}
