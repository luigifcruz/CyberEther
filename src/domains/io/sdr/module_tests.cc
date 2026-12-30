#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "domains/io/sdr/devices/device.hh"
#include "domains/io/sdr/devices/stream.hh"
#include "domains/io/sdr/devices/sweep.hh"
#include "domains/io/sdr/tools/capture_queue.hh"
#include "domains/io/sdr/tools/stream_access.hh"
#include "domains/io/sdr/tools/samples.hh"
#include "domains/io/sdr/tools/stream_buffer.hh"
#include "domains/io/sdr/tools/timestamp_filter.hh"
#include "flowgraph_fixture.hh"
#include "jetstream/domains/core/slice/module.hh"
#include "jetstream/domains/core/slice/block.hh"
#include "jetstream/domains/dsp/rational_resampler/module.hh"
#include "jetstream/domains/io/file_writer/module.hh"
#include "jetstream/domains/io/sdr/block.hh"
#include "jetstream/domains/io/sdr/module.hh"
#include "jetstream/memory/axis.hh"
#include "jetstream/module_context.hh"
#include "jetstream/platform.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime_context_native_cpu.hh"
#include "jetstream/scheduler_context.hh"
#include "module_impl.hh"
#include "scripted_radio.hh"

using namespace Jetstream;

namespace {

using namespace TestRadio;

template <typename T>
std::span<std::byte> Bytes(T&& samples) {
    return std::as_writable_bytes(std::span(samples));
}

struct ScriptedFlowgraph : ScriptedDrivers, FlowgraphFixture {};

// A hop sweep with trivial hardware, so the shared hop loop and settling run
// exactly as the adapters drive them.
class TestSweep : public Radio::Sweep::Retune {
 public:
    U64 configures = 0;

    TestSweep() {
        deviceCapabilities.frequencyRanges = {{10.0e6, 2000.0e6}};
        deviceCapabilities.sampleRateRanges = {{1.0e6, 20.0e6}};
    }

 protected:
    Result apply(const Settings& settings) override {
        ++configures;
        requestedSettings = settings;
        appliedSettings.sampleRate = settings.sampleRate;
        return Result::SUCCESS;
    }

    Result open() override {
        return Result::SUCCESS;
    }

    void close() override {}

    Result setAutomaticGain(const bool automaticGain) override {
        requestedSettings.automaticGain = automaticGain;
        return Result::SUCCESS;
    }

    Result setGain(const F64 gain) override {
        requestedSettings.gain = gain;
        return Result::SUCCESS;
    }
};

// A stream whose live tune or receive start can be failed.
class RestartStream final : public Radio::Stream {
 public:
    bool setterFails = false;
    bool configureFails = false;
    F64 openFailsAt = 0.0;
    bool streaming = false;
    U64 configures = 0;
    U64 opens = 0;

    RestartStream() {
        deviceCapabilities.frequencyRanges = {{10.0e6, 2000.0e6}};
        deviceCapabilities.sampleRateRanges = {{1.0e6, 20.0e6}};
    }

    Radio::Device::Capture read(std::span<std::byte> bytes,
                                const std::chrono::milliseconds) override {
        const std::span<CF32> samples{reinterpret_cast<CF32*>(bytes.data()),
                                      bytes.size() / sizeof(CF32)};
        if (!streaming) {
            return {.status = Radio::Device::Status::Failure};
        }
        return {.status = Radio::Device::Status::Samples, .count = samples.size(),
                .generation = generation()};
    }

 protected:
    Result apply(const Settings& settings) override {
        ++configures;
        if (configureFails) {
            return Result::ERROR;
        }
        requestedSettings = settings;
        appliedSettings.frequency = settings.frequency;
        appliedSettings.sampleRate = settings.sampleRate;
        return Result::SUCCESS;
    }

    Result open() override {
        ++opens;
        if (appliedSettings.sampleRate == openFailsAt) {
            return Result::ERROR;
        }
        nextGeneration();
        streaming = true;
        return Result::SUCCESS;
    }

    void close() override {
        streaming = false;
    }

    Result tune(const F64 frequency) override {
        if (setterFails) {
            return Result::ERROR;
        }
        requestedSettings.frequency = frequency;
        appliedSettings.frequency = frequency;
        return Result::SUCCESS;
    }

    Result setAutomaticGain(const bool automaticGain) override {
        requestedSettings.automaticGain = automaticGain;
        return Result::SUCCESS;
    }

    Result setGain(const F64 gain) override {
        requestedSettings.gain = gain;
        return Result::SUCCESS;
    }
};

// Restarts a timestamped stream on every hop, so the settling guard is
// discarded by the timestamp filter like the LimeSDR and bladeRF adapters.
class TimestampSweep final : public TestSweep {
 public:
    using Retune::capture;

    bool inactive = false;
    U64 reads = 0;
    U64 guardReads = 0;

 protected:
    Result tune(const U64 hop) override {
        tunedFrequency = sweepRequest.frequencies[hop];
        timestamp = 0;
        timestamps.restart(guard(), 0);
        nextGeneration();
        return Result::SUCCESS;
    }

    Radio::Device::Capture read(std::span<CF32> samples, const std::chrono::milliseconds timeout) override {
        ++reads;
        if (inactive) {
            std::this_thread::sleep_for(timeout);
            return {.status = Radio::Device::Status::Timeout};
        }
        const U64 count = samples.size();
        const auto decision = timestamps.accept(timestamp, count);
        timestamp += count;
        if (decision.status == Radio::Device::Status::Timeout) {
            ++guardReads;
        }
        const U64 first = timestamp - count + decision.skip;
        for (U64 i = 0; i < samples.size(); ++i) {
            samples[i] = CF32{static_cast<F32>(first + i), 0.0f};
        }
        return {.status = decision.status, .count = count - decision.skip,
                .generation = generation(), .timestamp = first,
                .epoch = timestamps.epoch(), .error = decision.error};
    }

 private:
    Radio::TimestampFilter timestamps;
    U64 timestamp = 0;
};

// Delivers a running sample counter, so a capture shows exactly which samples
// it kept. Reads listed in `lossAt` report a gap of `Lost` samples instead,
// reads in `staleAt` or all reads with `staleReads` deliver samples under the
// previous generation, and `emptyReads` returns samples without any data.
class CounterSweep final : public TestSweep {
 public:
    using Retune::capture;

    static constexpr U64 Lost = 7;

    U64 reads = 0;
    U64 readLimit = 40;
    bool emptyReads = false;
    bool staleReads = false;
    std::vector<U64> lossAt;
    std::vector<U64> staleAt;
    std::vector<F64> tunes;

 protected:
    Result tune(const U64 hop) override {
        const F64 frequency = sweepRequest.frequencies[hop];
        tunes.push_back(frequency);
        tunedFrequency = frequency;
        nextGeneration();
        return Result::SUCCESS;
    }

    Radio::Device::Capture read(std::span<CF32> samples, const std::chrono::milliseconds) override {
        const U64 index = reads++;
        if (std::find(lossAt.begin(), lossAt.end(), index) != lossAt.end()) {
            counter += Lost;
            return {.status = Radio::Device::Status::Discontinuity, .generation = generation(),
                    .lost = Lost};
        }
        if (emptyReads || staleReads) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (emptyReads) {
            return {.status = Radio::Device::Status::Samples, .generation = generation(),
                    .frequency = tunedFrequency};
        }
        const bool stale = staleReads ||
                           std::find(staleAt.begin(), staleAt.end(), index) != staleAt.end();
        const U64 count = std::min<U64>(samples.size(), readLimit);
        for (U64 i = 0; i < count; ++i) {
            samples[i] = CF32{static_cast<F32>(counter++), 0.0f};
        }
        return {.status = Radio::Device::Status::Samples, .count = count,
                .generation = generation() - (stale ? 1 : 0),
                .frequency = tunedFrequency};
    }

 private:
    U64 counter = 0;
};

// Models a callback adapter: a producer thread fills USB-sized transfers from
// the live tuner and delivers each one after it completes, so a transfer can
// straddle a retune or arrive after it. Hops retune exactly like the
// RTL-SDR, Airspy, and HackRF adapters.
class StreamingSweep final : public TestSweep {
 public:
    static constexpr U64 TransferSamples = 256;

    ~StreamingSweep() override {
        close();
    }

 protected:
    Result open() override {
        tuner = sweepRequest.frequencies.front();
        JST_CHECK(queue.resize(4 * TransferSamples));
        streamGeneration = nextGeneration();
        queue.reset(streamGeneration, guard(), tuner, appliedSettings.sampleRate);
        streaming = true;
        producer = std::thread([this] {
            std::vector<CF32> transfer(TransferSamples);
            while (streaming) {
                for (U64 i = 0; i < TransferSamples; ++i) {
                    transfer[i] = CF32{static_cast<F32>(tuner.load() / 1e6), 0.0f};
                    if (i == TransferSamples / 2) {
                        std::this_thread::yield();
                    }
                }
                std::this_thread::sleep_for(std::chrono::microseconds(20));
                queue.push(streamGeneration, TransferSamples,
                           [&](CF32* output, const U64 offset, const U64 count) {
                               std::copy_n(transfer.data() + offset, count, output);
                           });
            }
        });
        return Result::SUCCESS;
    }

    void close() override {
        streaming = false;
        if (producer.joinable()) {
            producer.join();
        }
        queue.close();
    }

    Result tune(const U64 hop) override {
        tunedFrequency = sweepRequest.frequencies[hop];
        tuner = tunedFrequency;
        streamGeneration = nextGeneration();
        queue.retune(streamGeneration, 1, guard(), tunedFrequency);
        return Result::SUCCESS;
    }

    Radio::Device::Capture read(std::span<CF32> samples, const std::chrono::milliseconds timeout) override {
        return queue.pop(samples, timeout);
    }

 private:
    Radio::CaptureQueue queue;
    std::thread producer;
    std::atomic<bool> streaming{false};
    std::atomic<F64> tuner{0.0};
    std::atomic<U64> streamGeneration{0};
};

class FifoStream final : public Radio::Stream {
 public:
    static constexpr U64 Backlog = 300;
    static constexpr U64 InFlight = 40;
    static constexpr U64 Margin = 64;

    explicit FifoStream(const Radio::Device::Info& info = {}) {
        deviceInfo = info;
        deviceCapabilities.frequencyRanges = {{10.0e6, 2000.0e6}};
        deviceCapabilities.sampleRateRanges = {{1.0e6, 20.0e6}};
    }

    Radio::Device::Capture read(std::span<std::byte> bytes,
                                const std::chrono::milliseconds) override {
        const std::span<CF32> samples{reinterpret_cast<CF32*>(bytes.data()),
                                      bytes.size() / sizeof(CF32)};
        const auto finish = [&](Radio::Device::Capture capture) {
            capture.generation = generation();
            capture.frequency = appliedSettings.frequency;
            capture.sampleRate = appliedSettings.sampleRate;
            capture.epoch = timestamps.epoch();
            return capture;
        };
        if (!streaming) {
            return finish({.status = Radio::Device::Status::Failure, .error = "stopped"});
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        while (const U64 pending = timestamps.pending()) {
            const U64 count = std::min<U64>(pending, samples.size());
            const auto decision = timestamps.accept(cursor, count);
            cursor += count;
            if (decision.status == Radio::Device::Status::Failure ||
                decision.status == Radio::Device::Status::Discontinuity) {
                return finish({.status = decision.status, .error = decision.error});
            }
        }
        const U64 start = cursor;
        cursor += samples.size();
        const auto decision = timestamps.accept(start, samples.size());
        if (decision.status != Radio::Device::Status::Samples) {
            return finish({.status = decision.status, .error = decision.error});
        }
        const U64 count = samples.size() - decision.skip;
        for (U64 i = 0; i < count; ++i) {
            const U64 timestamp = start + decision.skip + i;
            samples[i] = CF32{oscillatorAt(timestamp), static_cast<F32>(timestamp)};
        }
        return finish({.status = Radio::Device::Status::Samples, .count = count,
                       .timestamp = start + decision.skip});
    }

 protected:
    Result apply(const Settings& settings) override {
        requestedSettings = settings;
        appliedSettings.frequency = settings.frequency;
        appliedSettings.sampleRate = settings.sampleRate;
        segments = {{0, static_cast<F32>(settings.frequency / 1e6)}};
        return Result::SUCCESS;
    }

    Result open() override {
        cursor = 0;
        nextGeneration();
        timestamps.restart(guard(), 0);
        streaming = true;
        return Result::SUCCESS;
    }

    void close() override {
        streaming = false;
    }

    Result tune(const F64 frequency) override {
        const U64 latest = cursor + Backlog;
        segments.push_back({latest + InFlight, std::numeric_limits<F32>::quiet_NaN()});
        segments.push_back({latest + InFlight + guard(), static_cast<F32>(frequency / 1e6)});
        requestedSettings.frequency = frequency;
        appliedSettings.frequency = frequency;
        if (streaming) {
            nextGeneration();
            timestamps.retune(latest + Margin + guard());
        }
        return Result::SUCCESS;
    }

    Result setAutomaticGain(const bool automaticGain) override {
        requestedSettings.automaticGain = automaticGain;
        return Result::SUCCESS;
    }

    Result setGain(const F64 gain) override {
        requestedSettings.gain = gain;
        return Result::SUCCESS;
    }

 private:
    F32 oscillatorAt(const U64 timestamp) const {
        F32 value = segments.front().second;
        for (const auto& [start, frequency] : segments) {
            if (start <= timestamp) {
                value = frequency;
            }
        }
        return value;
    }

    Radio::TimestampFilter timestamps;
    std::vector<std::pair<U64, F32>> segments;
    U64 cursor = 0;
    bool streaming = false;
};

class CallbackStream final : public Radio::Stream {
 public:
    static constexpr U64 TransferSamples = 16;
    static constexpr U64 InFlightTransfers = 3;

    struct Transfer {
        U64 generation = 0;
        U64 lost = 0;
        std::vector<CF32> samples;
    };

    std::function<void()> between;
    bool failTune = false;
    U64 boundary = 0;

    CallbackStream() {
        deviceCapabilities.frequencyRanges = {{10.0e6, 2000.0e6}};
        deviceCapabilities.sampleRateRanges = {{1.0e6, 20.0e6}};
    }

    Transfer complete(const U64 lost = 0) {
        produced += lost;
        std::vector<CF32> samples;
        for (U64 i = 0; i < TransferSamples; ++i, ++produced) {
            samples.push_back(CF32{oscillatorAt(produced), static_cast<F32>(produced)});
        }
        return {.generation = streamGeneration, .lost = lost, .samples = std::move(samples)};
    }

    void deliver(const Transfer& transfer) {
        queue.push(transfer.generation, transfer.samples.size(),
                   [&](CF32* output, const U64 offset, const U64 count) {
                       std::copy_n(transfer.samples.data() + offset, count, output);
                   },
                   transfer.lost);
    }

    void callback(const U64 lost = 0) {
        deliver(complete(lost));
    }

    Radio::Device::Capture read(std::span<std::byte> samples,
                                const std::chrono::milliseconds timeout) override {
        return queue.pop(samples, timeout);
    }

 protected:
    Result apply(const Settings& settings) override {
        requestedSettings = settings;
        appliedSettings.frequency = settings.frequency;
        appliedSettings.sampleRate = settings.sampleRate;
        segments = {{produced, static_cast<F32>(settings.frequency / 1e6)}};
        return Result::SUCCESS;
    }

    Result open() override {
        JST_CHECK(queue.resize(16 * TransferSamples));
        streamGeneration = nextGeneration();
        queue.reset(streamGeneration, guard(), appliedSettings.frequency,
                    appliedSettings.sampleRate);
        streaming = true;
        return Result::SUCCESS;
    }

    void close() override {
        if (!streaming) {
            return;
        }
        streaming = false;
        queue.close();
    }

    Result tune(const F64 frequency) override {
        if (failTune) {
            return Result::ERROR;
        }
        boundary = produced + InFlightTransfers * TransferSamples;
        segments.push_back({boundary - TransferSamples / 2,
                            std::numeric_limits<F32>::quiet_NaN()});
        segments.push_back({boundary + guard(), static_cast<F32>(frequency / 1e6)});
        requestedSettings.frequency = frequency;
        appliedSettings.frequency = frequency;
        if (!streaming) {
            return Result::SUCCESS;
        }
        streamGeneration = nextGeneration();
        if (between) {
            between();
        }
        queue.retune(streamGeneration, InFlightTransfers, guard(), appliedSettings.frequency);
        return Result::SUCCESS;
    }

    Result setAutomaticGain(const bool automaticGain) override {
        requestedSettings.automaticGain = automaticGain;
        return Result::SUCCESS;
    }

    Result setGain(const F64 gain) override {
        requestedSettings.gain = gain;
        return Result::SUCCESS;
    }

 private:
    F32 oscillatorAt(const U64 timestamp) const {
        F32 value = segments.front().second;
        for (const auto& [start, frequency] : segments) {
            if (start <= timestamp) {
                value = frequency;
            }
        }
        return value;
    }

    Radio::CaptureQueue queue;
    std::vector<std::pair<U64, F32>> segments;
    std::atomic<U64> streamGeneration{0};
    U64 produced = 0;
    bool streaming = false;
};

struct SdrImplAccess : Modules::SdrImpl {
    static auto streamMember() {
        return &SdrImplAccess::stream;
    }

    static void pauseReceiver(Modules::SdrImpl& impl) {
        (impl.*&SdrImplAccess::streaming) = false;
        auto& receiver = impl.*&SdrImplAccess::receiver;
        if (receiver.joinable()) {
            receiver.join();
        }
    }
};

std::shared_ptr<Module> BuildSdrModule() {
    const auto implementations = Registry::ListAvailableModules("sdr");
    REQUIRE_FALSE(implementations.empty());
    const auto& implementation = implementations.front();
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("sdr", implementation.device, implementation.runtime,
                                  implementation.provider, module) == Result::SUCCESS);
    return module;
}

struct ModuleCleanup {
    std::shared_ptr<Module> module;

    ~ModuleCleanup() {
        if (module->state() == Module::State::CREATED) {
            static_cast<void>(module->destroy());
        }
    }
};

Modules::Sdr ScriptedConfig() {
    Modules::Sdr config;
    config.deviceString = Selector;
    config.frequency = 100.0e6f;
    config.sampleRate = 2.0e6f;
    config.numberOfBatches = 1;
    config.numberOfTimeSamples = 8;
    config.bufferMultiplier = 4;
    return config;
}

F32 AttributeOf(const Tensor& tensor, const std::string& key) {
    return std::any_cast<F32>(tensor.attribute(key));
}

std::shared_ptr<NativeCpuRuntimeContext> RuntimeOf(const std::shared_ptr<Module>& module) {
    auto runtime = std::dynamic_pointer_cast<NativeCpuRuntimeContext>(module->context()->runtime());
    REQUIRE(runtime != nullptr);
    return runtime;
}

}  // namespace

//
// Backend.
//

TEST_CASE("SDR selections round-trip and reject malformed identities",
          "[modules][sdr][backend][selection]") {
    const Radio::Device::Info info{.driver = "rtlsdr", .serial = "00000001", .label = "RTL"};
    REQUIRE(info.selector() == "driver=rtlsdr,serial=00000001");
    const auto parsed = Radio::Device::Selection::Parse(info.selector());
    REQUIRE(parsed);
    REQUIRE(parsed->matches(info));
    REQUIRE_FALSE(parsed->matches({.driver = "rtlsdr", .serial = "00000002"}));
    REQUIRE_FALSE(parsed->matches({.driver = "airspy", .serial = "00000001"}));

    const auto empty = Radio::Device::Selection::Parse("driver=hackrf,serial=");
    REQUIRE(empty);
    REQUIRE(empty->serial.empty());

    for (const auto* invalid : {"", "driver=rtlsdr", "serial=1", "driver=,serial=1",
                                "driver=rtlsdr,serial=1,serial=2", "driver=rtlsdr,index=0",
                                "driver=rtlsdr;serial=1", "rtlsdr"}) {
        INFO(invalid);
        REQUIRE_FALSE(Radio::Device::Selection::Parse(invalid));
    }
}

TEST_CASE("SDR device labels keep distinct devices with duplicate names",
          "[modules][sdr][backend][selection]") {
    const auto labeled = Radio::Device::Label({
        {.driver = "rtlsdr", .serial = "A", .label = "RTL"},
        {.driver = "rtlsdr", .serial = "B", .label = "RTL"},
        {.driver = "rtlsdr", .serial = "B", .label = "RTL"},
        {.driver = "hackrf", .serial = "C", .label = ""},
    });
    REQUIRE(labeled.size() == 4);
    REQUIRE(labeled[0].first == "RTL [A]");
    REQUIRE(labeled[1].first == "RTL [B]");
    REQUIRE(labeled[2].first == "RTL [B] #2");
    REQUIRE(labeled[3].first == "hackrf");
    REQUIRE(labeled[2].second.serial == "B");
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR opening selects exactly one connected device",
                 "[modules][sdr][backend][selection]") {
    std::unique_ptr<Radio::Stream> stream;

    REQUIRE(Radio::Stream::Open("not a selector", stream) == Result::ERROR);
    REQUIRE(Radio::Stream::Open("driver=missing,serial=A", stream) == Result::INCOMPLETE);
    REQUIRE(Radio::Stream::Open("driver=scripted,serial=B", stream) == Result::INCOMPLETE);
    REQUIRE(TestScript().opens == 0);

    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().devices = {{.serial = "A", .label = "One"}, {.serial = "A", .label = "Two"}};
    }
    REQUIRE(Radio::Stream::Open(Selector, stream) == Result::INCOMPLETE);
    REQUIRE(TestScript().opens == 0);

    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().devices = {{.serial = "B", .label = "Other"}, {.serial = "A", .label = "One"}};
    }
    REQUIRE(Radio::Stream::Open(Selector, stream) == Result::SUCCESS);
    REQUIRE(stream->info().serial == "A");
    REQUIRE(stream->info().driver == "scripted");
    REQUIRE(TestScript().opens == 1);

    stream.reset();
    TestScript().failAt = "open";
    REQUIRE(Radio::Stream::Open(Selector, stream) == Result::ERROR);
    REQUIRE(stream == nullptr);
}

TEST_CASE("SDR capture queues reject samples from previous generations",
          "[modules][sdr][backend][capture]") {
    Radio::CaptureQueue queue;
    REQUIRE(queue.resize(64) == Result::SUCCESS);
    std::vector<CF32> output(64);
    const auto fill = [](const F32 value) {
        return [value](CF32* data, U64, const U64 count) {
            std::fill_n(data, count, CF32{value, 0.0f});
        };
    };

    queue.reset(1, 0, 100.0e6, 2.0e6);
    queue.push(1, 4, fill(1.0f));

    // The tune completed: several pre-tune transfers still arrive afterwards.
    queue.reset(2, 0, 200.0e6, 2.0e6);
    for (int i = 0; i < 3; ++i) {
        queue.push(1, 8, fill(1.0f));
    }
    REQUIRE(queue.pop(output, std::chrono::milliseconds(1)).status == Radio::Device::Status::Timeout);

    queue.push(2, 4, fill(2.0f));
    const auto capture = queue.pop(output, std::chrono::milliseconds(1));
    REQUIRE(capture.status == Radio::Device::Status::Samples);
    REQUIRE(capture.count == 4);
    REQUIRE(capture.generation == 2);
    REQUIRE(capture.frequency == 200.0e6);
    REQUIRE(output[0] == CF32{2.0f, 0.0f});
}

TEST_CASE("SDR capture queues count the settling guard from the boundary",
          "[modules][sdr][backend][capture]") {
    Radio::CaptureQueue queue;
    REQUIRE(queue.resize(64) == Result::SUCCESS);
    std::vector<CF32> output(64);
    queue.reset(7, 10, 0.0, 1.0);
    U64 index = 0;
    const auto ramp = [&index](CF32* data, const U64 offset, const U64 count) {
        for (U64 i = 0; i < count; ++i) {
            data[i] = CF32{static_cast<F32>(offset + i + index), 0.0f};
        }
    };
    queue.push(7, 6, ramp);
    REQUIRE(queue.pop(output, std::chrono::milliseconds(1)).status == Radio::Device::Status::Timeout);
    index = 6;
    queue.push(7, 6, ramp);
    const auto capture = queue.pop(output, std::chrono::milliseconds(1));
    REQUIRE(capture.count == 2);
    REQUIRE(output[0] == CF32{10.0f, 0.0f});
    REQUIRE(output[1] == CF32{11.0f, 0.0f});
}

TEST_CASE("SDR capture queues report overflow and device loss in stream order",
          "[modules][sdr][backend][capture]") {
    Radio::CaptureQueue queue;
    REQUIRE(queue.resize(8) == Result::SUCCESS);
    std::vector<CF32> output(8);
    const auto fill = [](const F32 value) {
        return [value](CF32* data, U64, const U64 count) {
            std::fill_n(data, count, CF32{value, 0.0f});
        };
    };
    queue.reset(1, 0, 0.0, 1.0);
    queue.push(1, 6, fill(1.0f));
    queue.push(1, 6, fill(2.0f));
    queue.push(1, 2, fill(3.0f), 5);

    auto capture = queue.pop(output, std::chrono::milliseconds(1));
    REQUIRE(capture.status == Radio::Device::Status::Samples);
    REQUIRE(capture.count == 6);
    REQUIRE(output[0] == CF32{1.0f, 0.0f});

    capture = queue.pop(output, std::chrono::milliseconds(1));
    REQUIRE(capture.status == Radio::Device::Status::Discontinuity);
    REQUIRE(capture.lost == 11);

    capture = queue.pop(output, std::chrono::milliseconds(1));
    REQUIRE(capture.status == Radio::Device::Status::Samples);
    REQUIRE(capture.count == 2);
    REQUIRE(output[0] == CF32{3.0f, 0.0f});

    queue.fail(Radio::Device::Status::Disconnected, "unplugged");
    capture = queue.pop(output, std::chrono::milliseconds(1));
    REQUIRE(capture.status == Radio::Device::Status::Disconnected);
    REQUIRE(capture.error == "unplugged");

    queue.close();
    REQUIRE(queue.pop(output, std::chrono::milliseconds(1)).status == Radio::Device::Status::Failure);
    queue.push(1, 2, fill(4.0f));
    REQUIRE(queue.pop(output, std::chrono::milliseconds(1)).status == Radio::Device::Status::Failure);
}

TEST_CASE("SDR sample conversions normalize vendor formats",
          "[modules][sdr][backend][conversion]") {
    const U8 unsignedIq[] = {0, 255, 127, 128};
    std::vector<CF32> output(2);
    Radio::ConvertU8(unsignedIq, output.data(), 2);
    REQUIRE(output[0] == CF32{-1.0f, 1.0f});
    REQUIRE_THAT(output[1].real(), Catch::Matchers::WithinAbs(-0.5f / 127.5f, 1e-7));
    REQUIRE_THAT(output[1].imag(), Catch::Matchers::WithinAbs(0.5f / 127.5f, 1e-7));

    const I8 signedIq[] = {-128, 127, 0, 64};
    Radio::ConvertI8(signedIq, output.data(), 2);
    REQUIRE(output[0] == CF32{-1.0f, 127.0f / 128.0f});
    REQUIRE(output[1] == CF32{0.0f, 0.5f});

    const I16 q11[] = {-2048, 2047, 1024, -1};
    Radio::ConvertI16(q11, output.data(), 2, 2048.0f);
    REQUIRE(output[0] == CF32{-1.0f, 2047.0f / 2048.0f});
    REQUIRE(output[1] == CF32{0.5f, -1.0f / 2048.0f});
}

TEST_CASE("SDR sample conversions split interleaved channels in order",
          "[modules][sdr][backend][conversion][multi-channel]") {
    const std::array<I16, 12> raw{2047, -2048, 1024, -1024, 0, 204, -100, 512,
                                 -512, 256, 2048, 0};
    std::array<CF32, 3> first;
    std::array<CF32, 3> second;
    const std::array<CF32*, 2> outputs{first.data(), second.data()};
    Radio::ConvertI16Channels(raw.data(), outputs, 3, 2048.0f);
    REQUIRE(first[0] == CF32{2047.0f / 2048.0f, -1.0f});
    REQUIRE(second[0] == CF32{0.5f, -0.5f});
    REQUIRE(first[1] == CF32{0.0f, 204.0f / 2048.0f});
    REQUIRE(second[1] == CF32{-100.0f / 2048.0f, 0.25f});
    REQUIRE(first[2] == CF32{-0.25f, 0.125f});
    REQUIRE(second[2] == CF32{1.0f, 0.0f});
}

TEST_CASE("SDR settling guards round up at the actual capture rate",
          "[modules][sdr][backend][timing]") {
    REQUIRE(Radio::GuardSamples(5.0e-3, 2.0e6) == 10000);
    REQUIRE(Radio::GuardSamples(1.0e-3, 2.4e6) == 2400);
    REQUIRE(Radio::GuardSamples(1.0e-6, 2.5e6) == 3);
    REQUIRE(Radio::GuardSamples(0.0, 2.0e6) == 0);
    const U64 invalid = std::numeric_limits<U64>::max();
    REQUIRE(Radio::GuardSamples(-1.0, 2.0e6) == invalid);
    REQUIRE(Radio::GuardSamples(std::numeric_limits<F64>::quiet_NaN(), 2.0e6) == invalid);
    REQUIRE(Radio::GuardSamples(std::numeric_limits<F32>::max() / 1e3, 2.0e6) == invalid);
    REQUIRE(Radio::GuardSamples(std::numeric_limits<F64>::max(), 2.0e6) == invalid);
    REQUIRE(Radio::GuardSamples(1.0, 0.0) == invalid);
    REQUIRE(Radio::GuardSamples(0.0, std::numeric_limits<F64>::infinity()) == invalid);

    const F64 limit = static_cast<F64>(invalid);
    const F64 below = std::nextafter(limit, 0.0);
    REQUIRE(Radio::GuardSamples(limit, 1.0) == invalid);
    REQUIRE(Radio::GuardSamples(below, 1.0) == static_cast<U64>(below));
}

TEST_CASE("SDR stream updates restore setter and receive-start failures",
          "[modules][sdr][backend][lifecycle]") {
    const Radio::Stream::Settings previous{.frequency = 100.0e6, .sampleRate = 20.0e6,
                                           .settlingTime = 0.002};
    RestartStream stream;
    REQUIRE(stream.start(previous) == Result::SUCCESS);
    auto next = previous;
    next.frequency = 200.0e6;
    bool restored = true;
    SECTION("setter failure") {
        stream.setterFails = true;
    }
    SECTION("receive-start failure") {
        next.sampleRate = 10.0e6;
        stream.openFailsAt = next.sampleRate;
    }
    SECTION("restoration also fails") {
        stream.setterFails = true;
        stream.configureFails = true;
        restored = false;
    }
    SECTION("restored receive-start fails") {
        stream.setterFails = true;
        stream.openFailsAt = previous.sampleRate;
        restored = false;
    }
    SECTION("success does not reapply all settings") {
        REQUIRE(stream.update(next) == Result::SUCCESS);
        REQUIRE(stream.configures == 1);
        REQUIRE(stream.opens == 1);
        REQUIRE(stream.applied().frequency == 200.0e6);
        REQUIRE(stream.streaming);
        return;
    }
    const U64 generation = stream.generation();
    REQUIRE(stream.update(next) == (restored ? Result::ERROR : Result::FATAL));
    REQUIRE(stream.settings().frequency == previous.frequency);
    REQUIRE(stream.applied().frequency == previous.frequency);
    REQUIRE(stream.applied().sampleRate == previous.sampleRate);
    REQUIRE(stream.streaming == restored);
    if (restored) {
        REQUIRE(stream.generation() > generation);
        std::vector<CF32> samples(16);
        REQUIRE(stream.read(Bytes(samples), std::chrono::milliseconds(100)).status ==
                Radio::Device::Status::Samples);
    }
}

TEST_CASE("SDR generic hop capture budgets elapsed settling time instead of guard reads",
          "[modules][sdr][backend][capture][lime]") {
    F64 guard = 0.002;
    U64 length = 200;
    bool cancel = false;
    bool inactive = false;
    SECTION("100 kHz bins and a 2 ms guard") {}
    SECTION("10 kHz bins and a 5 ms override") {
        guard = 0.005;
        length = 2000;
    }
    SECTION("cancellation during guard discard") {
        cancel = true;
    }
    SECTION("real inactivity still times out") {
        inactive = true;
    }
    TimestampSweep sweep;
    REQUIRE(sweep.configure({.sampleRate = 20.0e6, .settlingTime = guard}) == Result::SUCCESS);
    REQUIRE(sweep.start({.frequencies = {101.0e6}, .sampleRate = 20.0e6,
                         .captureLength = length}) == Result::SUCCESS);
    sweep.inactive = inactive;
    std::vector<CF32> samples(length);
    Radio::Sweep::Capture capture;
    U64 segments = 0;
    const auto result = sweep.capture(0, samples, segments, capture, [&] {
        return !cancel || sweep.reads < 30;
    });
    if (cancel) {
        REQUIRE(result == Result::YIELD);
        REQUIRE(sweep.reads == 30);
    } else if (inactive) {
        REQUIRE(result == Result::TIMEOUT);
    } else {
        REQUIRE(result == Result::SUCCESS);
        REQUIRE(sweep.guardReads > 21);
        REQUIRE(capture.samples.front().real() == static_cast<F32>(Radio::GuardSamples(guard, 20.0e6)));
        REQUIRE(capture.samples.size() == length);
    }
}

TEST_CASE("SDR capture queues retune a running stream without keeping pre-retune samples",
          "[modules][sdr][backend][capture][retune]") {
    Radio::CaptureQueue queue;
    REQUIRE(queue.resize(64) == Result::SUCCESS);
    std::vector<CF32> output(64);
    const auto fill = [](const F32 value) {
        return [value](CF32* data, U64, const U64 count) {
            std::fill_n(data, count, CF32{value, 0.0f});
        };
    };
    const auto ramp = [](CF32* data, const U64 offset, const U64 count) {
        for (U64 i = 0; i < count; ++i) {
            data[i] = CF32{static_cast<F32>(offset + i), 0.0f};
        }
    };

    queue.reset(1, 0, 100.0e6, 2.0e6);
    queue.push(1, 8, fill(1.0f));
    REQUIRE(queue.pop(std::span(output).first(3), std::chrono::milliseconds(1)).count == 3);

    // The partly consumed transfer and everything queued behind it are gone.
    queue.push(1, 8, fill(1.0f));
    queue.retune(2, 1, 4, 200.0e6);
    REQUIRE(queue.pop(output, std::chrono::milliseconds(1)).status == Radio::Device::Status::Timeout);

    // A callback that loaded the old generation is rejected, and the first
    // accepted transfer may straddle the change, so it is dropped whole.
    queue.push(1, 8, fill(1.0f));
    queue.push(2, 8, fill(1.0f));
    REQUIRE(queue.pop(output, std::chrono::milliseconds(1)).status == Radio::Device::Status::Timeout);

    // The settling guard is counted from the next transfer.
    queue.push(2, 6, ramp);
    auto capture = queue.pop(output, std::chrono::milliseconds(1));
    REQUIRE(capture.status == Radio::Device::Status::Samples);
    REQUIRE(capture.count == 2);
    REQUIRE(capture.generation == 2);
    REQUIRE(capture.frequency == 200.0e6);
    REQUIRE(capture.sampleRate == 2.0e6);
    REQUIRE(output[0] == CF32{4.0f, 0.0f});

    // Loss reported before the retune never reaches the new hop.
    queue.push(2, 70, fill(2.0f));
    queue.retune(3, 0, 0, 300.0e6);
    queue.push(3, 4, fill(3.0f));
    capture = queue.pop(output, std::chrono::milliseconds(1));
    REQUIRE(capture.status == Radio::Device::Status::Samples);
    REQUIRE(output[0] == CF32{3.0f, 0.0f});

    // A dead stream stays dead, and a stopped stream stays stopped.
    queue.fail(Radio::Device::Status::Disconnected, "unplugged");
    queue.retune(4, 0, 0, 400.0e6);
    queue.push(4, 4, fill(4.0f));
    REQUIRE(queue.pop(output, std::chrono::milliseconds(1)).status == Radio::Device::Status::Disconnected);
    queue.reset(5, 0, 500.0e6, 2.0e6);
    queue.close();
    queue.retune(6, 0, 0, 600.0e6);
    queue.push(6, 4, fill(6.0f));
    REQUIRE(queue.pop(output, std::chrono::milliseconds(1)).status == Radio::Device::Status::Failure);
}

TEST_CASE("SDR sweeps retune a running stream and never label earlier samples with a hop",
          "[modules][sdr][backend][capture][retune]") {
    StreamingSweep sweep;
    REQUIRE(sweep.configure({.sampleRate = 2.0e6, .settlingTime = 0.0}) == Result::SUCCESS);
    REQUIRE(sweep.start({.frequencies = {100.0e6, 200.0e6, 300.0e6, 400.0e6},
                         .sampleRate = 2.0e6, .captureLength = 64, .dwell = 2}) ==
            Result::SUCCESS);

    U64 captures = 0;
    U64 mislabeled = 0;
    std::vector<U64> hops;
    REQUIRE(sweep.run([] { return true; }, [&](const Radio::Sweep::Capture& capture) {
        for (const auto& sample : capture.samples) {
            if (sample.real() != static_cast<F32>(capture.frequency / 1e6)) {
                ++mislabeled;
            }
        }
        hops.push_back(capture.hop);
        return ++captures < 200;
    }) == Result::SUCCESS);

    REQUIRE(mislabeled == 0);
    REQUIRE(sweep.configures == 1);
    REQUIRE(hops.size() == 200);
    for (U64 i = 0; i < hops.size(); ++i) {
        REQUIRE(hops[i] == i % 4);
    }
    REQUIRE(sweep.statistics().failedHops == 0);
}

TEST_CASE("SDR hop captures keep finished dwell segments across local loss",
          "[modules][sdr][backend][capture][dwell]") {
    CounterSweep sweep;
    REQUIRE(sweep.configure({.sampleRate = 2.0e6}) == Result::SUCCESS);
    REQUIRE(sweep.start({.frequencies = {100.0e6, 101.0e6}, .sampleRate = 2.0e6,
                         .captureLength = 100, .dwell = 3}) == Result::SUCCESS);
    U64 failedHops = 0;
    U64 tunes = 1;
    U64 resumeAt = 120 + CounterSweep::Lost;
    SECTION("a gap inside the second segment only repeats that segment") {
        sweep.lossAt = {3};
    }
    SECTION("a failed hop is retuned in place and keeps the first segment") {
        for (U64 read = 3; read < 12; ++read) {
            sweep.lossAt.push_back(read);
        }
        failedHops = 1;
        tunes = 2;
        resumeAt = 120 + 9 * CounterSweep::Lost;
    }

    std::vector<F32> kept;
    REQUIRE(sweep.run([] { return true; }, [&](const Radio::Sweep::Capture& capture) {
        REQUIRE(capture.hop == 0);
        for (const auto& sample : capture.samples) {
            kept.push_back(sample.real());
        }
        return false;
    }) == Result::SUCCESS);

    REQUIRE(kept.size() == 300);
    for (U64 i = 0; i < 100; ++i) {
        REQUIRE(kept[i] == static_cast<F32>(i));
    }
    for (U64 i = 100; i < 300; ++i) {
        REQUIRE(kept[i] == static_cast<F32>(resumeAt + i - 100));
    }
    REQUIRE(sweep.statistics().failedHops == failedHops);
    REQUIRE(sweep.tunes == std::vector<F64>(tunes, 100.0e6));
    REQUIRE(sweep.configures == 1);
}

TEST_CASE("SDR hop captures never bridge an FFT across samples of another generation",
          "[modules][sdr][backend][capture][dwell]") {
    CounterSweep sweep;
    REQUIRE(sweep.configure({.sampleRate = 2.0e6}) == Result::SUCCESS);
    REQUIRE(sweep.start({.frequencies = {100.0e6}, .sampleRate = 2.0e6,
                         .captureLength = 100, .dwell = 3}) == Result::SUCCESS);
    // The stale read arrives 20 samples into the second FFT.
    sweep.staleAt = {3};

    std::vector<CF32> samples(300);
    U64 segments = 0;
    Radio::Sweep::Capture capture;
    REQUIRE(sweep.capture(0, samples, segments, capture, [] { return true; }) ==
            Result::SUCCESS);
    for (U64 i = 0; i < 100; ++i) {
        REQUIRE(samples[i].real() == static_cast<F32>(i));
    }
    for (U64 i = 100; i < 300; ++i) {
        REQUIRE(samples[i].real() == static_cast<F32>(160 + i - 100));
    }
}

TEST_CASE("SDR hop captures stay bounded and cancellable without usable samples",
          "[modules][sdr][backend][capture][timing]") {
    CounterSweep sweep;
    REQUIRE(sweep.configure({.sampleRate = 2.0e6}) == Result::SUCCESS);
    REQUIRE(sweep.start({.frequencies = {100.0e6}, .sampleRate = 2.0e6,
                         .captureLength = 100, .dwell = 3}) == Result::SUCCESS);
    SECTION("zero-count reads") {
        sweep.emptyReads = true;
    }
    SECTION("reads from another generation") {
        sweep.staleReads = true;
    }

    std::vector<CF32> samples(300);
    Radio::Sweep::Capture capture;
    U64 segments = 0;
    REQUIRE(sweep.capture(0, samples, segments, capture, [&] { return sweep.reads < 50; }) ==
            Result::YIELD);
    REQUIRE(segments == 0);
    const auto start = std::chrono::steady_clock::now();
    REQUIRE(sweep.capture(0, samples, segments, capture, [] { return true; }) ==
            Result::TIMEOUT);
    REQUIRE(std::chrono::steady_clock::now() - start < std::chrono::seconds(4));
    REQUIRE(segments == 0);
}

TEST_CASE("SDR sweeps stop after bounded failures of any hop",
          "[modules][sdr][backend][capture][failure]") {
    CounterSweep sweep;
    REQUIRE(sweep.configure({.sampleRate = 2.0e6}) == Result::SUCCESS);
    REQUIRE(sweep.start({.frequencies = {100.0e6, 101.0e6, 102.0e6}, .sampleRate = 2.0e6,
                         .captureLength = 16}) == Result::SUCCESS);
    // The first hop keeps succeeding. Every read of the third hop is a gap.
    sweep.readLimit = 16;
    for (U64 read = 2; read < 2 + 3 * 9; ++read) {
        sweep.lossAt.push_back(read);
    }
    U64 captures = 0;
    REQUIRE(sweep.run([] { return true; }, [&](const Radio::Sweep::Capture&) {
        ++captures;
        return true;
    }) == Result::ERROR);
    REQUIRE(captures == 2);
    REQUIRE(sweep.statistics().failedHops == 3);
    REQUIRE(sweep.tunes == std::vector<F64>{100.0e6, 101.0e6, 102.0e6, 102.0e6, 102.0e6});
}

TEST_CASE("SDR stream buffers never mix generations in a frame",
          "[modules][sdr][backend][capture]") {
    Radio::StreamBuffer buffer;
    REQUIRE(buffer.resize(16) == Result::SUCCESS);
    buffer.reset({.frequency = 100.0e6, .sampleRate = 2.0e6, .generation = 1});
    const std::vector<CF32> samples(12, CF32{1.0f, 0.0f});
    REQUIRE(buffer.push(1, samples.data(), 12));

    std::vector<CF32> frame(8);
    Radio::StreamBuffer::Metadata metadata;
    REQUIRE(buffer.pop(frame.data(), 8, metadata) == Result::SUCCESS);
    REQUIRE(metadata.generation == 1);

    // Four samples of a half-filled frame remain when the settings change.
    buffer.reset({.frequency = 200.0e6, .sampleRate = 2.0e6, .generation = 2});
    REQUIRE(buffer.size() == 0);
    REQUIRE_FALSE(buffer.push(1, samples.data(), 4));
    REQUIRE(buffer.pop(frame.data(), 8, metadata) == Result::INCOMPLETE);
    REQUIRE(buffer.push(2, samples.data(), 8));
    REQUIRE(buffer.pop(frame.data(), 8, metadata) == Result::SUCCESS);
    REQUIRE(metadata.frequency == 200.0e6);
    REQUIRE(buffer.statistics().rejectedSamples == 4);
}

TEST_CASE("SDR stream buffers keep loss totals across resets",
          "[modules][sdr][backend][capture]") {
    Radio::StreamBuffer buffer;
    REQUIRE(buffer.resize(4) == Result::SUCCESS);
    buffer.reset({.generation = 1});
    const std::vector<CF32> samples(6);
    REQUIRE(buffer.push(1, samples.data(), 6));
    buffer.reset({.generation = 2});
    REQUIRE(buffer.push(2, samples.data(), 2));
    const auto stats = buffer.statistics();
    REQUIRE(stats.pushedSamples == 8);
    REQUIRE(stats.overwrittenSamples == 2);
}

TEST_CASE("SDR stream buffers never complete a frame across a gap",
          "[modules][sdr][backend][capture][gap]") {
    std::vector<CF32> ramp(64);
    for (U64 i = 0; i < ramp.size(); ++i) {
        ramp[i] = CF32{static_cast<F32>(i), 0.0f};
    }
    std::vector<CF32> frame(8);
    Radio::StreamBuffer::Metadata metadata;
    Radio::StreamBuffer buffer;
    REQUIRE(buffer.resize(32) == Result::SUCCESS);
    buffer.reset({.generation = 1});
    const auto pops = [&](const F32 first) {
        REQUIRE(buffer.pop(frame.data(), 8, metadata) == Result::SUCCESS);
        for (U64 i = 0; i < frame.size(); ++i) {
            REQUIRE(frame[i].real() == first + static_cast<F32>(i));
        }
    };

    SECTION("a reported gap inside a frame drops only the partial frame") {
        REQUIRE(buffer.push(1, ramp.data(), 12));
        buffer.split(1);
        REQUIRE(buffer.push(1, ramp.data() + 20, 8));
        pops(0.0f);
        pops(20.0f);
        REQUIRE(buffer.statistics().discardedSamples == 4);
    }
    SECTION("a gap on a frame boundary keeps every sample") {
        REQUIRE(buffer.push(1, ramp.data(), 8));
        buffer.split(1);
        REQUIRE(buffer.push(1, ramp.data() + 20, 8));
        pops(0.0f);
        pops(20.0f);
        REQUIRE(buffer.statistics().discardedSamples == 0);
    }
    SECTION("timestamp jumps and epoch changes split without a reported gap") {
        REQUIRE(buffer.push(1, ramp.data(), 4, 0, 1));
        REQUIRE(buffer.push(1, ramp.data() + 4, 4, 4, 1));
        REQUIRE(buffer.push(1, ramp.data() + 10, 4, 10, 1));
        REQUIRE(buffer.push(1, ramp.data() + 14, 4, 14, 2));
        REQUIRE(buffer.push(1, ramp.data() + 18, 8, 18, 2));
        pops(0.0f);
        pops(14.0f);
        REQUIRE(buffer.statistics().discardedSamples == 4);
        REQUIRE(buffer.statistics().skippedSamples == 2);
        REQUIRE(buffer.pop(frame.data(), 8, metadata) == Result::INCOMPLETE);
    }
    SECTION("reads without a timestamp never count as skipped") {
        REQUIRE(buffer.push(1, ramp.data(), 8, 0, 1));
        REQUIRE(buffer.push(1, ramp.data() + 8, 8));
        REQUIRE(buffer.push(1, ramp.data() + 16, 8, 16, 1));
        REQUIRE(buffer.statistics().skippedSamples == 0);
    }
    SECTION("reads without a timestamp keep epoch changes as breaks") {
        REQUIRE(buffer.push(1, ramp.data(), 4, 0, 7));
        REQUIRE(buffer.push(1, ramp.data() + 4, 2));
        REQUIRE(buffer.push(1, ramp.data() + 6, 8, 0, 8));
        pops(6.0f);
        REQUIRE(buffer.statistics().skippedSamples == 0);
    }
    SECTION("overwrites never realign a frame across a gap") {
        REQUIRE(buffer.resize(16) == Result::SUCCESS);
        buffer.reset({.generation = 1});
        REQUIRE(buffer.push(1, ramp.data(), 12));
        buffer.split(1);
        REQUIRE(buffer.push(1, ramp.data() + 20, 12));
        REQUIRE(buffer.statistics().overwrittenSamples == 8);
        pops(20.0f);
        REQUIRE(buffer.statistics().discardedSamples == 4);
    }
    SECTION("gaps of another generation and empty buffers split nothing") {
        buffer.split(1);
        REQUIRE(buffer.push(1, ramp.data(), 4));
        buffer.split(2);
        REQUIRE(buffer.push(1, ramp.data() + 4, 4));
        pops(0.0f);
        REQUIRE(buffer.statistics().discardedSamples == 0);
    }
}

TEST_CASE("SDR stream buffers discard and overwrite complete channel pairs",
          "[modules][sdr][multi-channel][buffer]") {
    Radio::StreamBuffer queue;
    REQUIRE(queue.resize(6, 2) == Result::SUCCESS);
    queue.reset({.frequency = 100.0e6, .sampleRate = 2.0e6, .generation = 1});
    const std::array<CF32, 8> first{0, 1, 2, 3, 4, 5, 6, 7};
    const std::array<CF32, 8> second{100, 101, 102, 103, 104, 105, 106, 107};
    Radio::StreamBuffer::Metadata metadata;
    std::array<CF32, 4> a;
    std::array<CF32, 4> b;

    SECTION("overflow keeps the latest pairs and counts each pair once") {
        REQUIRE(queue.push(1, std::array<const void*, 2>{first.data(), second.data()},
                           8, 0, 1));
        REQUIRE(queue.statistics().pushedSamples == 8);
        REQUIRE(queue.statistics().overwrittenSamples == 2);
        REQUIRE(queue.pop(std::array<void*, 2>{a.data(), b.data()}, 4, metadata) ==
                Result::SUCCESS);
        REQUIRE(a == std::array<CF32, 4>{2, 3, 4, 5});
        REQUIRE(b == std::array<CF32, 4>{102, 103, 104, 105});
    }
    SECTION("timestamp gaps discard both partial frames together") {
        REQUIRE(queue.push(1, std::array<const void*, 2>{first.data(), second.data()},
                           2, 0, 1));
        REQUIRE(queue.push(
            1, std::array<const void*, 2>{first.data() + 2, second.data() + 2}, 4, 10,
            1));
        REQUIRE(queue.pop(std::array<void*, 2>{a.data(), b.data()}, 4, metadata) ==
                Result::SUCCESS);
        REQUIRE(a == std::array<CF32, 4>{2, 3, 4, 5});
        REQUIRE(b == std::array<CF32, 4>{102, 103, 104, 105});
        REQUIRE(queue.statistics().discardedSamples == 2);
    }
    SECTION("retunes reject old captures for both channels") {
        REQUIRE(queue.push(1, std::array<const void*, 2>{first.data(), second.data()},
                           2, 0, 1));
        queue.reset({.frequency = 200.0e6, .sampleRate = 4.0e6, .generation = 2});
        REQUIRE_FALSE(queue.push(
            1, std::array<const void*, 2>{first.data(), second.data()}, 4, 2, 1));
        REQUIRE(queue.size() == 0);
        REQUIRE(queue.push(
            2, std::array<const void*, 2>{first.data() + 4, second.data() + 4}, 4, 100,
            2));
        REQUIRE(queue.pop(std::array<void*, 2>{a.data(), b.data()}, 4, metadata) ==
                Result::SUCCESS);
        REQUIRE(a == std::array<CF32, 4>{4, 5, 6, 7});
        REQUIRE(b == std::array<CF32, 4>{104, 105, 106, 107});
        REQUIRE(metadata.frequency == 200.0e6);
        REQUIRE(metadata.sampleRate == 4.0e6);
    }
    SECTION("explicit discontinuities cannot join partial frames") {
        REQUIRE(
            queue.push(1, std::array<const void*, 2>{first.data(), second.data()}, 2));
        queue.split(1);
        REQUIRE(queue.push(
            1, std::array<const void*, 2>{first.data() + 2, second.data() + 2}, 4));
        REQUIRE(queue.pop(std::array<void*, 2>{a.data(), b.data()}, 4, metadata) ==
                Result::SUCCESS);
        REQUIRE(a == std::array<CF32, 4>{2, 3, 4, 5});
        REQUIRE(b == std::array<CF32, 4>{102, 103, 104, 105});
    }
    SECTION("single-channel access cannot partially consume a pair") {
        REQUIRE_FALSE(queue.push(1, first.data(), 4));
        REQUIRE(
            queue.push(1, std::array<const void*, 2>{first.data(), second.data()}, 4));
        REQUIRE(queue.pop(a.data(), 4, metadata) == Result::ERROR);
        REQUIRE(queue.size() == 4);
    }
}

TEST_CASE_METHOD(
    TestRadio::ScriptedDrivers,
    "SDR dual RX streams read one synchronized capture and share one gain",
    "[modules][sdr][multi-channel][stream]") {
    TestRadio::TestScript().receiveChannels = 2;
    TestRadio::TestScript().counter = true;
    TestRadio::TestScript().readLimit = 3;
    std::unique_ptr<Radio::Stream> stream;
    REQUIRE(Radio::Stream::Open(TestRadio::Selector, stream) == Result::SUCCESS);
    Radio::Stream::Settings settings;
    settings.receiveChannels = 2;
    settings.automaticGain = false;
    settings.gain = 12.0;
    REQUIRE(stream->start(settings) == Result::SUCCESS);
    std::array<CF32, 8> a;
    std::array<CF32, 8> b;
    std::array destinations{Bytes(a), Bytes(b)};
    auto capture = stream->readChannels(destinations, std::chrono::milliseconds(50));
    REQUIRE(capture.status == Radio::Device::Status::Samples);
    REQUIRE(capture.count == 3);
    REQUIRE(capture.timestamp == 0);
    for (U64 i = 0; i < capture.count; ++i) {
        REQUIRE(a[i].real() == static_cast<F32>(i));
        REQUIRE(b[i] == -a[i]);
    }
    const auto generation = stream->generation();
    settings.gain = 25.0;
    REQUIRE(stream->update(settings) == Result::SUCCESS);
    REQUIRE(stream->generation() == generation);
    REQUIRE(stream->applied().gain == 25.0);
    settings.automaticGain = true;
    REQUIRE(stream->update(settings) == Result::SUCCESS);
    REQUIRE(stream->applied().automaticGain);
    settings.automaticGain = false;
    REQUIRE(stream->update(settings) == Result::SUCCESS);

    settings.channelGains = {25.0, 35.0};
    REQUIRE(stream->update(settings) == Result::SUCCESS);
    REQUIRE(stream->generation() == generation);
    REQUIRE(stream->applied().gain == 25.0);
    REQUIRE(stream->applied().channelGains == std::vector<F64>{25.0, 35.0});

    TestRadio::TestScript().failAt = "gains:1";
    settings.channelGains = {5.0};
    REQUIRE(stream->update(settings) == Result::ERROR);
    REQUIRE(stream->settings().channelGains == std::vector<F64>{25.0, 35.0});
    REQUIRE(stream->applied().channelGains == std::vector<F64>{25.0, 35.0});
    settings.channelGains = {25.0, 35.0};

    TestRadio::TestScript().failAt = "gain:35";
    settings.gain = 35.0;
    REQUIRE(stream->update(settings) == Result::ERROR);
    REQUIRE(stream->applied().gain == 25.0);
    REQUIRE(stream->settings().gain == 25.0);
    REQUIRE(stream->settings().receiveChannels == 2);
    REQUIRE(stream->generation() > generation);
    capture = stream->readChannels(destinations, std::chrono::milliseconds(50));
    REQUIRE(capture.status == Radio::Device::Status::Samples);
    REQUIRE(capture.count == 3);
    for (U64 i = 0; i < capture.count; ++i) {
        REQUIRE(b[i] == -a[i]);
    }
}

TEST_CASE_METHOD(
    TestRadio::ScriptedDrivers,
    "SDR single RX streams reject multi-channel settings and keep the legacy read path",
    "[modules][sdr][multi-channel][compatibility]") {
    std::unique_ptr<Radio::Stream> stream;
    REQUIRE(Radio::Stream::Open(TestRadio::Selector, stream) == Result::SUCCESS);
    Radio::Stream::Settings settings;
    settings.receiveChannels = 2;
    REQUIRE(stream->start(settings) == Result::ERROR);
    settings.receiveChannels = 1;
    REQUIRE(stream->start(settings) == Result::SUCCESS);
    std::array<CF32, 4> a;
    std::array destinations{Bytes(a)};
    REQUIRE(stream->readChannels(destinations, std::chrono::milliseconds(50)).count ==
            4);
}

TEST_CASE("SDR stream buffers preserve every channel through overflow and gaps",
          "[devices][sdr][multi-channel][buffer]") {
    Radio::StreamBuffer queue;
    REQUIRE(queue.resize(6, 4) == Result::SUCCESS);
    queue.reset({.generation = 1});
    std::array<std::array<CF32, 8>, 4> input;
    std::array<std::array<CF32, 4>, 4> output;
    std::array<const void*, 4> sources;
    std::array<void*, 4> destinations;
    for (U64 channel = 0; channel < 4; ++channel) {
        for (U64 i = 0; i < 8; ++i) {
            input[channel][i] = static_cast<F32>(channel * 100 + i);
        }
        sources[channel] = input[channel].data();
        destinations[channel] = output[channel].data();
    }
    Radio::StreamBuffer::Metadata metadata;
    REQUIRE(queue.push(1, sources, 8, 0));
    REQUIRE(queue.statistics().pushedSamples == 8);
    REQUIRE(queue.statistics().overwrittenSamples == 2);
    REQUIRE(queue.pop(destinations, 4, metadata) == Result::SUCCESS);
    for (U64 channel = 0; channel < 4; ++channel) {
        REQUIRE(output[channel][0] == static_cast<F32>(channel * 100 + 2));
        REQUIRE(output[channel][3] == static_cast<F32>(channel * 100 + 5));
    }
    REQUIRE(queue.push(1, sources, 4, 20));
    REQUIRE(queue.pop(destinations, 4, metadata) == Result::SUCCESS);
    REQUIRE(queue.statistics().discardedSamples == 2);
    for (U64 channel = 0; channel < 4; ++channel) {
        REQUIRE(output[channel][0] == static_cast<F32>(channel * 100));
    }
    REQUIRE(queue.push(1, sources, 4));
    destinations[3] = nullptr;
    REQUIRE(queue.pop(destinations, 4, metadata) == Result::ERROR);
    REQUIRE(queue.size() == 4);
    sources[3] = nullptr;
    REQUIRE_FALSE(queue.push(1, sources, 2));
    REQUIRE(queue.size() == 4);
    REQUIRE(queue.resize(6, 0) == Result::ERROR);
    REQUIRE(queue.size() == 4);
}

TEST_CASE("SDR timestamped streams never label queued IQ with a live retune",
          "[modules][sdr][backend][capture][retune]") {
    FifoStream stream;
    REQUIRE(stream.start({.frequency = 100.0e6, .sampleRate = 2.0e6, .settlingTime = 1.0e-4}) ==
            Result::SUCCESS);
    std::vector<CF32> samples(32);
    U64 cursor = 0;
    for (U64 i = 0; i < 8; ++i) {
        const auto capture = stream.read(Bytes(samples), std::chrono::milliseconds(10));
        if (capture.status == Radio::Device::Status::Samples) {
            REQUIRE(samples[0].real() == 100.0f);
            cursor = *capture.timestamp + capture.count;
        }
    }
    REQUIRE(cursor > 0);
    const U64 generation = stream.generation();
    REQUIRE(stream.update({.frequency = 250.0e6, .sampleRate = 2.0e6, .settlingTime = 1.0e-4}) ==
            Result::SUCCESS);
    REQUIRE(stream.generation() > generation);

    U64 kept = 0;
    std::optional<U64> first;
    for (U64 i = 0; i < 64; ++i) {
        const auto capture = stream.read(Bytes(samples), std::chrono::milliseconds(10));
        if (capture.status != Radio::Device::Status::Samples) {
            continue;
        }
        REQUIRE(capture.generation == stream.generation());
        REQUIRE(capture.frequency == 250.0e6);
        first = first.value_or(*capture.timestamp);
        for (U64 j = 0; j < capture.count; ++j) {
            REQUIRE(samples[j].real() == 250.0f);
        }
        kept += capture.count;
    }
    REQUIRE(kept > 0);
    REQUIRE(*first == cursor + FifoStream::Backlog + FifoStream::Margin + 200);
}

TEST_CASE("SDR callback streams never label queued or in-flight IQ with a live retune",
          "[modules][sdr][backend][capture][retune]") {
    constexpr auto Now = std::chrono::milliseconds(0);
    constexpr U64 Guard = 20;
    constexpr U64 Transfer = CallbackStream::TransferSamples;
    const Radio::Stream::Settings before{.frequency = 100.0e6, .sampleRate = 2.0e6,
                                         .settlingTime = 1.0e-5};
    auto after = before;
    after.frequency = 250.0e6;

    CallbackStream stream;
    REQUIRE(stream.start(before) == Result::SUCCESS);
    std::vector<CF32> samples(64);
    std::vector<CF32> received;
    U64 gaps = 0;
    U64 lost = 0;
    Radio::StreamBuffer buffer;
    REQUIRE(buffer.resize(256) == Result::SUCCESS);
    const auto collect = [&] {
        while (true) {
            const auto capture = stream.read(Bytes(samples), Now);
            if (capture.status == Radio::Device::Status::Timeout) {
                return;
            }
            REQUIRE(capture.generation == stream.generation());
            REQUIRE(capture.frequency == 250.0e6);
            if (capture.status == Radio::Device::Status::Discontinuity) {
                ++gaps;
                lost += capture.lost;
                buffer.split(capture.generation);
                continue;
            }
            REQUIRE(capture.status == Radio::Device::Status::Samples);
            REQUIRE(buffer.push(capture.generation, samples.data(), capture.count));
            received.insert(received.end(), samples.begin(), samples.begin() + capture.count);
        }
    };
    const auto clean = [&] {
        REQUIRE_FALSE(received.empty());
        for (const auto& sample : received) {
            REQUIRE(sample.real() == 250.0f);
        }
    };

    SECTION("buffered, late, and in-flight transfers are dropped before settling") {
        for (U64 i = 0; i < 4; ++i) {
            stream.callback();
        }
        const auto capture = stream.read(Bytes(std::span(samples).first(10)), Now);
        REQUIRE(capture.status == Radio::Device::Status::Samples);
        REQUIRE(capture.frequency == 100.0e6);
        REQUIRE(samples[0] == CF32{100.0f, static_cast<F32>(Guard)});
        stream.callback(3);
        const auto late = stream.complete();

        const U64 generation = stream.generation();
        REQUIRE(stream.update(after) == Result::SUCCESS);
        REQUIRE(stream.generation() == generation + 1);
        REQUIRE(stream.applied().frequency == 250.0e6);
        REQUIRE(stream.read(Bytes(samples), Now).status == Radio::Device::Status::Timeout);

        stream.deliver(late);
        for (U64 i = 0; i < CallbackStream::InFlightTransfers; ++i) {
            stream.callback();
        }
        REQUIRE(stream.read(Bytes(samples), Now).status == Radio::Device::Status::Timeout);

        buffer.reset({.frequency = 250.0e6, .sampleRate = 2.0e6,
                      .generation = stream.generation()});
        for (U64 i = 0; i < 4; ++i) {
            stream.callback();
            collect();
        }
        stream.callback(5);
        collect();
        for (U64 i = 0; i < 2; ++i) {
            stream.callback();
            collect();
        }

        clean();
        REQUIRE(received.front().imag() == static_cast<F32>(stream.boundary + Guard));
        REQUIRE(received.size() == 4 * Transfer - Guard + 3 * Transfer);
        REQUIRE(gaps == 1);
        REQUIRE(lost == 5);

        std::vector<CF32> frame(8);
        Radio::StreamBuffer::Metadata metadata;
        U64 frames = 0;
        while (buffer.pop(frame.data(), frame.size(), metadata) == Result::SUCCESS) {
            REQUIRE(metadata.generation == stream.generation());
            REQUIRE(metadata.frequency == 250.0e6);
            for (U64 i = 1; i < frame.size(); ++i) {
                REQUIRE(frame[i].imag() == frame[0].imag() + static_cast<F32>(i));
            }
            ++frames;
        }
        REQUIRE(frames == 11);
        REQUIRE(buffer.statistics().discardedSamples == 4);
    }

    SECTION("a callback that loads the new generation before the queue retunes is dropped") {
        stream.callback();
        stream.callback();
        stream.between = [&] {
            stream.callback();
        };
        REQUIRE(stream.update(after) == Result::SUCCESS);
        stream.between = nullptr;
        REQUIRE(stream.read(Bytes(samples), Now).status == Radio::Device::Status::Timeout);

        buffer.reset({.frequency = 250.0e6, .sampleRate = 2.0e6,
                      .generation = stream.generation()});
        for (U64 i = 0; i < 6; ++i) {
            stream.callback();
            collect();
        }
        clean();
        REQUIRE(received.front().imag() == static_cast<F32>(stream.boundary + Transfer + Guard));
        REQUIRE(gaps == 0);
    }

    SECTION("a failed tune restarts on the previous frequency with a new generation") {
        stream.callback();
        stream.callback();
        stream.failTune = true;
        const U64 generation = stream.generation();
        REQUIRE(stream.update(after) == Result::ERROR);
        REQUIRE(stream.generation() > generation);
        REQUIRE(stream.applied().frequency == 100.0e6);
        REQUIRE(stream.read(Bytes(samples), Now).status == Radio::Device::Status::Timeout);

        for (U64 i = 0; i < 3; ++i) {
            stream.callback();
        }
        const auto capture = stream.read(Bytes(samples), Now);
        REQUIRE(capture.status == Radio::Device::Status::Samples);
        REQUIRE(capture.generation == stream.generation());
        REQUIRE(capture.frequency == 100.0e6);
        REQUIRE(capture.count == 3 * Transfer - Guard);
        for (U64 i = 0; i < capture.count; ++i) {
            REQUIRE(samples[i].real() == 100.0f);
        }
    }
}

TEST_CASE("SDR stream access interrupts captures and applies changes on the caller",
          "[modules][sdr][backend][control]") {
    Radio::StreamAccess access;
    std::atomic<bool> applied{false};
    std::thread::id caller;
    std::thread::id setter;
    auto read = access.lock();
    auto change = std::async(std::launch::async, [&] {
        caller = std::this_thread::get_id();
        return access.change([&] {
            setter = std::this_thread::get_id();
            applied = true;
            return Result::WARNING;
        });
    });
    const bool interrupted = WaitFor([&] { return access.interrupted(); });
    const bool appliedDuringRead = applied;
    read.unlock();
    REQUIRE(change.get() == Result::WARNING);
    REQUIRE(interrupted);
    REQUIRE_FALSE(appliedDuringRead);
    REQUIRE(applied);
    REQUIRE(setter == caller);
    REQUIRE_FALSE(access.interrupted());

    REQUIRE_THROWS(access.change([]() -> Result { throw std::runtime_error("setter failed"); }));
    REQUIRE_FALSE(access.interrupted());
    REQUIRE(access.lock().owns_lock());
}

TEST_CASE("SDR timestamp filter rejects stale epochs, gaps, and guard samples",
          "[modules][sdr][backend][lime]") {
    Radio::TimestampFilter tracker;
    tracker.restart(100, 1000);
    REQUIRE(tracker.epoch() == 1);

    // A restart that did not reset the counter cannot establish a boundary.
    auto decision = tracker.accept(5000, 64);
    REQUIRE(decision.status == Radio::Device::Status::Failure);

    tracker.restart(100, 1000);
    REQUIRE(tracker.epoch() == 2);
    decision = tracker.accept(10, 64);
    REQUIRE(decision.status == Radio::Device::Status::Timeout);
    REQUIRE(tracker.pending() == 36);
    decision = tracker.accept(74, 64);
    REQUIRE(decision.status == Radio::Device::Status::Samples);
    REQUIRE(decision.skip == 36);

    // Status counters can run ahead of the read cursor, so a reported loss
    // rejects this read and everything up to the latest received packet.
    tracker.lose(300);
    decision = tracker.accept(138, 64);
    REQUIRE(decision.status == Radio::Device::Status::Discontinuity);
    REQUIRE(tracker.pending() == 98);
    REQUIRE(tracker.accept(202, 98).status == Radio::Device::Status::Timeout);
    decision = tracker.accept(300, 64);
    REQUIRE(decision.status == Radio::Device::Status::Samples);
    REQUIRE(decision.skip == 0);

    // A later read that starts after a gap is rejected by the timestamp jump.
    decision = tracker.accept(400, 64);
    REQUIRE(decision.status == Radio::Device::Status::Discontinuity);
    REQUIRE(decision.lost == 36);
    REQUIRE(tracker.accept(464, 64).status == Radio::Device::Status::Samples);
    REQUIRE(tracker.epoch() == 2);
}

TEST_CASE("SDR timestamp filter live retunes skip the queued FIFO before their boundary",
          "[modules][sdr][backend][lime][retune]") {
    Radio::TimestampFilter tracker;
    tracker.restart(0, 1000);
    REQUIRE(tracker.accept(0, 100).status == Radio::Device::Status::Samples);

    // The boundary is the latest received packet plus the in-flight margin
    // and the guard. The FIFO before it is drained, not labeled.
    tracker.retune(1000);
    REQUIRE(tracker.epoch() == 1);
    REQUIRE(tracker.pending() == 900);
    auto decision = tracker.accept(100, 600);
    REQUIRE(decision.status == Radio::Device::Status::Timeout);
    REQUIRE(tracker.pending() == 300);
    decision = tracker.accept(700, 400);
    REQUIRE(decision.status == Radio::Device::Status::Samples);
    REQUIRE(decision.skip == 300);
    REQUIRE(tracker.pending() == 0);

    // Loss and FIFO overflow before the first sample of a hop only move the
    // boundary. Nothing of the hop was delivered, so nothing is broken.
    tracker.retune(2000);
    tracker.lose(2500);
    REQUIRE(tracker.pending() == 1400);
    REQUIRE(tracker.accept(1800, 100).status == Radio::Device::Status::Timeout);
    decision = tracker.accept(2400, 200);
    REQUIRE(decision.status == Radio::Device::Status::Samples);
    REQUIRE(decision.skip == 100);
    REQUIRE(tracker.accept(2600, 64).status == Radio::Device::Status::Samples);
}

TEST_CASE("SDR timestamp filter keeps a reported loss across repeated loss reports",
          "[modules][sdr][backend][lime]") {
    Radio::TimestampFilter tracker;
    tracker.restart(0, 1000);
    REQUIRE(tracker.accept(0, 100).status == Radio::Device::Status::Samples);

    tracker.lose(500);
    tracker.lose(600);
    REQUIRE(tracker.accept(200, 100).status == Radio::Device::Status::Discontinuity);
}

TEST_CASE("SDR timestamp filter guards reject overflow without accepting earlier samples",
          "[modules][sdr][backend][limits]") {
    const U64 maximum = std::numeric_limits<U64>::max();
    Radio::TimestampFilter tracker;
    tracker.restart(10, maximum);
    REQUIRE(tracker.accept(maximum - 5, 1).status == Radio::Device::Status::Failure);
    REQUIRE(tracker.accept(maximum - 4, 1).status == Radio::Device::Status::Failure);
    tracker.restart(maximum, maximum);
    REQUIRE(tracker.accept(0, 1).status == Radio::Device::Status::Failure);
    tracker.restart(0, maximum);
    REQUIRE(tracker.accept(maximum - 1, 2).status == Radio::Device::Status::Failure);
    tracker.restart(2, maximum);
    REQUIRE(tracker.accept(maximum - 4, 3).status == Radio::Device::Status::Samples);
}

TEST_CASE("SDR timestamp filter tracks retune-only streams without a restart",
          "[modules][sdr][backend][bladerf]") {
    Radio::TimestampFilter tracker;
    tracker.retune(1250);

    auto decision = tracker.accept(1000, 200);
    REQUIRE(decision.status == Radio::Device::Status::Timeout);
    REQUIRE(decision.skip == 200);
    REQUIRE(tracker.pending() == 50);

    decision = tracker.accept(1200, 114);
    REQUIRE(decision.status == Radio::Device::Status::Samples);
    REQUIRE(decision.skip == 50);
    REQUIRE(tracker.pending() == 0);

    REQUIRE(tracker.accept(1314, 20).status == Radio::Device::Status::Samples);
    decision = tracker.accept(1400, 64);
    REQUIRE(decision.status == Radio::Device::Status::Discontinuity);
    REQUIRE(decision.lost == 66);
    REQUIRE(tracker.accept(1464, 64).status == Radio::Device::Status::Samples);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR streams restore the previous settings after a failed change",
                 "[modules][sdr][backend][lifecycle]") {
    std::unique_ptr<Radio::Stream> stream;
    REQUIRE(Radio::Stream::Open(Selector, stream) == Result::SUCCESS);
    REQUIRE(stream->start({.frequency = 100.0e6, .sampleRate = 2.0e6}) == Result::SUCCESS);
    const U64 generation = stream->generation();

    TestScript().failAt = "configure:300";
    REQUIRE(stream->update({.frequency = 300.0e6, .sampleRate = 4.0e6}) == Result::ERROR);
    REQUIRE(stream->applied().frequency == 100.0e6);
    REQUIRE(stream->applied().sampleRate == 2.0e6);
    REQUIRE(stream->generation() > generation);
    const auto calls = TestScript().calls();
    REQUIRE(std::count(calls.begin(), calls.end(), "configure:300") == 1);
    REQUIRE(calls.end()[-2] == "configure:100");
    REQUIRE(calls.back() == "start");

    TestScript().failAt.clear();
    REQUIRE(stream->update({.frequency = 300.0e6, .sampleRate = 4.0e6}) == Result::SUCCESS);
    REQUIRE(stream->applied().frequency == 300.0e6);
    REQUIRE(stream->applied().sampleRate == 4.0e6);
}

//
// Module.
//

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR module rejects invalid configurations before opening hardware",
                 "[modules][sdr][validation]") {
    const auto check = [](const Modules::Sdr& config) {
        const auto module = BuildSdrModule();
        REQUIRE(module->create("test", config, {}) == Result::ERROR);
        REQUIRE(module->state() == Module::State::ERRORED);
        REQUIRE(module->outputs().empty());
    };

    auto config = ScriptedConfig();
    config.frequency = std::numeric_limits<F32>::quiet_NaN();
    check(config);
    config = ScriptedConfig();
    config.sampleRate = 0.0f;
    check(config);
    config = ScriptedConfig();
    config.numberOfBatches = 0;
    check(config);
    config = ScriptedConfig();
    config.numberOfBatches = std::numeric_limits<U64>::max();
    config.numberOfTimeSamples = 2;
    check(config);
    config = ScriptedConfig();
    config.bufferMultiplier = std::numeric_limits<U64>::max();
    check(config);
    config = ScriptedConfig();
    config.channels = 0;
    check(config);
    config = ScriptedConfig();
    config.manualGains = {10.0f, std::numeric_limits<F32>::quiet_NaN()};
    check(config);
    config = ScriptedConfig();
    config.channels = std::numeric_limits<U64>::max();
    check(config);
    REQUIRE(TestScript().opens == 0);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR module stays incomplete without a selected or connected device",
                 "[modules][sdr][lifecycle]") {
    auto config = ScriptedConfig();
    config.deviceString.clear();
    auto module = BuildSdrModule();
    REQUIRE(module->create("test", config, {}) == Result::INCOMPLETE);
    REQUIRE(module->destroy() == Result::SUCCESS);

    config.deviceString = "driver=scripted,serial=missing";
    module = BuildSdrModule();
    REQUIRE(module->create("test", config, {}) == Result::INCOMPLETE);
    REQUIRE(module->destroy() == Result::SUCCESS);
    REQUIRE(TestScript().opens == 0);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR module publishes the applied settings with its output layout",
                 "[modules][sdr][lifecycle]") {
    TestScript().rateOffset = 125.0;
    auto config = ScriptedConfig();
    config.numberOfBatches = 3;
    config.numberOfTimeSamples = 17;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", config, {}) == Result::SUCCESS);

    const auto& output = module->outputs().at("signal").tensor;
    REQUIRE(output.dtype() == DataType::CF32);
    REQUIRE(output.shape() == Shape{3, 17});
    SignalAxes axes;
    REQUIRE(ResolveSignalAxes(output, axes) == Result::SUCCESS);
    REQUIRE(axes.sample == Index{1});
    REQUIRE(axes.batch == Index{0});
    REQUIRE_FALSE(axes.channel.has_value());
    REQUIRE(AttributeOf(output, "frequency") == 100.0e6f);
    REQUIRE(AttributeOf(output, "sampleRate") == static_cast<F32>(2.0e6 + 125.0));
    REQUIRE(module->getImpl<Modules::SdrImpl>()->listAntennas() ==
            std::vector<std::string>{"RX1", "RX2"});
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR module applies a manual filter bandwidth and restarts on changes",
                 "[modules][sdr][lifecycle][bandwidth]") {
    auto config = ScriptedConfig();
    config.bandwidth = 1.5e6f;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
    auto calls = TestScript().calls();
    REQUIRE(std::find(calls.begin(), calls.end(), "bandwidth:1500") != calls.end());

    const auto opens = TestScript().opens.load();
    REQUIRE(module->reconfigure({{"bandwidth", 0.0f}}) == Result::SUCCESS);
    REQUIRE(module->reconfigure({{"bandwidth", 0.5e6f}}) == Result::SUCCESS);
    REQUIRE(TestScript().opens == opens);
    calls = TestScript().calls();
    REQUIRE(std::count(calls.begin(), calls.end(), "start") >= 3);
    REQUIRE(std::find(calls.begin(), calls.end(), "bandwidth:500") != calls.end());

    REQUIRE(module->reconfigure({{"bandwidth", -1.0f}}) == Result::ERROR);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR module outputs the radio's raw integers with their sample scale",
                 "[modules][sdr][format]") {
    TestScript().budget = 8;
    auto config = ScriptedConfig();
    config.sampleFormat = "CI16";
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    const auto& stream = sdr->*SdrImplAccess::streamMember();
    const auto& output = module->outputs().at("signal").tensor;
    REQUIRE(output.dtype() == DataType::CI16);
    REQUIRE(AttributeOf(output, "sampleScale") == 1.0f / 2048.0f);

    REQUIRE(WaitFor([&] { return stream.size() == 8; }));
    REQUIRE(RuntimeOf(module)->computeSubmit() == Result::SUCCESS);
    for (U64 i = 0; i < output.size(); ++i) {
        REQUIRE(output.data<CI16>()[i].real() == 100);
    }
    REQUIRE(module->reconfigure({{"sampleFormat", std::string("CF32")}}) == Result::RECREATE);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR module rejects sample formats the radio does not deliver",
                 "[modules][sdr][format]") {
    auto config = ScriptedConfig();
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    SECTION("not a sample format") {
        config.sampleFormat = "F32";
        REQUIRE(module->create("test", config, {}) == Result::ERROR);
    }
    SECTION("not delivered by the radio") {
        config.sampleFormat = "CU8";
        REQUIRE(module->create("test", config, {}) == Result::ERROR);
        REQUIRE(TestScript().opens == 1);
    }
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR retuning never relabels samples captured before the change",
                 "[modules][sdr][metadata][retune]") {
    TestScript().budget = 12;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", ScriptedConfig(), {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    const auto& stream = sdr->*SdrImplAccess::streamMember();
    const auto runtime = RuntimeOf(module);
    const auto& output = module->outputs().at("signal").tensor;

    REQUIRE(WaitFor([&] { return stream.size() == 12; }));
    REQUIRE(runtime->computeSubmit() == Result::SUCCESS);
    REQUIRE(output.data<CF32>()[0].real() == 100.0f);
    REQUIRE(AttributeOf(output, "frequency") == 100.0e6f);

    // Four samples of a partial frame remain. Applying the retune neither
    // relabels them nor lets them complete a frame with the new settings.
    REQUIRE(stream.size() == 4);
    REQUIRE(module->reconfigure({{"frequency", 250.0e6f}}) == Result::SUCCESS);
    REQUIRE(WaitFor([&] { return stream.size() == 0 && stream.metadata().frequency == 250.0e6; }));
    REQUIRE(runtime->computeSubmit() == Result::YIELD);
    REQUIRE(AttributeOf(output, "frequency") == 100.0e6f);

    TestScript().budget = 8;
    REQUIRE(WaitFor([&] { return stream.size() == 8; }));
    REQUIRE(runtime->computeSubmit() == Result::SUCCESS);
    REQUIRE(AttributeOf(output, "frequency") == 250.0e6f);
    for (U64 i = 0; i < output.size(); ++i) {
        REQUIRE(output.data<CF32>()[i].real() == 250.0f);
    }
    REQUIRE(static_cast<const Modules::Sdr&>(module->config()).frequency == 250.0e6f);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR module tunes and adjusts at a range endpoint that F32 cannot hold",
                 "[modules][sdr][retune]") {
    constexpr F64 Maximum = 2750.0e6;
    REQUIRE(static_cast<F64>(static_cast<F32>(Maximum)) != Maximum);
    TestScript().frequencies = {{10.0e6, Maximum}};
    auto config = ScriptedConfig();
    config.frequency = Maximum;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    REQUIRE(sdr->getApplied().frequency == Maximum);

    REQUIRE(module->reconfigure({{"manualGain", F32{25.0f}}}) == Result::SUCCESS);
    REQUIRE(sdr->getApplied().gain == 25.0);

    REQUIRE(module->reconfigure({{"frequency", F64{250.0e6}}}) == Result::SUCCESS);
    REQUIRE(sdr->getApplied().frequency == 250.0e6);
    REQUIRE(module->reconfigure({{"frequency", Maximum}}) == Result::SUCCESS);
    REQUIRE(sdr->getApplied().frequency == Maximum);
    REQUIRE(static_cast<const Modules::Sdr&>(module->config()).frequency == Maximum);

    const auto calls = TestScript().calls();
    REQUIRE(module->reconfigure({{"frequency", Maximum + 1.0}}) == Result::WARNING);
    REQUIRE(TestScript().calls() == calls);
    REQUIRE(sdr->getApplied().frequency == Maximum);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR failed retunes keep the previous labels",
                 "[modules][sdr][metadata][retune]") {
    TestScript().budget = 0;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", ScriptedConfig(), {}) == Result::SUCCESS);
    TestScript().failAt = "tune:300";
    REQUIRE(module->reconfigure({{"frequency", 300.0e6f}}) == Result::ERROR);
    REQUIRE(static_cast<const Modules::Sdr&>(module->config()).frequency == 100.0e6f);
    REQUIRE(module->getImpl<Modules::SdrImpl>()->getApplied().frequency == 100.0e6);

    // Out-of-range values only warn and leave the device untouched.
    const auto calls = TestScript().calls();
    REQUIRE(module->reconfigure({{"frequency", 5000.0e6f}}) == Result::WARNING);
    REQUIRE(TestScript().calls() == calls);

    TestScript().failAt.clear();
    TestScript().budget = 8;
    const auto& stream = module->getImpl<Modules::SdrImpl>()->*SdrImplAccess::streamMember();
    REQUIRE(WaitFor([&] { return stream.size() == 8; }));
    REQUIRE(RuntimeOf(module)->computeSubmit() == Result::SUCCESS);
    const auto& output = module->outputs().at("signal").tensor;
    REQUIRE(AttributeOf(output, "frequency") == 100.0e6f);
    REQUIRE(output.data<CF32>()[0].real() == 100.0f);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR output frames never bridge a device gap",
                 "[modules][sdr][capture][gap]") {
    TestScript().counter = true;
    TestScript().budget = 4;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", ScriptedConfig(), {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    const auto& stream = sdr->*SdrImplAccess::streamMember();
    const auto& output = module->outputs().at("signal").tensor;
    REQUIRE(WaitFor([&] { return stream.size() == 4; }));

    F32 first = 4.0f;
    U64 radioLost = 0;
    U64 radioGaps = 0;
    SECTION("reported gap") {
        {
            std::lock_guard lock(TestScript().mutex);
            TestScript().nextRead = Radio::Device::Capture{
                .status = Radio::Device::Status::Discontinuity, .lost = 64};
        }
        REQUIRE(WaitFor([&] {
            U64 gaps = 0;
            return module->readout("deviceGaps", gaps) == Result::SUCCESS && gaps == 1;
        }));
        radioLost = 68;
        radioGaps = 1;
    }
    SECTION("timestamp jump") {
        TestScript().jump = 100;
        first = 104.0f;
        radioLost = 104;
    }
    TestScript().budget = 8;
    REQUIRE(WaitFor([&] { return stream.size() == 12; }));
    REQUIRE(RuntimeOf(module)->computeSubmit() == Result::SUCCESS);
    for (U64 i = 0; i < output.size(); ++i) {
        REQUIRE(output.data<CF32>()[i].real() == first + static_cast<F32>(i));
    }
    REQUIRE(stream.statistics().discardedSamples == 4);

    const auto count = [&](const std::string_view key) {
        return std::any_cast<U64>(output.attribute(std::string(key)));
    };
    REQUIRE(count(RadioLostSamplesAttribute) == radioLost);
    REQUIRE(count(RadioGapsAttribute) == radioGaps);
    REQUIRE(count(BufferLostSamplesAttribute) == 0);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR output starts fresh when the buffer overflowed before the first read",
                 "[modules][sdr][capture][start]") {
    TestScript().counter = true;
    TestScript().budget = 0;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", ScriptedConfig(), {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    const auto& stream = sdr->*SdrImplAccess::streamMember();
    const auto& output = module->outputs().at("signal").tensor;

    // Forty samples into a 32-sample buffer before the graph reads it, as
    // when the blocks after the radio take long to start.
    TestScript().budget = 40;
    REQUIRE(WaitFor([&] { return TestScript().budget == 0; }));
    REQUIRE(stream.statistics().overwrittenSamples == 8);
    REQUIRE(RuntimeOf(module)->computeSubmit() == Result::YIELD);
    REQUIRE(stream.size() == 0);

    TestScript().budget = 8;
    REQUIRE(WaitFor([&] { return stream.size() == 8; }));
    REQUIRE(RuntimeOf(module)->computeSubmit() == Result::SUCCESS);
    for (U64 i = 0; i < output.size(); ++i) {
        REQUIRE(output.data<CF32>()[i].real() == 40.0f + static_cast<F32>(i));
    }
    REQUIRE(std::any_cast<U64>(output.attribute(std::string(BufferLostSamplesAttribute))) == 0);
    F64 bufferLoss = 1.0;
    REQUIRE(module->readout("bufferLoss", bufferLoss) == Result::SUCCESS);
    REQUIRE(bufferLoss == 0.0);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR recordings report no loss through a resampler or across channels",
                 "[modules][sdr][capture][recording]") {
    TestScript().counter = true;
    TestScript().budget = 0;
    auto config = ScriptedConfig();
    bool resample = false;
    SECTION("rational resampler") {
        resample = true;
    }
    SECTION("two channels") {
        TestScript().receiveChannels = 2;
        config.channels = 2;
    }

    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("radio", config, {}) == Result::SUCCESS);
    const auto& stream = module->getImpl<Modules::SdrImpl>()->*SdrImplAccess::streamMember();

    std::vector<std::shared_ptr<Module>> chain{module};
    if (resample) {
        std::shared_ptr<Module> resampler;
        REQUIRE(Registry::BuildModule("rational_resampler", DeviceType::CPU, RuntimeType::NATIVE,
                                      "generic", resampler) == Result::SUCCESS);
        Modules::RationalResampler resamplerConfig;
        resamplerConfig.decimation = 4;
        REQUIRE(resampler->create("resampler", resamplerConfig,
                                  {{"buffer", module->outputs().at("signal")}}) ==
                Result::SUCCESS);
        chain.push_back(resampler);
    }

    const auto base = std::filesystem::temp_directory_path() /
                      Platform::PathFromUtf8(resample ? "jst_test_sdr_recording_resampled"
                                                      : "jst_test_sdr_recording_channels");
    Modules::FileWriter writerConfig;
    writerConfig.filepath = Platform::PathToUtf8(base);
    writerConfig.fileFormat = "sigmf";
    writerConfig.overwrite = true;
    writerConfig.recording = true;
    std::shared_ptr<Module> writer;
    REQUIRE(Registry::BuildModule("file_writer", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", writer) == Result::SUCCESS);
    REQUIRE(writer->create("writer", writerConfig,
                           {{"buffer", chain.back()->outputs().begin()->second}}) ==
            Result::SUCCESS);
    chain.push_back(writer);

    for (U64 frame = 0; frame < 6; ++frame) {
        TestScript().budget = 8;
        REQUIRE(WaitFor([&] { return stream.size() == 8; }));
        for (const auto& step : chain) {
            REQUIRE(RuntimeOf(step)->computeSubmit() == Result::SUCCESS);
        }
    }

    for (auto it = chain.rbegin(); it != chain.rend() - 1; ++it) {
        REQUIRE((*it)->destroy() == Result::SUCCESS);
    }

    auto metaPath = base;
    metaPath += ".sigmf-meta";
    std::ifstream metaFile(metaPath);
    const auto meta = nlohmann::json::parse(metaFile);
    REQUIRE(meta["global"]["cyberether:buffer_lost_samples"] == 0);
    REQUIRE(meta["global"]["cyberether:radio_lost_samples"] == 0);
    REQUIRE(meta["global"]["cyberether:radio_gaps"] == 0);
    REQUIRE(meta["annotations"].empty());

    metaFile.close();
    std::filesystem::remove(metaPath);
    auto dataPath = base;
    dataPath += ".sigmf-data";
    std::filesystem::remove(dataPath);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR live retunes of a timestamped stream emit only settled new-frequency frames",
                 "[modules][sdr][metadata][retune]") {
    auto driver = ScriptedDriver();
    driver.stream = [](const Radio::Device::Info& info, std::unique_ptr<Radio::Stream>& stream) {
        stream = std::make_unique<FifoStream>(info);
        return Result::SUCCESS;
    };
    Radio::Device::Override(std::vector<Radio::Device::Driver>{driver});
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", ScriptedConfig(), {}) == Result::SUCCESS);
    const auto runtime = RuntimeOf(module);
    const auto& output = module->outputs().at("signal").tensor;
    const auto frame = [&] {
        REQUIRE(WaitFor([&] { return runtime->computeSubmit() == Result::SUCCESS; }));
    };

    frame();
    REQUIRE(output.data<CF32>()[0].real() == 100.0f);
    REQUIRE(module->reconfigure({{"frequency", 250.0e6f}}) == Result::SUCCESS);
    for (int i = 0; i < 16; ++i) {
        frame();
        REQUIRE(AttributeOf(output, "frequency") == 250.0e6f);
        for (U64 j = 0; j < output.size(); ++j) {
            REQUIRE(output.data<CF32>()[j].real() == 250.0f);
        }
    }
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR frequency edits only retune and other edits only touch what changed",
                 "[modules][sdr][retune][latency]") {
    TestScript().budget = 0;
    auto config = ScriptedConfig();
    config.biasTee = true;
    config.automaticGain = false;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    const auto& stream = sdr->*SdrImplAccess::streamMember();
    const auto calls = [&] {
        const auto all = TestScript().calls();
        const auto created = std::find(all.begin(), all.end(), "start");
        return std::vector<std::string>(created + 1, all.end());
    };
    REQUIRE(calls().empty());

    // A frequency edit uses only the tuning path. Sample rate, gain, Bias-T,
    // and the stream setup stay as they were.
    const U64 generation = stream.metadata().generation;
    REQUIRE(module->reconfigure({{"frequency", 250.0e6f}}) == Result::SUCCESS);
    REQUIRE(WaitFor([&] { return sdr->getApplied().frequency == 250.0e6; }));
    REQUIRE(calls() == std::vector<std::string>{"tune:250"});
    const auto applied = sdr->getApplied();
    REQUIRE(applied.frequency == 250.0e6);
    REQUIRE(applied.sampleRate == 2.0e6);
    REQUIRE_FALSE(applied.automaticGain);
    REQUIRE(applied.biasTee);
    REQUIRE(stream.metadata().generation > generation);
    REQUIRE(stream.metadata().frequency == 250.0e6);

    // Unchanged values and block-only settings never reach the radio.
    REQUIRE(module->reconfigure({{"frequency", 250.0e6f}}) == Result::SUCCESS);
    REQUIRE(module->reconfigure({{"frequency", 250.0e6f}, {"sampleRate", 2.0e6f}}) ==
            Result::SUCCESS);
    REQUIRE(calls() == std::vector<std::string>{"tune:250"});

    // Rate and gain changes need the full configuration path.
    REQUIRE(module->reconfigure({{"sampleRate", 4.0e6f}}) == Result::SUCCESS);
    REQUIRE(WaitFor([&] { return sdr->getApplied().sampleRate == 4.0e6; }));
    REQUIRE(calls() == std::vector<std::string>{"tune:250", "stop", "configure:250", "start"});
    REQUIRE(sdr->getApplied().sampleRate == 4.0e6);
    REQUIRE(sdr->getApplied().frequency == 250.0e6);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR live edits finish synchronously and failed transactions remain retryable",
                 "[modules][sdr][reconfigure][control]") {
    TestScript().budget = 0;
    TestScript().readDelay = std::chrono::milliseconds(10);
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    auto config = ScriptedConfig();
    config.automaticGain = false;
    REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
    REQUIRE(WaitFor([] { return TestScript().activeReads > 0; }));
    auto* sdr = module->getImpl<Modules::SdrImpl>();

    Parser::Map edit;
    std::string failure;
    SECTION("frequency") {
        edit = {{"frequency", 300.0e6f}};
        failure = "tune:300";
    }
    SECTION("sample rate") {
        edit = {{"sampleRate", 4.0e6f}};
        edit["frequency"] = 300.0e6f;
        failure = "configure:300";
    }
    SECTION("automatic gain") {
        edit = {{"automaticGain", true}};
        failure = "mode:true";
    }
    SECTION("manual gain after a successful retune") {
        edit = {{"frequency", 300.0e6f}, {"manualGain", 40.0f}};
        failure = "gain:40";
    }
    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().failAt = failure;
    }
    REQUIRE(module->reconfigure(edit) == Result::ERROR);
    REQUIRE(sdr->getApplied().frequency == config.frequency);
    REQUIRE(sdr->getApplied().sampleRate == config.sampleRate);
    REQUIRE(sdr->getApplied().automaticGain == config.automaticGain);
    REQUIRE(sdr->getApplied().gain == config.manualGain);
    Parser::Map before;
    Parser::Map retained;
    REQUIRE(config.serialize(before) == Result::SUCCESS);
    REQUIRE(module->config(retained) == Result::SUCCESS);
    REQUIRE(retained == before);

    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().failAt.clear();
    }
    REQUIRE(module->reconfigure(edit) == Result::SUCCESS);
    REQUIRE(config.deserialize(edit) == Result::SUCCESS);
    REQUIRE(sdr->getApplied().frequency == config.frequency);
    REQUIRE(sdr->getApplied().sampleRate == config.sampleRate);
    REQUIRE(sdr->getApplied().automaticGain == config.automaticGain);
    REQUIRE(sdr->getApplied().gain == config.manualGain);
    REQUIRE(TestScript().concurrentChanges == 0);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR failed restoration reaches the scheduler before another receive",
                 "[modules][sdr][reconfigure][control][restore]") {
    TestScript().budget = 0;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    const auto config = ScriptedConfig();
    REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    SdrImplAccess::pauseReceiver(*sdr);
    const auto runtime = RuntimeOf(module);
    REQUIRE(runtime->computeSubmit() == Result::YIELD);
    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().failAt = "configure";
    }
    REQUIRE(module->reconfigure({{"sampleRate", 4.0e6f}}) == Result::ERROR);
    REQUIRE(runtime->computeSubmit() == Result::ERROR);
    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().failAt.clear();
    }
    REQUIRE(module->reconfigure({{"sampleRate", 4.0e6f}}) == Result::RECREATE);
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR block-only edits leave the radio untouched",
                 "[modules][sdr][block][retune][latency]") {
    TestScript().budget = 0;
    Blocks::Sdr config;
    config.deviceString = Selector;
    config.numberOfBatches = 1;
    config.numberOfTimeSamples = 8;
    REQUIRE(flowgraph->blockCreate("radio", config, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);
    const auto calls = TestScript().calls();
    REQUIRE(flowgraph->blockReconfigure("radio", {{"frequencyStep", 25000.0f}}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);
    REQUIRE(TestScript().calls() == calls);
    REQUIRE(flowgraph->blockReconfigure("radio", {{"frequency", 101.1e6f}}) == Result::SUCCESS);
    auto expected = calls;
    expected.push_back("tune:101");
    REQUIRE(WaitFor([&] { return TestScript().calls() == expected; }));
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR startup failures release the device and its antenna power",
                 "[modules][sdr][lifecycle][bias-tee]") {
    auto config = ScriptedConfig();
    config.biasTee = true;

    SECTION("normal lifecycle disables Bias-T on teardown") {
        const auto module = BuildSdrModule();
        REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
        REQUIRE(module->destroy() == Result::SUCCESS);
        REQUIRE(TestScript().calls() == std::vector<std::string>{
            "open", "configure:100", "biastee:true", "start", "stop", "biastee:false", "close",
        });
    }

    SECTION("failed startup closes the device") {
        TestScript().failAt = "configure";
        const auto module = BuildSdrModule();
        REQUIRE(module->create("test", config, {}) == Result::ERROR);
        REQUIRE(TestScript().calls() == std::vector<std::string>{"open", "configure:100", "close"});
    }

    SECTION("repeated open and close cycles reuse the device") {
        const auto module = BuildSdrModule();
        for (int i = 0; i < 3; ++i) {
            REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
        REQUIRE(TestScript().opens == 3);
        const auto calls = TestScript().calls();
        REQUIRE(std::count(calls.begin(), calls.end(), "close") == 3);
        REQUIRE(std::count(calls.begin(), calls.end(), "biastee:false") == 3);
    }
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR receive failures reach the scheduler",
                 "[modules][sdr][receive]") {
    TestScript().budget = 0;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("test", ScriptedConfig(), {}) == Result::SUCCESS);
    REQUIRE(module->context()->scheduler()->hasPendingCompute() == Result::TIMEOUT);
    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().nextRead = Radio::Device::Capture{.status = Radio::Device::Status::Disconnected,
                                               .error = "unplugged"};
    }
    REQUIRE(WaitFor([&] {
        return module->context()->scheduler()->hasPendingCompute() == Result::ERROR;
    }));
    REQUIRE(RuntimeOf(module)->computeSubmit() == Result::ERROR);
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR loss bar separates buffer overwrites from device gaps",
                 "[modules][sdr][metrics]") {
    TestScript().budget = 0;
    Blocks::Sdr config;
    config.deviceString = Selector;
    config.frequency = 100.0e6f;
    config.numberOfBatches = 1;
    config.numberOfTimeSamples = 8;
    config.bufferMultiplier = 1;
    REQUIRE(flowgraph->blockCreate("radio", config, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);

    const auto metric = [&](const std::string& name) {
        std::vector<Flowgraph::View::MetricEntry> metrics;
        REQUIRE(flowgraph->view().metrics("radio", metrics) == Result::SUCCESS);
        const auto it = std::find_if(metrics.begin(), metrics.end(), [&](const auto& entry) {
            return entry.name == name;
        });
        REQUIRE(it != metrics.end());
        REQUIRE(Parser::Get<std::string>(it->format, "type") == "progressbar");
        return std::any_cast<std::pair<std::string, F32>>(it->value);
    };

    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().nextRead = Radio::Device::Capture{.status = Radio::Device::Status::Discontinuity, .lost = 64};
    }
    REQUIRE(WaitFor([&] { return metric("bufferLoss").first == "0.0% (1 GAP)"; }));
    REQUIRE(metric("bufferLoss").second == 0.0f);

    // Twenty samples into an eight-sample buffer overwrite twelve.
    TestScript().budget = 20;
    REQUIRE(WaitFor([&] { return TestScript().budget == 0; }));
    REQUIRE(WaitFor([&] { return metric("bufferLoss").second > 0.0f; }));
    REQUIRE(metric("bufferLoss") == std::pair<std::string, F32>{"60.0% (1 GAP)", 0.6f});
    REQUIRE(metric("throughput").first.ends_with("/ 16.0 MB/s"));
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR blocks offer Auto and the radio's filter widths in one dropdown",
                 "[modules][sdr][block][bandwidth]") {
    TestScript().budget = 0;
    Blocks::Sdr config;
    config.deviceString = Selector;
    config.numberOfBatches = 1;
    config.numberOfTimeSamples = 8;
    REQUIRE(flowgraph->blockCreate("radio", config, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);

    const auto field = [&] {
        const auto view = viewBlock("radio");
        const auto entry = std::find_if(view.interfaceConfigs.begin(), view.interfaceConfigs.end(),
                                        [](const auto& item) { return item.name == "bandwidth"; });
        REQUIRE(entry != view.interfaceConfigs.end());
        return entry->format;
    };
    const auto format = field();
    REQUIRE(Parser::Get<std::string>(format, "type") == "dropdown");
    REQUIRE(Parser::Get<bool>(format, "advanced"));
    const auto options = Parser::Get<std::vector<Parser::Map>>(format, "options");
    REQUIRE(Parser::Get<std::string>(options.front(), "label") == "Auto");
    REQUIRE(Parser::Get<std::string>(options.front(), "value") == "0");
    REQUIRE(std::any_of(options.begin(), options.end(), [](const auto& option) {
        return Parser::Get<std::string>(option, "label") == "1.5 MHz";
    }));
    REQUIRE(std::none_of(options.begin(), options.end(), [](const auto& option) {
        return Parser::Get<std::string>(option, "label") == "28 MHz";
    }));

    REQUIRE(flowgraph->blockReconfigure("radio", {{"bandwidth", 1.5e6f}}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);
    const auto calls = TestScript().calls();
    REQUIRE(std::find(calls.begin(), calls.end(), "bandwidth:1500") != calls.end());
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR blocks offer CF32 and the radio's integer formats",
                 "[modules][sdr][block][format]") {
    TestScript().budget = 0;
    Blocks::Sdr config;
    config.deviceString = Selector;
    config.numberOfBatches = 1;
    config.numberOfTimeSamples = 8;
    REQUIRE(flowgraph->blockCreate("radio", config, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);

    const auto view = viewBlock("radio");
    const auto entry = std::find_if(view.interfaceConfigs.begin(), view.interfaceConfigs.end(),
                                    [](const auto& item) { return item.name == "sampleFormat"; });
    REQUIRE(entry != view.interfaceConfigs.end());
    REQUIRE(Parser::Get<std::string>(entry->format, "type") == "dropdown");
    REQUIRE(Parser::Get<bool>(entry->format, "advanced"));
    const auto options = Parser::Get<std::vector<Parser::Map>>(entry->format, "options");
    REQUIRE(options.size() == 2);
    REQUIRE(Parser::Get<std::string>(options[0], "value") == "CF32");
    REQUIRE(Parser::Get<std::string>(options[1], "value") == "CI16");
    REQUIRE(Parser::Get<std::string>(options[1], "label") == "CI16 (12-bit)");

    REQUIRE(flowgraph->blockReconfigure("radio", {{"sampleFormat", std::string("CI16")}}) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR blocks list fixed sample rates even when the radio rejects the rate",
                 "[modules][sdr][block][selection]") {
    TestScript().budget = 0;
    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().sampleRates = {{10.0e6, 10.0e6}, {2.5e6, 2.5e6}};
        TestScript().failAt = "configure";
    }
    Blocks::Sdr config;
    config.deviceString = Selector;
    config.numberOfBatches = 1;
    config.numberOfTimeSamples = 8;
    REQUIRE(flowgraph->blockCreate("radio", config, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Errored);

    const auto format = [&] {
        const auto view = viewBlock("radio");
        const auto field = std::find_if(view.interfaceConfigs.begin(), view.interfaceConfigs.end(),
                                        [](const auto& entry) { return entry.name == "sampleRate"; });
        REQUIRE(field != view.interfaceConfigs.end());
        return field->format;
    };
    REQUIRE(Parser::Get<std::string>(format(), "type") == "dropdown");
    std::vector<std::pair<std::string, std::string>> rates;
    for (const auto& option : Parser::Get<std::vector<Parser::Map>>(format(), "options")) {
        rates.emplace_back(Parser::Get<std::string>(option, "label"),
                           Parser::Get<std::string>(option, "value"));
    }
    REQUIRE(rates == std::vector<std::pair<std::string, std::string>>{
        {"2.5 MHz", "2500000"},
        {"10 MHz", "1e+07"},
    });

    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().failAt.clear();
    }
    REQUIRE(flowgraph->blockReconfigure("radio", {{"sampleRate", std::string("1e+07")}}) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);
    REQUIRE(Parser::Get<F32>(viewBlock("radio").config, "sampleRate") == 10.0e6f);
    REQUIRE(Parser::Get<std::string>(format(), "type") == "dropdown");

    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().sampleRates.clear();
    }
    REQUIRE(flowgraph->blockReconfigure("radio", {{"antenna", std::string("RX2")}}) ==
            Result::SUCCESS);
    REQUIRE(Parser::Get<std::string>(format(), "type") == "float");
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR blocks list direct devices and keep saved selections",
                 "[modules][sdr][block][selection]") {
    Blocks::Sdr config;
    config.numberOfBatches = 1;
    config.numberOfTimeSamples = 8;
    REQUIRE(flowgraph->blockCreate("radio", config, {}) == Result::SUCCESS);
    auto block = viewBlock("radio");
    REQUIRE(block.state == Block::State::Incomplete);
    REQUIRE(TestScript().opens == 0);

    const auto options = [&] {
        const auto view = viewBlock("radio");
        const auto field = std::find_if(view.interfaceConfigs.begin(), view.interfaceConfigs.end(),
                                        [](const auto& entry) { return entry.name == "deviceString"; });
        REQUIRE(field != view.interfaceConfigs.end());
        return Parser::Get<std::vector<Parser::Map>>(field->format, "options");
    };
    const auto listed = options();
    REQUIRE(listed.size() == 2);
    REQUIRE(listed.front() == Parser::Map{{"label", "None"}, {"value", ""}});
    REQUIRE(Parser::Get<std::string>(listed.back(), "label") == "Scripted Radio");
    REQUIRE(Parser::Get<std::string>(listed.back(), "value") == Selector);
    REQUIRE(Parser::Get<std::string>(listed.back(), "name") == "Scripted Radio");
    REQUIRE(Parser::Get<std::string>(listed.back(), "driverLabel") == "scripted");

    REQUIRE(flowgraph->blockReconfigure("radio", {{"deviceString", Selector}}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);
    const auto saved = viewBlock("radio").config;
    REQUIRE(Parser::Get<std::string>(saved, "deviceString") == Selector);

    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().devices.clear();
    }
    Radio::Device::ClearCache();
    REQUIRE(flowgraph->blockRecreate("radio", saved) == Result::SUCCESS);
    block = viewBlock("radio");
    REQUIRE(block.state == Block::State::Incomplete);
    REQUIRE(block.diagnostic.find("was not found") != std::string::npos);
    const auto configured = options().back();
    REQUIRE(Parser::Get<std::string>(configured, "label") == "Configured device");
    REQUIRE(Parser::Get<std::string>(configured, "value") == Selector);
    REQUIRE(Parser::Get<bool>(configured, "missing"));
    REQUIRE(Parser::Get<std::string>(block.config, "deviceString") == Selector);

    REQUIRE(flowgraph->blockReconfigure("radio", {{"deviceString", ""}}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Incomplete);
    REQUIRE(TestScript().opens == 1);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR multi-channel radios without antennas ignore the single-channel antenna",
                 "[modules][sdr][multi-channel]") {
    TestScript().receiveChannels = 2;
    TestScript().antennas = false;
    auto config = ScriptedConfig();
    config.channels = 2;
    config.antenna = "LNAW";
    config.antennas = {"LNAW", "LNAW"};
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("multi", config, {}) == Result::SUCCESS);
    const auto calls = TestScript().calls();
    REQUIRE(std::find(calls.begin(), calls.end(), "antennas") == calls.end());
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR multi-channel tensors slice into aligned receiver streams",
                 "[modules][sdr][multi-channel]") {
    TestScript().receiveChannels = 3;
    TestScript().readLimit = 3;
    TestScript().counter = true;
    TestScript().budget = 12;
    auto config = ScriptedConfig();
    config.channels = 3;
    config.automaticGain = false;
    config.manualGain = 19.0f;
    config.manualGains = {19.0f, 25.0f, 15.0f};
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("multi", config, {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    const auto& queue = sdr->*SdrImplAccess::streamMember();
    const auto runtime = RuntimeOf(module);
    const auto& output = module->outputs().at("signal").tensor;
    REQUIRE(module->outputs().size() == 1);
    REQUIRE(output.shape() == Shape{3, 1, 8});
    SignalAxes axes;
    REQUIRE(ResolveSignalAxes(output, axes) == Result::SUCCESS);
    REQUIRE(axes.channel == 0);
    REQUIRE(axes.batch == 1);
    REQUIRE(axes.sample == 2);
    REQUIRE(sdr->getApplied().gain == 19.0);
    REQUIRE(sdr->getApplied().channelGains == std::vector<F64>{19.0, 25.0, 15.0});

    std::vector<std::shared_ptr<Module>> slices;
    for (U64 channel = 0; channel < config.channels; ++channel) {
        std::shared_ptr<Module> slice;
        REQUIRE(Registry::BuildModule("slice", DeviceType::CPU, RuntimeType::NATIVE,
                                      "generic", slice) == Result::SUCCESS);
        Modules::Slice selection;
        selection.slice = jst::fmt::format("[{}, ...]", channel);
        REQUIRE(slice->create("rx", selection,
                              {{"buffer", module->outputs().at("signal")}}) ==
                Result::SUCCESS);
        const auto& selected = slice->outputs().at("buffer").tensor;
        REQUIRE(selected.shape() == Shape{1, 8});
        REQUIRE(selected.contiguous());
        REQUIRE(selected.data<CF32>() == output.data<CF32>() + channel * 8);
        REQUIRE(ResolveSignalAxes(selected, axes) == Result::SUCCESS);
        REQUIRE_FALSE(axes.channel.has_value());
        REQUIRE(axes.batch == 0);
        REQUIRE(axes.sample == 1);
        slices.push_back(slice);
    }
    const auto checkFrame = [&] {
        REQUIRE(WaitFor([&] { return queue.size() >= 8; }));
        auto* scheduler = dynamic_cast<Scheduler::Context*>(sdr);
        REQUIRE(scheduler->hasPendingCompute() == Result::SUCCESS);
        REQUIRE(runtime->computeSubmit() == Result::SUCCESS);
        for (U64 channel = 1; channel < config.channels; ++channel) {
            const auto& selected = slices[channel]->outputs().at("buffer").tensor;
            for (U64 i = 0; i < 8; ++i) {
                REQUIRE(selected.data<CF32>()[i] ==
                        -static_cast<F32>(channel) * output.data<CF32>()[i]);
            }
            REQUIRE(AttributeOf(selected, "frequency") ==
                    AttributeOf(output, "frequency"));
            REQUIRE(AttributeOf(selected, "sampleRate") ==
                    AttributeOf(output, "sampleRate"));
        }
    };
    checkFrame();
    REQUIRE(WaitFor([&] {
        std::pair<F32, F32> throughput;
        return module->readout("throughput", throughput) == Result::SUCCESS && throughput.second == 48.0f;
    }));
    REQUIRE(WaitFor([&] { return queue.size() == 4; }));
    REQUIRE(module->reconfigure({{"frequency", F32{250.0e6}}}) == Result::SUCCESS);
    REQUIRE(queue.size() == 0);
    TestScript().budget = 8;
    checkFrame();
    REQUIRE(AttributeOf(output, "frequency") == 250.0e6f);
    REQUIRE(module->reconfigure({{"sampleRate", F32{4.0e6}}}) == Result::SUCCESS);
    TestScript().budget = 8;
    checkFrame();
    REQUIRE(AttributeOf(output, "sampleRate") == 4.0e6f);
    REQUIRE(module->reconfigure({{"manualGain", F32{25.0f}}}) == Result::SUCCESS);
    REQUIRE(sdr->getApplied().gain == 25.0);
    REQUIRE(sdr->getApplied().channelGains == std::vector<F64>{19.0, 25.0, 15.0});
    const auto generation = queue.metadata().generation;
    REQUIRE(module->reconfigure({{"manualGains", std::vector<F32>{19.0f, 70.0f}}}) ==
            Result::SUCCESS);
    REQUIRE(queue.metadata().generation == generation);
    REQUIRE(sdr->manualGain == 25.0f);
    REQUIRE(sdr->manualGains == std::vector<F32>{19.0f, 70.0f});
    REQUIRE(sdr->getApplied().channelGains == std::vector<F64>{19.0, 60.0, 25.0});
    REQUIRE(module->reconfigure({{"automaticGain", true}}) == Result::SUCCESS);
    REQUIRE(queue.metadata().generation == generation);
    REQUIRE(sdr->getApplied().automaticGain);
    for (const auto& slice : slices) {
        REQUIRE(slice->destroy() == Result::SUCCESS);
    }
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR channel count changes preserve the single output connection",
                 "[modules][sdr][multi-channel][block]") {
    TestScript().receiveChannels = 2;
    TestScript().budget = 0;
    TestScript().devices = {{.serial = "dual", .label = "Scripted Radio"}};
    Blocks::Sdr config;
    config.deviceString = "driver=scripted,serial=dual";
    config.numberOfBatches = 1;
    config.numberOfTimeSamples = 8;
    REQUIRE(flowgraph->blockCreate("radio", config, {}) == Result::SUCCESS);
    REQUIRE(viewBlock("radio").state == Block::State::Created);
    REQUIRE(viewBlock("radio").outputs.at("signal").tensor.shape() == Shape{1, 8});
    const auto created = viewBlock("radio");
    REQUIRE(std::any_of(created.interfaceConfigs.begin(), created.interfaceConfigs.end(),
                        [](const auto& field) { return field.name == "channels"; }));
    REQUIRE(flowgraph->blockCreate("consumer", "flowgraph_test_pass", {}, {}) ==
            Result::SUCCESS);
    REQUIRE(flowgraph->blockConnect("consumer", "buffer", "radio", "signal") ==
            Result::SUCCESS);
    REQUIRE(flowgraph->blockReconfigure("radio", {{"channels", U64{2}}}) ==
            Result::SUCCESS);
    auto block = viewBlock("radio");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(std::none_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                         [](const auto& field) { return field.name == "manualGains"; }));
    REQUIRE(flowgraph->blockReconfigure("radio", {{"automaticGain", false}}) ==
            Result::SUCCESS);
    block = viewBlock("radio");
    REQUIRE(std::any_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                        [](const auto& field) { return field.name == "manualGains"; }));
    REQUIRE(std::none_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                         [](const auto& field) { return field.name == "manualGain"; }));
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(block.outputs.size() == 1);
    REQUIRE(block.outputs.at("signal").tensor.shape() == Shape{2, 1, 8});
    REQUIRE(std::none_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                         [](const auto& field) { return field.name == "antenna"; }));
    REQUIRE(viewBlock("consumer").state == Block::State::Created);
    REQUIRE(viewBlock("consumer").inputs.at("buffer").tensor.shape() == Shape{2, 1, 8});
    Blocks::Slice selection;
    selection.slice = "[1, ...]";
    REQUIRE(flowgraph->blockCreate("select_rx2", selection, {}) == Result::SUCCESS);
    REQUIRE(flowgraph->blockConnect("select_rx2", "buffer", "radio", "signal") ==
            Result::SUCCESS);
    REQUIRE(viewBlock("select_rx2").state == Block::State::Created);
    REQUIRE(viewBlock("select_rx2").outputs.at("buffer").tensor.shape() == Shape{1, 8});
    REQUIRE(flowgraph->blockReconfigure("radio", {{"channels", U64{1}}}) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("radio").outputs.at("signal").tensor.shape() == Shape{1, 8});
    REQUIRE(viewBlock("consumer").state == Block::State::Created);
    REQUIRE(viewBlock("consumer").inputs.at("buffer").tensor.shape() == Shape{1, 8});
    REQUIRE(viewBlock("select_rx2").state != Block::State::Created);
    REQUIRE(flowgraph->blockReconfigure("radio", {{"channels", U64{2}}}) ==
            Result::SUCCESS);
    REQUIRE(viewBlock("select_rx2").state == Block::State::Created);
    REQUIRE(viewBlock("select_rx2").outputs.at("buffer").tensor.shape() == Shape{1, 8});
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR block hides Channels on single RX radios",
                 "[modules][sdr][multi-channel][block]") {
    TestScript().budget = 0;
    TestScript().devices = {{.serial = "single", .label = "Scripted Radio"}};
    Blocks::Sdr config;
    config.deviceString = "driver=scripted,serial=single";
    REQUIRE(flowgraph->blockCreate("radio", config, {}) == Result::SUCCESS);
    const auto block = viewBlock("radio");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(std::none_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                         [](const auto& field) { return field.name == "channels"; }));
    REQUIRE(std::any_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                        [](const auto& field) { return field.name == "antenna"; }));
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR block offers Channels for reordered device selections",
                 "[modules][sdr][multi-channel][block]") {
    TestScript().receiveChannels = 2;
    TestScript().budget = 0;
    TestScript().devices = {{.serial = "reordered", .label = "Scripted Radio"}};
    Blocks::Sdr config;
    config.deviceString = "serial=reordered,driver=scripted";
    REQUIRE(flowgraph->blockCreate("radio", config, {}) == Result::SUCCESS);
    const auto block = viewBlock("radio");
    REQUIRE(block.state == Block::State::Created);
    REQUIRE(std::any_of(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                        [](const auto& field) { return field.name == "channels"; }));
}

TEST_CASE_METHOD(ScriptedFlowgraph,
                 "SDR block bounds the Channels options for oversized saved values",
                 "[modules][sdr][multi-channel][block]") {
    TestScript().receiveChannels = 2;
    TestScript().budget = 0;
    TestScript().devices = {{.serial = "oversized", .label = "Scripted Radio"}};
    Blocks::Sdr config;
    config.deviceString = "driver=scripted,serial=oversized";
    config.channels = 1000000000;
    static_cast<void>(flowgraph->blockCreate("radio", config, {}));
    const auto block = viewBlock("radio");
    REQUIRE(block.state != Block::State::Created);
    const auto field = std::find_if(block.interfaceConfigs.begin(), block.interfaceConfigs.end(),
                                    [](const auto& entry) { return entry.name == "channels"; });
    REQUIRE(field != block.interfaceConfigs.end());
    REQUIRE(Parser::Get<std::vector<Parser::Map>>(field->format, "options").size() == 3);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR multi-channel configuration fails clearly on single RX radios",
                 "[modules][sdr][multi-channel][compatibility]") {
    auto config = ScriptedConfig();
    config.channels = 2;
    const auto module = BuildSdrModule();
    REQUIRE(module->create("dual", config, {}) == Result::ERROR);
    REQUIRE(JST_LOG_LAST_ERROR().find("more than Scripted Radio supports (1)") !=
            std::string::npos);
    REQUIRE(module->state() == Module::State::DESTROYED);
}

TEST_CASE_METHOD(
    ScriptedDrivers,
    "SDR multi-channel startup failures release the radio and shared antenna power",
    "[modules][sdr][multi-channel][lifecycle]") {
    TestScript().receiveChannels = 2;
    TestScript().failAt = "channels:2";
    auto config = ScriptedConfig();
    config.channels = 2;
    config.biasTee = true;
    const auto module = BuildSdrModule();
    REQUIRE(module->create("dual", config, {}) == Result::ERROR);
    const auto calls = TestScript().calls();
    REQUIRE(std::find(calls.begin(), calls.end(), "channels:2") != calls.end());
    REQUIRE(std::find(calls.begin(), calls.end(), "biastee:false") != calls.end());
    REQUIRE(calls.back() == "close");
    REQUIRE(module->state() == Module::State::DESTROYED);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR multi-channel device disconnection stops both outputs",
                 "[modules][sdr][multi-channel][lifecycle]") {
    TestScript().receiveChannels = 2;
    TestScript().budget = 0;
    auto config = ScriptedConfig();
    config.channels = 2;
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("dual", config, {}) == Result::SUCCESS);
    {
        std::lock_guard lock(TestScript().mutex);
        TestScript().nextRead = Radio::Device::Capture{
            .status = Radio::Device::Status::Disconnected, .error = "unplugged"};
    }
    const auto runtime = RuntimeOf(module);
    REQUIRE(WaitFor([&] { return runtime->computeSubmit() == Result::ERROR; }));
    REQUIRE(module->outputs().contains("signal"));
    REQUIRE(module->outputs().size() == 1);
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR multi-channel gains clamp per receiver without drifting across retunes",
                 "[modules][sdr][multi-channel][gain]") {
    TestScript().receiveChannels = 2;
    TestScript().budget = 0;
    auto config = ScriptedConfig();
    config.channels = 2;
    config.automaticGain = false;
    config.manualGain = 100.0f;
    config.manualGains = {40.0f, 100.0f};
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("multi", config, {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    REQUIRE(sdr->manualGain == 60.0f);
    REQUIRE(sdr->getApplied().gain == 60.0);
    REQUIRE(sdr->getApplied().channelGains == std::vector<F64>{40.0, 60.0});
    REQUIRE(module->reconfigure({{"frequency", F32{250.0e6}}}) == Result::SUCCESS);
    REQUIRE(sdr->manualGain == 60.0f);
    REQUIRE(sdr->getApplied().gain == 60.0);
    REQUIRE(sdr->getApplied().channelGains == std::vector<F64>{40.0, 60.0});
    REQUIRE(sdr->manualGains == std::vector<F32>{40.0f, 100.0f});
}

TEST_CASE_METHOD(ScriptedDrivers,
                 "SDR single-channel streams ignore Manual Gains",
                 "[modules][sdr][multi-channel][gain]") {
    TestScript().budget = 0;
    auto config = ScriptedConfig();
    config.automaticGain = false;
    config.manualGain = 20.0f;
    config.manualGains = {5.0f};
    const auto module = BuildSdrModule();
    const ModuleCleanup cleanup{module};
    REQUIRE(module->create("single", config, {}) == Result::SUCCESS);
    auto* sdr = module->getImpl<Modules::SdrImpl>();
    REQUIRE(sdr->getApplied().gain == 20.0);
    REQUIRE(sdr->getApplied().channelGains == std::vector<F64>{20.0});
    REQUIRE(module->reconfigure({{"manualGains", std::vector<F32>{9.0f}}}) == Result::SUCCESS);
    REQUIRE(sdr->getApplied().channelGains == std::vector<F64>{20.0});
    const auto calls = TestScript().calls();
    REQUIRE(std::none_of(calls.begin(), calls.end(),
                         [](const auto& call) { return call.starts_with("gains:"); }));
}
