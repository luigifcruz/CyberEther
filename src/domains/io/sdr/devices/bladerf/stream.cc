#include "base.hh"

#include "../stream.hh"
#include "../../tools/samples.hh"
#include "../../tools/timestamp_filter.hh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <tuple>
#include <vector>

#if defined(JST_OS_WINDOWS)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include <libbladeRF.h>
#if defined(JST_OS_WINDOWS)
#undef ERROR
#undef FATAL
#endif

#include "jetstream/logger.hh"

namespace Jetstream::Radio {

namespace {

using Status = Device::Status;
using Clock = std::chrono::steady_clock;

constexpr F64 SettlingTime = 1.0e-3;
constexpr std::array<F64, 16> Bladerf1FilterWidths = {
    1.5e6, 1.75e6, 2.5e6, 2.75e6, 3.0e6, 3.84e6, 5.0e6, 5.5e6,
    6.0e6, 7.0e6, 8.75e6, 10.0e6, 12.0e6, 14.0e6, 20.0e6, 28.0e6,
};
constexpr unsigned SyncBuffers = 16;
constexpr unsigned HighRateSyncBuffers = 64;
constexpr F64 HighRateSyncThreshold = 30.72e6;
constexpr unsigned SyncBufferSize = 8192;
constexpr unsigned SyncTransfers = 8;
constexpr unsigned SyncTimeout = 3500;
constexpr U64 DrainSamples = 65536;
constexpr U64 MessageSamples = 508;
constexpr F64 MaxTotalSampleRate = 80.0e6;
constexpr F32 Q11Scale = 2048.0f;
constexpr bladerf_channel Channel = BLADERF_CHANNEL_RX(0);

U64 GainBand(const F64 frequency) {
    return frequency <= 1.3e9 ? 0 : frequency <= 4.0e9 ? 1 : 2;
}

std::vector<Device::Range> ToRanges(const bladerf_range* range) {
    if (!range) {
        return {};
    }
    return {{static_cast<F64>(range->min) * range->scale,
             static_cast<F64>(range->max) * range->scale}};
}

std::chrono::milliseconds Remaining(const Clock::time_point deadline) {
    const auto left =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
    return std::max(left, std::chrono::milliseconds(1));
}

Device::Capture Failed(const int status) {
    switch (status) {
        case BLADERF_ERR_TIMEOUT:
            return {.status = Status::Timeout};
        case BLADERF_ERR_NODEV:
            return {.status = Status::Disconnected, .error = "device disconnected"};
        default:
            return {.status = Status::Failure, .error = bladerf_strerror(status)};
    }
}

class BladeRfStream final : public Stream {
 public:
    ~BladeRfStream() override;

    Result connect(const Device::Info& info);
    F64 resolveGain(F64 gain, const std::optional<Device::Range>& range) const override;
    Device::Capture read(std::span<std::byte> samples, std::chrono::milliseconds timeout) override;
    Device::Capture readChannels(std::span<std::span<std::byte>> samples,
                                 std::chrono::milliseconds timeout) override;

 protected:
    Result validate(const Settings& settings) const override;
    Result apply(const Settings& settings) override;
    Result open() override;
    void close() override;
    void disableBiasTee() override;
    Result tune(F64 frequency) override;
    Result setAutomaticGain(bool automaticGain) override;
    Result setGain(F64 gain) override;
    Result setChannelGains(const std::vector<F64>& gains) override;

 private:
    Result setFrequency(F64 frequency);
    Result resynchronize(U64 settle);
    Result applyGainMode(bool requested, F64 gain);
    Result applyGain(F64 gain, bool force);

    bladerf* handle = nullptr;
    std::string board;
    bool biasTeeEnabled = false;
    bool streaming = false;
    U64 receiveChannels = 1;
    std::vector<F64> channelGains;
    U64 enabledChannels = 0;
    bool synchronized = false;
    U64 epoch = 0;
    U64 queueGeneration = 0;
    TimestampFilter timestamps;
    std::vector<I16> raw;
    std::vector<I16> drain;
    std::vector<CF32*> outputs;
    std::vector<I16*> words;
};

BladeRfStream::~BladeRfStream() {
    close();
    if (handle) {
        disableBiasTee();
        bladerf_close(handle);
    }
}

void BladeRfStream::disableBiasTee() {
    if (handle && biasTeeEnabled) {
        if (bladerf_set_bias_tee(handle, Channel, false) != 0) {
            JST_WARN("[SDR_BLADERF] Failed to disable Bias-T.");
            return;
        }
        biasTeeEnabled = false;
        appliedSettings.biasTee = false;
    }
}

Result BladeRfStream::validate(const Settings& settings) const {
    JST_CHECK(Stream::validate(settings));
    if (settings.receiveChannels == 2 && handle) {
        struct bladerf_version version = {};
        if (bladerf_fpga_version(handle, &version) != 0) {
            JST_ERROR("[SDR_BLADERF] Failed to query the FPGA version for multi-channel RX.");
            return Result::ERROR;
        }
        if (std::tuple{version.major, version.minor, version.patch} < std::tuple{0, 15, 3}) {
            JST_ERROR("[SDR_BLADERF] Multiple RX channels require FPGA v0.15.3 or newer for "
                      "correct timestamps, and the device has v{}.{}.{}. Load a compatible FPGA "
                      "image before enabling multiple channels.",
                      version.major, version.minor, version.patch);
            return Result::ERROR;
        }
    }
    if (settings.sampleRate * static_cast<F64>(settings.receiveChannels) > MaxTotalSampleRate) {
        JST_ERROR("[SDR_BLADERF] The total rate of {} channels at {:.3f} MHz exceeds the "
                  "{:.0f} MS/s that USB can carry. Lower Sample Rate to {:.3f} MHz or less.",
                  settings.receiveChannels, settings.sampleRate / 1e6, MaxTotalSampleRate / 1e6,
                  MaxTotalSampleRate / static_cast<F64>(settings.receiveChannels) / 1e6);
        return Result::ERROR;
    }
    return Result::SUCCESS;
}

Result BladeRfStream::connect(const Device::Info& info) {
    bladerf_devinfo devinfo;
    bladerf_init_devinfo(&devinfo);
    std::strncpy(devinfo.serial, info.serial.c_str(), BLADERF_SERIAL_LENGTH - 1);
    if (const int status = bladerf_open_with_devinfo(&handle, &devinfo); status != 0) {
        handle = nullptr;
        JST_ERROR("[SDR_BLADERF] Failed to open device '{}' ({}).", info.label,
                  bladerf_strerror(status));
        return Result::ERROR;
    }
    deviceInfo = info;
    board = bladerf_get_board_name(handle);

    const bladerf_range* frequency = nullptr;
    const bladerf_range* rate = nullptr;
    const bladerf_range* bandwidth = nullptr;
    if (bladerf_get_frequency_range(handle, Channel, &frequency) != 0 ||
        bladerf_get_sample_rate_range(handle, Channel, &rate) != 0 ||
        bladerf_get_bandwidth_range(handle, Channel, &bandwidth) != 0) {
        JST_ERROR("[SDR_BLADERF] Failed to query device ranges.");
        return Result::ERROR;
    }

    const bool second = board == "bladerf2";
    auto& caps = deviceCapabilities;
    caps.receiveChannels = bladerf_get_channel_count(handle, BLADERF_RX);
    caps.frequencyRanges = ToRanges(frequency);
    caps.sampleRateRanges = ToRanges(rate);
    caps.bandwidthRanges.clear();
    if (second) {
        caps.bandwidthRanges = ToRanges(bandwidth);
    } else {
        for (const F64 width : Bladerf1FilterWidths) {
            caps.bandwidthRanges.push_back({width, width});
        }
    }
    caps.automaticGain = second;
    caps.biasTee = second;
    caps.fullScale = Q11Scale;
    caps.formats = {{}, {DataType::CI16, Q11Scale}};
    caps.sweepSampleRate = second ? 30.72e6 : 20.0e6;
    caps.usableBandwidth = 0.8;
    caps.dcExclusion = 20.0e3;
    defaultSettlingTime = SettlingTime;
    return Result::SUCCESS;
}

Result BladeRfStream::apply(const Settings& settings) {
    if (settings.receiveChannels == 2) {
        struct bladerf_version version = {};
        if (bladerf_fpga_version(handle, &version) != 0) {
            JST_ERROR("[SDR_BLADERF] Failed to query the FPGA version for multi-channel RX.");
            return Result::ERROR;
        }
        if (std::tuple{version.major, version.minor, version.patch} < std::tuple{0, 15, 3}) {
            JST_ERROR("[SDR_BLADERF] Multiple RX channels require FPGA v0.15.3 or newer for "
                      "correct timestamps, and the device has v{}.{}.{}. Load a compatible FPGA "
                      "image before enabling multiple channels.",
                      version.major, version.minor, version.patch);
            return Result::ERROR;
        }
    }
    if (!Device::Range::Contains(deviceCapabilities.sampleRateRanges, settings.sampleRate)) {
        JST_ERROR("[SDR_BLADERF] Sample rate ({:.3f} MHz) not supported.",
                  settings.sampleRate / 1e6);
        return Result::ERROR;
    }
    if (settings.sampleRate * static_cast<F64>(settings.receiveChannels) > MaxTotalSampleRate) {
        JST_ERROR("[SDR_BLADERF] The total rate of {} channels at {:.3f} MHz exceeds the "
                  "{:.0f} MS/s that USB can carry. Lower Sample Rate to {:.3f} MHz or less.",
                  settings.receiveChannels, settings.sampleRate / 1e6, MaxTotalSampleRate / 1e6,
                  MaxTotalSampleRate / static_cast<F64>(settings.receiveChannels) / 1e6);
        return Result::ERROR;
    }
    if (!Device::Range::Contains(deviceCapabilities.frequencyRanges, settings.frequency)) {
        JST_ERROR("[SDR_BLADERF] Frequency ({:.3f} MHz) not supported. Use {}.",
                  settings.frequency / 1e6,
                  Device::Range::Describe(deviceCapabilities.frequencyRanges));
        return Result::ERROR;
    }
    if (!settings.antenna.empty() ||
        std::any_of(settings.channelAntennas.begin(), settings.channelAntennas.end(),
                    [](const auto& antenna) { return !antenna.empty(); })) {
        JST_ERROR("[SDR_BLADERF] Antenna selection is not supported.");
        return Result::ERROR;
    }
    if (settings.biasTee && !deviceCapabilities.biasTee) {
        JST_WARN("[SDR_BLADERF] Bias-T is not supported by this bladeRF.");
    }

    bladerf_sample_rate actualRate = 0;
    bladerf_bandwidth actualBandwidth = 0;
    const auto rate = static_cast<bladerf_sample_rate>(std::lround(settings.sampleRate));
    F64 requestedBandwidth = settings.bandwidth > 0.0
        ? settings.bandwidth
        : static_cast<F64>(rate) * 0.8;
    if (!deviceCapabilities.bandwidthRanges.empty()) {
        F64 minBw = deviceCapabilities.bandwidthRanges.front().minimum;
        F64 maxBw = deviceCapabilities.bandwidthRanges.front().maximum;
        for (const auto& range : deviceCapabilities.bandwidthRanges) {
            minBw = std::min(minBw, range.minimum);
            maxBw = std::max(maxBw, range.maximum);
        }
        requestedBandwidth = std::clamp(requestedBandwidth, minBw, maxBw);
    }
    requestedBandwidth = std::clamp(
        requestedBandwidth, 0.0, static_cast<F64>(std::numeric_limits<bladerf_bandwidth>::max()));
    const auto bandwidth = static_cast<bladerf_bandwidth>(std::llround(requestedBandwidth));
    if (bladerf_set_sample_rate(handle, Channel, rate, &actualRate) != 0) {
        JST_ERROR("[SDR_BLADERF] Failed to set the sample rate.");
        return Result::ERROR;
    }
    if (bladerf_set_bandwidth(handle, Channel, bandwidth, &actualBandwidth) != 0) {
        JST_ERROR("[SDR_BLADERF] Failed to set the filter bandwidth to {:.3f} MHz.",
                  static_cast<F64>(bandwidth) / 1e6);
        return Result::ERROR;
    }

    receiveChannels = settings.receiveChannels;
    channelGains = settings.channelGains;
    JST_CHECK(applyGainMode(settings.automaticGain, settings.gain));

    if (deviceCapabilities.biasTee && (settings.biasTee || biasTeeEnabled)) {
        if (bladerf_set_bias_tee(handle, Channel, settings.biasTee) != 0) {
            JST_ERROR("[SDR_BLADERF] Failed to set Bias-T.");
            return Result::ERROR;
        }
        biasTeeEnabled = settings.biasTee;
    }

    requestedSettings = settings;
    appliedSettings.sampleRate = actualRate;
    appliedSettings.antenna.clear();
    appliedSettings.biasTee = settings.biasTee && deviceCapabilities.biasTee;
    return setFrequency(settings.frequency);
}

Result BladeRfStream::open() {
    try {
        drain.resize(DrainSamples * 2 * requestedSettings.receiveChannels);
    } catch (const std::bad_alloc&) {
        JST_ERROR("[SDR_BLADERF] Failed to allocate the drain buffer.");
        return Result::ERROR;
    }
    const auto layout = requestedSettings.receiveChannels == 2 ? BLADERF_RX_X2 : BLADERF_RX_X1;
    const unsigned syncBuffers =
        requestedSettings.sampleRate * static_cast<F64>(requestedSettings.receiveChannels) >
            HighRateSyncThreshold
            ? HighRateSyncBuffers
            : SyncBuffers;
    if (bladerf_sync_config(handle, layout, BLADERF_FORMAT_SC16_Q11_META, syncBuffers,
                            SyncBufferSize, SyncTransfers, SyncTimeout) != 0) {
        JST_ERROR("[SDR_BLADERF] Failed to configure reception.");
        return Result::ERROR;
    }
    for (U64 i = 0; i < requestedSettings.receiveChannels; ++i) {
        enabledChannels = i + 1;
        if (bladerf_enable_module(handle, BLADERF_CHANNEL_RX(i), true) != 0) {
            JST_ERROR("[SDR_BLADERF] Failed to enable RX{}.", i + 1);
            close();
            return Result::ERROR;
        }
    }
    streaming = true;
    ++epoch;
    queueGeneration = nextGeneration();
    return resynchronize(guard());
}

void BladeRfStream::close() {
    while (enabledChannels > 0) {
        bladerf_enable_module(handle, BLADERF_CHANNEL_RX(--enabledChannels), false);
    }
    streaming = false;
    synchronized = false;
}

Result BladeRfStream::setFrequency(const F64 frequency) {
    const auto target = static_cast<bladerf_frequency>(std::llround(frequency));
    if (bladerf_set_frequency(handle, Channel, target) != 0) {
        JST_ERROR("[SDR_BLADERF] Failed to tune to {:.3f} MHz.", frequency / 1e6);
        return Result::ERROR;
    }
    bladerf_frequency actual = 0;
    if (bladerf_get_frequency(handle, Channel, &actual) != 0) {
        JST_ERROR("[SDR_BLADERF] Failed to read back the tuned frequency.");
        return Result::ERROR;
    }
    const bool changedBand = board == "bladerf2" &&
        GainBand(appliedSettings.frequency) != GainBand(static_cast<F64>(actual));
    requestedSettings.frequency = frequency;
    appliedSettings.frequency = static_cast<F64>(actual);
    return applyGain(requestedSettings.gain, changedBand);
}

Result BladeRfStream::tune(const F64 frequency) {
    JST_CHECK(setFrequency(frequency));
    if (!streaming) {
        return Result::SUCCESS;
    }
    queueGeneration = nextGeneration();
    return resynchronize(guard());
}

Result BladeRfStream::resynchronize(const U64 settle) {
    synchronized = false;
    bladerf_timestamp now = 0;
    if (bladerf_get_timestamp(handle, BLADERF_RX, &now) != 0) {
        JST_ERROR("[SDR_BLADERF] Failed to read the hardware timestamp.");
        return Result::ERROR;
    }
    if (settle > std::numeric_limits<U64>::max() - now) {
        JST_ERROR("[SDR_BLADERF] Settling guard exceeds the hardware timestamp range.");
        return Result::ERROR;
    }
    timestamps.retune(now + settle);
    synchronized = true;
    return Result::SUCCESS;
}

Device::Capture BladeRfStream::read(std::span<std::byte> samples,
                                   const std::chrono::milliseconds timeout) {
    std::array destinations{samples};
    return readChannels(destinations, timeout);
}

Device::Capture BladeRfStream::readChannels(std::span<std::span<std::byte>> samples,
                                           const std::chrono::milliseconds timeout) {
    const U64 channels = requestedSettings.receiveChannels;
    if (samples.size() != channels || samples.empty() ||
        samples.front().size() < sampleBytes() ||
        samples.front().size() / sampleBytes() > std::numeric_limits<unsigned>::max() / channels ||
        std::any_of(samples.begin(), samples.end(), [&](const auto channel) {
            return channel.size() != samples.front().size();
        })) {
        return {.status = Status::Failure, .error = "invalid receive channel buffers"};
    }
    const U64 size = samples.front().size() / sampleBytes();
    const auto finish = [&](Device::Capture capture) {
        capture.generation = queueGeneration;
        capture.frequency = appliedSettings.frequency;
        capture.sampleRate = appliedSettings.sampleRate;
        capture.epoch = epoch;
        return capture;
    };
    const auto receive = [&](I16* data, const U64 count, bladerf_metadata& meta,
                             const std::chrono::milliseconds wait) {
        meta.flags = BLADERF_META_FLAG_RX_NOW;
        const int status = bladerf_sync_rx(handle, data, static_cast<unsigned>(count * channels),
                                           &meta, static_cast<unsigned>(wait.count()));
        if (status == 0 && meta.actual_count % channels != 0) {
            synchronized = false;
            return BLADERF_ERR_UNEXPECTED;
        }
        meta.actual_count /= channels;
        if (status == 0 && (meta.status & BLADERF_META_STATUS_OVERRUN) != 0 &&
            meta.actual_count >= count) {
            const U64 latest = std::numeric_limits<U64>::max() - MessageSamples / channels -
                               meta.actual_count;
            timestamps.lose(meta.timestamp > latest
                            ? std::numeric_limits<U64>::max()
                            : meta.timestamp + meta.actual_count + MessageSamples / channels);
        }
        return status;
    };

    if (!streaming) {
        return finish({.status = Status::Failure, .error = "stream is not running"});
    }
    if (!synchronized && resynchronize(guard()) != Result::SUCCESS) {
        return finish({.status = Status::Failure,
                       .error = "failed to read the hardware timestamp"});
    }

    raw.resize(size * 2 * channels);
    const auto deadline = Clock::now() + timeout;
    U64 limit = DrainSamples;
    while (const U64 pending = timestamps.pending()) {
        bladerf_metadata meta = {};
        const U64 count = std::min(pending, limit);
        if (const int status = receive(drain.data(), count, meta, Remaining(deadline));
            status != 0) {
            return finish(Failed(status));
        }
        if (meta.actual_count == 0) {
            return finish({.status = Status::Timeout});
        }
        const auto decision = timestamps.accept(meta.timestamp, meta.actual_count);
        if (decision.status == Status::Failure || decision.status == Status::Discontinuity) {
            return finish({.status = decision.status, .lost = decision.lost,
                           .error = decision.error});
        }
        if (Clock::now() >= deadline) {
            return finish({.status = Status::Timeout});
        }
        limit = meta.actual_count < count ? std::min<U64>(size, DrainSamples)
                                          : DrainSamples;
    }

    bladerf_metadata meta = {};
    if (const int status = receive(raw.data(), size, meta, Remaining(deadline));
        status != 0) {
        return finish(Failed(status));
    }
    const U64 count = std::min<U64>(meta.actual_count, size);
    if (count == 0) {
        return finish({.status = Status::Timeout});
    }

    const auto decision = timestamps.accept(meta.timestamp, count);
    Device::Capture capture{.status = decision.status, .lost = decision.lost,
                            .error = decision.error};
    if (decision.status != Status::Samples) {
        return finish(capture);
    }
    const I16* input = raw.data() + decision.skip * 2 * channels;
    if (requestedSettings.format == DataType::CI16) {
        words.clear();
        for (const auto channel : samples) {
            words.push_back(reinterpret_cast<I16*>(channel.data()));
        }
        SplitI16Channels(input, words, count - decision.skip);
    } else {
        outputs.clear();
        for (const auto channel : samples) {
            outputs.push_back(reinterpret_cast<CF32*>(channel.data()));
        }
        ConvertI16Channels(input, outputs, count - decision.skip, Q11Scale);
    }
    capture.count = count - decision.skip;
    capture.timestamp = meta.timestamp + decision.skip;
    return finish(capture);
}

Result BladeRfStream::setAutomaticGain(const bool automaticGain) {
    JST_CHECK(applyGainMode(automaticGain, requestedSettings.gain));
    requestedSettings.automaticGain = automaticGain;
    return Result::SUCCESS;
}

Result BladeRfStream::setGain(const F64 gain) {
    JST_CHECK(applyGain(gain, false));
    requestedSettings.gain = gain;
    return Result::SUCCESS;
}

Result BladeRfStream::setChannelGains(const std::vector<F64>& gains) {
    channelGains = gains;
    JST_CHECK(applyGain(requestedSettings.gain, false));
    requestedSettings.channelGains = gains;
    return Result::SUCCESS;
}

F64 BladeRfStream::resolveGain(const F64 gain, const std::optional<Device::Range>& range) const {
    return std::round(Stream::resolveGain(gain, range));
}

Result BladeRfStream::applyGainMode(const bool requested, const F64 gain) {
    const bool automatic = requested && deviceCapabilities.automaticGain;
    if (requested && !automatic) {
        JST_WARN("[SDR_BLADERF] Automatic gain is not supported by this bladeRF. "
                 "Using the manual gain.");
    }
    for (U64 i = 0; i < receiveChannels; ++i) {
        if (bladerf_set_gain_mode(handle, BLADERF_CHANNEL_RX(i),
                                  automatic ? BLADERF_GAIN_AUTOMATIC : BLADERF_GAIN_MGC) != 0) {
            JST_ERROR("[SDR_BLADERF] Failed to set the gain mode.");
            return Result::ERROR;
        }
    }
    appliedSettings.automaticGain = automatic;
    return applyGain(gain, true);
}

Result BladeRfStream::applyGain(const F64 gain, const bool force) {
    const bladerf_range* range = nullptr;
    if (bladerf_get_gain_range(handle, Channel, &range) != 0 || !range) {
        JST_ERROR("[SDR_BLADERF] Failed to query the gain range.");
        appliedSettings.gainRange.reset();
        return Result::ERROR;
    }
    appliedSettings.gainRange = Device::Range{static_cast<F64>(range->min) * range->scale,
                                             static_cast<F64>(range->max) * range->scale};
    appliedSettings.channelGains.resize(receiveChannels, std::numeric_limits<F64>::quiet_NaN());
    for (U64 i = 0; i < receiveChannels; ++i) {
        const F64 requested = i < channelGains.size() ? channelGains[i] : gain;
        const F64 target = resolveGain(requested, appliedSettings.gainRange);
        const bool unchanged = !force && target == appliedSettings.channelGains[i];
        if (!appliedSettings.automaticGain && !unchanged &&
            bladerf_set_gain(handle, BLADERF_CHANNEL_RX(i),
                             static_cast<bladerf_gain>(target)) != 0) {
            JST_ERROR("[SDR_BLADERF] Failed to set the RX{} gain to {:.0f} dB.", i + 1, target);
            appliedSettings.gain = std::numeric_limits<F64>::quiet_NaN();
            appliedSettings.channelGains[i] = std::numeric_limits<F64>::quiet_NaN();
            return Result::ERROR;
        }
        appliedSettings.channelGains[i] = target;
    }
    appliedSettings.gain = resolveGain(gain, appliedSettings.gainRange);
    return Result::SUCCESS;
}

}  // namespace

Result BladeRf::Stream(const Device::Info& info, std::unique_ptr<Radio::Stream>& stream) {
    auto created = std::make_unique<BladeRfStream>();
    JST_CHECK(created->connect(info));
    stream = std::move(created);
    return Result::SUCCESS;
}

}  // namespace Jetstream::Radio
