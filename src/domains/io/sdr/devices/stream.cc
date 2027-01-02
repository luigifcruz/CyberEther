#include "stream.hh"

#include "../tools/samples.hh"

#include <algorithm>
#include <cmath>
#include <limits>

#include "jetstream/logger.hh"

namespace Jetstream::Radio {

const Device::Info& Stream::info() const {
    return deviceInfo;
}

const Device::Capabilities& Stream::capabilities() const {
    return deviceCapabilities;
}

const Stream::Settings& Stream::settings() const {
    return requestedSettings;
}

const Stream::Applied& Stream::applied() const {
    return appliedSettings;
}

U64 Stream::generation() const {
    return currentGeneration.load();
}

U64 Stream::nextGeneration() {
    return ++currentGeneration;
}

F64 Stream::resolveGain(const F64 gain, const std::optional<Device::Range>& range) const {
    return range ? std::clamp(gain, range->minimum, range->maximum) : gain;
}

U64 Stream::guard() const {
    const F64 seconds = requestedSettings.settlingTime >= 0.0
        ? requestedSettings.settlingTime
        : defaultSettlingTime;
    return GuardSamples(seconds, appliedSettings.sampleRate);
}

U64 Stream::sampleBytes() const {
    return DataTypeSize(requestedSettings.format);
}

Device::Capture Stream::readChannels(std::span<std::span<std::byte>> samples,
                                    const std::chrono::milliseconds timeout) {
    if (samples.size() != 1) {
        return {.status = Device::Status::Failure,
                .error = "this radio supports only single-channel reads"};
    }
    return read(samples.front(), timeout);
}

Result Stream::setChannelGains(const std::vector<F64>& gains) {
    if (!gains.empty()) {
        JST_ERROR("[SDR] A gain per receiver is not supported by {}.", deviceInfo.label);
        return Result::ERROR;
    }
    requestedSettings.channelGains = gains;
    return Result::SUCCESS;
}

Result Stream::start(const Settings& settings) {
    JST_CHECK(configure(settings));
    return open();
}

void Stream::disableBiasTee() {}

Result Stream::validate(const Settings& settings) const {
    if (!Device::Range::Contains(deviceCapabilities.frequencyRanges, settings.frequency)) {
        JST_ERROR("[SDR] Frequency ({:.3f} MHz) not supported by {}. Use {}.",
                  settings.frequency / 1e6, deviceInfo.label,
                  Device::Range::Describe(deviceCapabilities.frequencyRanges));
        return Result::ERROR;
    }
    const auto validAntenna = [&](const std::string& name) {
        if (name.empty()) {
            return true;
        }
        return std::find(deviceCapabilities.antennas.begin(),
                         deviceCapabilities.antennas.end(), name) !=
               deviceCapabilities.antennas.end();
    };
    if (!validAntenna(settings.antenna) ||
        !std::all_of(settings.channelAntennas.begin(), settings.channelAntennas.end(),
                     validAntenna)) {
        JST_ERROR("[SDR] Antenna selection is not supported by {}.", deviceInfo.label);
        return Result::ERROR;
    }
    return Result::SUCCESS;
}

Result Stream::validateSettings(const Settings& settings, const F64 guardRate) const {
    if (settings.receiveChannels == 0) {
        JST_ERROR("[SDR] Receive channels cannot be zero.");
        return Result::ERROR;
    }
    if (!std::isfinite(settings.bandwidth) || settings.bandwidth < 0.0) {
        JST_ERROR("[SDR] Filter bandwidth must be zero or positive.");
        return Result::ERROR;
    }
    if (!std::isfinite(settings.loOffset)) {
        JST_ERROR("[SDR] LO offset must be finite.");
        return Result::ERROR;
    }
    if (settings.loOffset != 0.0 && !deviceCapabilities.loOffset) {
        JST_ERROR("[SDR] An LO offset is not supported by {}.", deviceInfo.label);
        return Result::ERROR;
    }
    if (std::abs(settings.loOffset) >= settings.sampleRate / 2.0) {
        JST_ERROR("[SDR] LO offset ({:.3f} MHz) must be less than half the sample rate.",
                  settings.loOffset / 1e6);
        return Result::ERROR;
    }
    if (!deviceCapabilities.format(settings.format)) {
        JST_ERROR("[SDR] Sample format {} is not supported by {}.", settings.format,
                  deviceInfo.label);
        return Result::ERROR;
    }
    if (settings.receiveChannels > deviceCapabilities.receiveChannels) {
        JST_ERROR("[SDR] Channels ({}) is more than {} supports ({}).",
                  settings.receiveChannels, deviceInfo.label,
                  deviceCapabilities.receiveChannels);
        return Result::ERROR;
    }
    if (!Device::Range::Contains(deviceCapabilities.sampleRateRanges, settings.sampleRate)) {
        JST_ERROR("[SDR] Sample rate ({:.3f} MHz) not supported by {}.",
                  settings.sampleRate / 1e6, deviceInfo.label);
        return Result::ERROR;
    }
    if (!std::isfinite(settings.gain)) {
        JST_ERROR("[SDR] Gain must be finite.");
        return Result::ERROR;
    }
    if (deviceCapabilities.receiveChannels == 1 && !settings.channelGains.empty()) {
        JST_ERROR("[SDR] A gain per receiver is not supported by {}.", deviceInfo.label);
        return Result::ERROR;
    }
    if (std::any_of(settings.channelGains.begin(), settings.channelGains.end(),
                    [](const F64 gain) { return !std::isfinite(gain); })) {
        JST_ERROR("[SDR] Channel gain must be finite.");
        return Result::ERROR;
    }
    if (!std::isfinite(settings.settlingTime)) {
        JST_ERROR("[SDR] Settling time must be finite.");
        return Result::ERROR;
    }
    const F64 settlingSeconds = settings.settlingTime >= 0.0
        ? settings.settlingTime
        : defaultSettlingTime;
    if (GuardSamples(settlingSeconds, guardRate) == std::numeric_limits<U64>::max()) {
        JST_ERROR("[SDR] Settling guard exceeds the sample count range.");
        return Result::ERROR;
    }
    return validate(settings);
}

Result Stream::configure(const Settings& settings, const std::optional<F64> guardRate) {
    JST_CHECK(validateSettings(settings, guardRate.value_or(settings.sampleRate)));
    close();
    JST_CHECK(apply(settings));
    if (guard() == std::numeric_limits<U64>::max()) {
        JST_ERROR("[SDR] Settling guard exceeds the sample count range.");
        return Result::ERROR;
    }
    return Result::SUCCESS;
}

Result Stream::setSettlingTime(const F64 settlingTime) {
    if (!std::isfinite(settlingTime)) {
        JST_ERROR("[SDR] Settling time must be finite.");
        return Result::ERROR;
    }
    const auto previous = requestedSettings.settlingTime;
    requestedSettings.settlingTime = settlingTime;
    if (guard() == std::numeric_limits<U64>::max()) {
        requestedSettings.settlingTime = previous;
        JST_ERROR("[SDR] Settling guard exceeds the sample count range.");
        return Result::ERROR;
    }
    return Result::SUCCESS;
}

Result Stream::update(const Settings& settings) {
    const auto previous = requestedSettings;
    const F64 previousRate = appliedSettings.sampleRate > 0.0
        ? appliedSettings.sampleRate
        : previous.sampleRate;
    const bool structural =
        settings.receiveChannels != previous.receiveChannels ||
        settings.sampleRate != previous.sampleRate || settings.antenna != previous.antenna ||
        settings.driverArguments != previous.driverArguments ||
        settings.channelAntennas != previous.channelAntennas ||
        settings.bandwidth != previous.bandwidth || settings.loOffset != previous.loOffset ||
        settings.format != previous.format ||
        settings.biasTee != previous.biasTee;

    const F64 guardRate = structural ? settings.sampleRate : previousRate;
    JST_CHECK(validateSettings(settings, guardRate));

    if (structural) {
        return restart(settings, previous, previousRate);
    }

    bool mutated = false;
    const auto change = [&](const Settings& target) {
        if (target.settlingTime != previous.settlingTime) {
            JST_CHECK(setSettlingTime(target.settlingTime));
        }
        if (target.frequency != previous.frequency) {
            mutated = true;
            JST_CHECK(tune(target.frequency));
        }
        if (target.automaticGain != previous.automaticGain) {
            mutated = true;
            JST_CHECK(setAutomaticGain(target.automaticGain));
        }
        if (target.gain != previous.gain ||
            resolveGain(target.gain, appliedSettings.gainRange) != appliedSettings.gain) {
            mutated = true;
            JST_CHECK(setGain(target.gain));
        }
        if (target.channelGains != previous.channelGains) {
            mutated = true;
            JST_CHECK(setChannelGains(target.channelGains));
        }
        return Result::SUCCESS;
    };
    const auto result = change(settings);
    if (result == Result::SUCCESS) {
        return result;
    }
    if (mutated) {
        return restore(previous, result, previousRate);
    }
    requestedSettings.settlingTime = previous.settlingTime;
    return result;
}

Result Stream::restart(const Settings& settings, const Settings& previous,
                       const F64 previousRate) {
    auto result = configure(settings);
    if (result == Result::SUCCESS) {
        result = open();
    }
    return result == Result::SUCCESS ? result : restore(previous, result, previousRate);
}

Result Stream::restore(const Settings& previous, const Result failure, const F64 previousRate) {
    if (configure(previous, previousRate) == Result::SUCCESS && open() == Result::SUCCESS) {
        JST_WARN("[SDR] Restored the previous stream settings of {} after a failed change.",
                 deviceInfo.label);
        return failure == Result::SUCCESS ? Result::ERROR : failure;
    }
    close();
    disableBiasTee();
    JST_ERROR("[SDR] Failed to restore the previous stream settings of {} after a failed change. "
              "The stream is stopped.", deviceInfo.label);
    return Result::FATAL;
}

}  // namespace Jetstream::Radio
