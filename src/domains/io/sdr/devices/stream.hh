#ifndef JETSTREAM_DOMAINS_IO_SDR_DEVICES_STREAM_HH
#define JETSTREAM_DOMAINS_IO_SDR_DEVICES_STREAM_HH

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "device.hh"

namespace Jetstream::Radio {

class JETSTREAM_API Stream {
 public:
    struct Settings {
        F64 frequency = 96.9e6;
        F64 sampleRate = 2.0e6;
        std::string antenna;
        bool automaticGain = true;
        bool biasTee = false;
        F64 settlingTime = -1.0;
        F64 gain = 30.0;
        U64 receiveChannels = 1;
        std::vector<F64> channelGains;
        std::string driverArguments;
        std::vector<std::string> channelAntennas;
        F64 bandwidth = 0.0;
        // Tune the LO this far from the frequency and let the radio's DSP shift
        // the band back, moving its DC offset and LO leakage off center.
        F64 loOffset = 0.0;
        DataType format = DataType::CF32;
    };

    struct Applied {
        F64 frequency = 0.0;
        F64 sampleRate = 0.0;
        std::string antenna;
        bool automaticGain = false;
        bool biasTee = false;
        F64 gain = 0.0;
        std::optional<Device::Range> gainRange;
        std::vector<F64> channelGains;
    };

    virtual ~Stream() = default;

    static Result Open(const std::string& selector, std::unique_ptr<Stream>& stream);

    const Device::Info& info() const;
    const Device::Capabilities& capabilities() const;
    const Settings& settings() const;
    const Applied& applied() const;
    U64 generation() const;
    virtual F64 resolveGain(F64 gain, const std::optional<Device::Range>& range) const;

    Result start(const Settings& settings);
    Result update(const Settings& settings);
    U64 sampleBytes() const;
    virtual Device::Capture read(std::span<std::byte> samples,
                                 std::chrono::milliseconds timeout) = 0;
    virtual Device::Capture readChannels(std::span<std::span<std::byte>> samples,
                                         std::chrono::milliseconds timeout);

 protected:
    virtual Result validate(const Settings& settings) const;
    virtual Result apply(const Settings& settings) = 0;
    virtual Result open() = 0;
    virtual void close() = 0;
    virtual void disableBiasTee();
    virtual Result tune(F64 frequency) = 0;
    virtual Result setAutomaticGain(bool automaticGain) = 0;
    virtual Result setGain(F64 gain) = 0;
    virtual Result setChannelGains(const std::vector<F64>& gains);

    U64 guard() const;
    U64 nextGeneration();

    Device::Info deviceInfo;
    Device::Capabilities deviceCapabilities;
    Settings requestedSettings;
    Applied appliedSettings;
    F64 defaultSettlingTime = 0.0;

 private:
    Result validateSettings(const Settings& settings, F64 guardRate) const;
    Result configure(const Settings& settings, std::optional<F64> guardRate = std::nullopt);
    Result setSettlingTime(F64 settlingTime);
    Result restart(const Settings& settings, const Settings& previous, F64 previousRate);
    Result restore(const Settings& previous, Result failure, F64 previousRate);

    std::atomic<U64> currentGeneration{0};
};

}  // namespace Jetstream::Radio

#endif  // JETSTREAM_DOMAINS_IO_SDR_DEVICES_STREAM_HH
