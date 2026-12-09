#ifndef JETSTREAM_DOMAINS_IO_SDR_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_IO_SDR_MODULE_IMPL_HH

#include <atomic>
#include <memory>
#include <optional>
#include <thread>

#include <jetstream/domains/io/sdr/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

#include "domains/io/sdr/devices/stream.hh"
#include "domains/io/sdr/tools/stream_access.hh"
#include "domains/io/sdr/tools/stream_buffer.hh"

namespace Jetstream::Modules {

struct JETSTREAM_API SdrImpl : public Module::Impl, public DynamicConfig<Sdr> {
 public:
    struct LossSnapshot {
        F64 bufferLoss = 0.0;
        U64 deviceGaps = 0;
        U64 deviceLostSamples = 0;
    };

    ~SdrImpl() override;

    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;
    Result reconfigure() override;

    F32 getBufferFill() const;
    LossSnapshot getLoss() const;
    std::pair<F32, F32> getThroughput() const;
    std::vector<std::string> listAntennas() const;
    Radio::Stream::Applied getApplied() const;
    std::optional<Radio::Device::Range> getGainRange() const;

 protected:
    struct SampleCounts {
        U64 clipped = 0;
        U64 received = 0;
    };

    struct RadioLoss {
        U64 gaps = 0;
        U64 lostSamples = 0;
    };

    Tensor buffer;
    DataType format = DataType::CF32;
    std::vector<void*> outputChannels;

    DataType validatedFormat = DataType::CF32;
    U64 validatedOutputSizeBytes = 0;
    U64 validatedInternalElements = 0;
    U64 validatedInternalSizeBytes = 0;

    std::thread receiver;
    std::atomic<bool> errored{false};
    std::atomic<bool> streaming{false};

    Radio::StreamBuffer stream;
    Radio::StreamAccess access;
    Radio::StreamBuffer::Metadata publishedMetadata;
    std::optional<U64> publishedClippedSamples;
    std::optional<U64> publishedReceivedSamples;
    std::optional<U64> publishedRadioLostSamples;
    std::optional<U64> publishedRadioGaps;
    std::optional<U64> publishedBufferLostSamples;

    // Samples pushed and overwritten before the graph first read the stream,
    // left out of the reported buffer loss (see emitFrame()).
    struct StartCounts {
        U64 pushed = 0;
        U64 overwritten = 0;
    };
    bool started = false;
    Tools::Snapshot<StartCounts> startCounts;

    Tools::Snapshot<F32> bufferFill{0.0f};
    Tools::Snapshot<std::pair<F32, F32>> throughput{{0.0f, 0.0f}};
    Tools::Snapshot<RadioLoss> radioLoss;
    Tools::Snapshot<SampleCounts> sampleCounts;
    Tools::Snapshot<Radio::Stream::Applied> published;

    Result receiveLoop();
    Result emitFrame();
    Result publishMetadata(const Radio::StreamBuffer::Metadata& metadata);

 private:
    std::unique_ptr<Radio::Stream> radio;
    std::vector<std::string> availableAntennas;

    Radio::Stream::Settings settingsOf(const Sdr& config) const;
    void resetStream();
    Result startReceiver();
    void stopReceiver();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_IO_SDR_MODULE_IMPL_HH
