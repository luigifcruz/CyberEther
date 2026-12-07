#ifndef JETSTREAM_DOMAINS_IO_AUDIO_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_IO_AUDIO_MODULE_IMPL_HH

#include <vector>
#include <string>
#include <memory>
#include <optional>

#include <jetstream/domains/io/audio/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/circular_buffer.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct AudioImpl : public Module::Impl, public DynamicConfig<Audio> {
 public:
    AudioImpl();
    ~AudioImpl();

    using DeviceList = std::vector<std::string>;

    struct Levels {
        U32 channels = 0;
        F32 level[2] = {0.0f, 0.0f};
        F32 peak[2] = {0.0f, 0.0f};
    };

    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;
    Result reconfigure() override;

    static DeviceList ListAvailableDevices();

    const std::string& getDeviceName() const;
    Levels getLevels() const;
    Result resample();

 protected:
    Tensor buffer;

    struct Impl;
    std::unique_ptr<Impl> pimpl;

    std::string resolvedDeviceName;

    U32 validatedInSampleRate = 0;
    U32 validatedOutSampleRate = 0;
    U64 validatedOutputSize = 0;
    U64 validatedOutputSizeBytes = 0;
    U64 validatedCircularBufferSize = 0;
    U64 validatedCircularBufferSizeBytes = 0;
    Index validatedSampleAxis = 0;
    std::optional<Index> validatedBatchAxis;
    std::optional<Index> validatedChannelAxis;
    U32 validatedChannelCount = 1;

    Index sampleAxis = 0;
    std::optional<Index> batchAxis;
    std::optional<Index> channelAxis;
    U32 channelCount = 1;

    struct Meter {
        Tools::Snapshot<U32> channels{0};
        Tools::Snapshot<F32> level[2];
        Tools::Snapshot<F32> peak[2];

        void publish(const Levels& levels);
        Levels get() const;
    };

    Tools::CircularBuffer<F32> circularBuffer;
    Meter meter;
    bool gatherInput = false;
    std::vector<F32> orderedInput;
    std::vector<F32> pendingInput;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_IO_AUDIO_MODULE_IMPL_HH
