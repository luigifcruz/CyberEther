#include <jetstream/domains/io/audio/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/io/audio/module.hh>
#include <jetstream/memory/attributes.hh>
#include "module_impl.hh"

#include <miniaudio.h>

#include <optional>

namespace Jetstream::Blocks {

static std::vector<std::string> ListAvailableDevices() {
    std::vector<std::string> devices;

    devices.push_back("Default");

    ma_context context;

    if (ma_context_init(NULL, 0, NULL, &context) != MA_SUCCESS) {
        JST_ERROR("[BLOCK_AUDIO] Failed to initialize audio context.");
        return devices;
    }

    ma_device_info* pPlaybackDeviceInfos;
    ma_uint32 playbackDeviceCount;

    if (ma_context_get_devices(&context, &pPlaybackDeviceInfos, &playbackDeviceCount,
                               nullptr, nullptr) != MA_SUCCESS) {
        JST_ERROR("[BLOCK_AUDIO] Failed to retrieve audio devices.");
        ma_context_uninit(&context);
        return devices;
    }

    for (ma_uint32 i = 0; i < playbackDeviceCount; i++) {
        devices.push_back(pPlaybackDeviceInfos[i].name);
    }

    ma_context_uninit(&context);

    return devices;
}

struct AudioImpl : public Block::Impl, public DynamicConfig<Blocks::Audio> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::optional<F32> inputRate() const;

    std::shared_ptr<Modules::Audio> moduleConfig = std::make_shared<Modules::Audio>();
    Parser::Map deviceDropdown;
};

std::optional<F32> AudioImpl::inputRate() const {
    std::optional<F32> rate;
    if (inputs().contains("buffer") &&
        ReadAttribute(inputs().at("buffer").tensor, "sampleRate", rate) != Result::SUCCESS) {
        rate.reset();
    }
    return rate;
}

Result AudioImpl::configure() {
    moduleConfig->deviceName = deviceName;
    moduleConfig->inSampleRate = inSampleRate;
    moduleConfig->outSampleRate = outSampleRate;
    moduleConfig->volume = volume;

    return Result::SUCCESS;
}

Result AudioImpl::define() {
    JST_CHECK(defineInterfaceInput("buffer",
                                   "Input",
                                   "The input buffer containing audio samples to play."));

    JST_CHECK(defineInterfaceConfig("volume",
                                    "Volume",
                                    "Volume multiplier (0.0 to 1.0).",
                                    {{"type", "audio"}, {"min", 0.0f}, {"max", 1.0f}}));

    JST_CHECK(defineInterfaceMetric("audioState",
                                    "Audio State",
                                    "Current output level and peak per channel after volume.",
                                    {{"type", "audio-state"}, {"visibility", "internal"}},
        [this]() -> std::any {
            Parser::Map state;
            const auto module = moduleHandle("audio");
            const auto* impl = module ? module->getImpl<Modules::AudioImpl>() : nullptr;
            if (!impl) {
                return state;
            }
            const auto levels = impl->getLevels();
            state["channels"] = static_cast<U64>(levels.channels);
            state["levelLeft"] = levels.level[0];
            state["levelRight"] = levels.level[1];
            state["peakLeft"] = levels.peak[0];
            state["peakRight"] = levels.peak[1];
            return state;
        }));

    if (deviceDropdown.empty()) {
        Parser::Sequence deviceOptions;
        for (const auto& device : ListAvailableDevices()) {
            deviceOptions.emplace_back(Parser::Map{{"label", device}, {"value", device}});
        }
        deviceDropdown = {{"type", "dropdown"}, {"options", std::move(deviceOptions)}};
    }

    JST_CHECK(defineInterfaceConfig("deviceName",
                                    "Device",
                                    "Select from available audio devices.",
                                    deviceDropdown));

    if (!inputRate()) {
        JST_CHECK(defineInterfaceConfig("inSampleRate",
                                        "Sample Rate",
                                        "Sample rate of an input that carries none.",
                                        {{"type", "float"}, {"unit", "kHz"}, {"scale", 1.0e3f}, {"precision", 1}}));
    }

    return Result::SUCCESS;
}

Result AudioImpl::create() {
    if (const auto rate = inputRate()) {
        moduleConfig->inSampleRate = *rate;
    }

    JST_CHECK(moduleCreate("audio", moduleConfig, {
        {"buffer", inputs().at("buffer")}
    }));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(AudioImpl, {"audio"});

}  // namespace Jetstream::Blocks
