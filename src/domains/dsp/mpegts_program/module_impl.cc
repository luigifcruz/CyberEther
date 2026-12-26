#include "module_impl.hh"

#include <any>
#include <charconv>

namespace Jetstream::Modules {

bool MpegtsProgramImpl::ParseNumber(const std::string_view text, U64& value) {
    if (text.empty()) {
        return false;
    }

    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc() && end == text.data() + text.size();
}

Result MpegtsProgramImpl::validate() {
    validatedSelector = {};

    const auto& config = *candidate();
    if (config.service != "auto") {
        const std::string_view text = config.service;
        const auto dot = text.find('.');
        validatedSelector.automatic = false;
        validatedSelector.byChannel = dot != std::string_view::npos;
        const bool parsed = validatedSelector.byChannel
                                ? ParseNumber(text.substr(0, dot), validatedSelector.majorChannel) &&
                                      ParseNumber(text.substr(dot + 1), validatedSelector.minorChannel)
                                : ParseNumber(text, validatedSelector.number);
        if (!parsed) {
            JST_ERROR("[MODULE_MPEGTS_PROGRAM] Service '{}' must be 'auto', a channel such as '7.1', "
                      "or a program number.", config.service);
            return Result::ERROR;
        }
    }

    if (inputs().contains("stream")) {
        const Tensor& streamTensor = inputs().at("stream").tensor;
        if (streamTensor.validShape() && streamTensor.size() > 0 && streamTensor.rank() != 1) {
            JST_ERROR("[MODULE_MPEGTS_PROGRAM] Input 'stream' must be one-dimensional ({}).", streamTensor.shape());
            return Result::ERROR;
        }
        if (streamTensor.validShape() && streamTensor.size() % kPacketBytes != 0) {
            JST_ERROR("[MODULE_MPEGTS_PROGRAM] Input 'stream' size ({}) must be whole packets of {} bytes.",
                      streamTensor.size(), kPacketBytes);
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result MpegtsProgramImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::BUFFERED));

    JST_CHECK(defineInterfaceInput("stream"));
    JST_CHECK(defineInterfaceOutput("stream"));

    JST_CHECK(defineReadout("service", [this]() -> std::any { return selectedService.get(); }));

    return Result::SUCCESS;
}

Result MpegtsProgramImpl::create() {
    input = inputs().at("stream").tensor;
    selector = validatedSelector;
    state = std::make_shared<MpegtsProgramState>();

    JST_CHECK(stream.create(device(), DataType::U8, {input.size()}));
    JST_CHECK(stream.setDerivedAttribute("byteCount", [state = state]() -> std::any {
        return state->byteCount.load(std::memory_order_relaxed);
    }));
    outputs()["stream"].produced(name(), "stream", stream);

    selectedService.publish(std::string("None"));

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
