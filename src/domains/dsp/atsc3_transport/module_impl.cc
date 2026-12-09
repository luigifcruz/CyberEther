#include "module_impl.hh"

#include <any>
#include <charconv>
#include <string_view>

namespace Jetstream::Modules {

bool Atsc3TransportImpl::ParseNumber(const std::string_view text, U64& value) {
    if (text.empty()) {
        return false;
    }

    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc() && end == text.data() + text.size();
}

Result Atsc3TransportImpl::validate() {
    validatedSelector = {};

    const auto& config = *candidate();

    if (config.chunkBytes == 0) {
        JST_ERROR("[MODULE_ATSC3_TRANSPORT] Chunk bytes cannot be zero.");
        return Result::ERROR;
    }

    if (config.chunkBytes > kMaximumChunkBytes) {
        JST_ERROR("[MODULE_ATSC3_TRANSPORT] Chunk bytes ({}) cannot exceed {}.", config.chunkBytes, kMaximumChunkBytes);
        return Result::ERROR;
    }

    if (config.service != "auto") {
        const std::string_view text = config.service;
        const auto dot = text.find('.');
        validatedSelector.automatic = false;
        validatedSelector.byChannel = dot != std::string_view::npos;
        const bool parsed = validatedSelector.byChannel
                                ? ParseNumber(text.substr(0, dot), validatedSelector.majorChannel) &&
                                      ParseNumber(text.substr(dot + 1), validatedSelector.minorChannel)
                                : ParseNumber(text, validatedSelector.serviceId);
        if (!parsed) {
            JST_ERROR("[MODULE_ATSC3_TRANSPORT] Service '{}' must be 'auto', a channel such as '4.1', "
                      "or a service ID.", config.service);
            return Result::ERROR;
        }
    }

    if (inputs().contains("packets")) {
        const Tensor& packetsTensor = inputs().at("packets").tensor;
        if (packetsTensor.validShape() && packetsTensor.size() > 0 && packetsTensor.rank() != 1) {
            JST_ERROR("[MODULE_ATSC3_TRANSPORT] Input 'packets' must have rank 1 ({}).", packetsTensor.rank());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result Atsc3TransportImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::BUFFERED));

    JST_CHECK(defineInterfaceInput("packets"));
    JST_CHECK(defineInterfaceOutput("stream"));

    JST_CHECK(defineReadout("service", [this]() -> std::any { return selectedService.get(); }));
    JST_CHECK(defineReadout("segments", [this]() -> std::any { return segments.get(); }));
    JST_CHECK(defineReadout("droppedSegments", [this]() -> std::any { return droppedSegments.get(); }));

    return Result::SUCCESS;
}

Result Atsc3TransportImpl::create() {
    packets = inputs().at("packets").tensor;
    selector = validatedSelector;
    state = std::make_shared<Atsc3TransportState>();

    JST_CHECK(stream.create(device(), DataType::U8, {chunkBytes}));
    JST_CHECK(stream.setDerivedAttribute("byteCount", [state = state]() -> std::any {
        return state->byteCount.load(std::memory_order_relaxed);
    }));
    outputs()["stream"].produced(name(), "stream", stream);

    selectedService.publish(std::string());
    segments.publish(0);
    droppedSegments.publish(0);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
