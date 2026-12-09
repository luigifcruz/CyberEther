#include "module_impl.hh"

#include <algorithm>
#include <any>
#include <cctype>
#include <charconv>

namespace Jetstream::Modules {

namespace {

constexpr U64 kShortServiceDigits = 4;
constexpr U64 kLongServiceDigits = 8;
constexpr int kHexBase = 16;

}  // namespace

Result DabServiceImpl::validate() {
    validatedServiceId.reset();
    validatedLabel.clear();

    const auto& config = *candidate();

    if (config.service.empty()) {
        JST_ERROR("[MODULE_DAB_SERVICE] Service cannot be empty. Use 'auto', a service ID or a label.");
        return Result::ERROR;
    }

    if (config.service != "auto") {
        const std::string& text = config.service;
        U64 identifier = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), identifier, kHexBase);
        const bool hexadecimal = error == std::errc() && end == text.data() + text.size() &&
                                 (text.size() == kShortServiceDigits || text.size() == kLongServiceDigits);
        if (hexadecimal) {
            validatedServiceId = identifier;
        }
        validatedLabel = text;
        std::transform(validatedLabel.begin(), validatedLabel.end(), validatedLabel.begin(),
                       [](const unsigned char character) { return static_cast<char>(std::tolower(character)); });
    }

    if (!inputs().contains("cifs")) {
        return Result::SUCCESS;
    }

    const Tensor& cifsTensor = inputs().at("cifs").tensor;
    if (!cifsTensor.validShape() || cifsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (cifsTensor.rank() != 2 || cifsTensor.shape(1) != kCifBits) {
        JST_ERROR("[MODULE_DAB_SERVICE] Input 'cifs' shape {} must be [rows, {}].", cifsTensor.shape(), kCifBits);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DabServiceImpl::define() {
    JST_CHECK(defineInterfaceInput("cifs"));
    JST_CHECK(defineInterfaceOutput("bits"));

    JST_CHECK(defineReadout("service", [this]() -> std::any { return selectedService.get(); }));

    return Result::SUCCESS;
}

Result DabServiceImpl::create() {
    cifs = inputs().at("cifs").tensor;
    serviceId = validatedServiceId;
    label = validatedLabel;
    state = std::make_shared<DabServiceState>();

    JST_CHECK(bits.create(device(), DataType::F32, cifs.shape()));
    JST_CHECK(bits.propagateAttributes(cifs));
    JST_CHECK(bits.setDerivedAttribute("packetCount", [state = state]() -> std::any {
        return state->packetCount.load(std::memory_order_relaxed);
    }));
    JST_CHECK(bits.setDerivedAttribute("bitrate", [state = state]() -> std::any {
        return state->bitrate.load(std::memory_order_relaxed);
    }));
    JST_CHECK(bits.setDerivedAttribute("aacAudio", [state = state]() -> std::any {
        return state->aacAudio.load(std::memory_order_relaxed);
    }));
    JST_CHECK(bits.setDerivedAttribute("puncturingBlocks", [state = state]() -> std::any {
        return state->puncturingBlocks.get();
    }));
    JST_CHECK(bits.setDerivedAttribute("puncturingVectors", [state = state]() -> std::any {
        return state->puncturingVectors.get();
    }));
    outputs()["bits"].produced(name(), "bits", bits);

    selectedService.publish(std::string("None"));

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
