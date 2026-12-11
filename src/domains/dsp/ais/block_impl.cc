#include <jetstream/domains/dsp/ais/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/ais/module.hh>
#include <jetstream/domains/dsp/filter/module.hh>
#include <jetstream/domains/dsp/fm/module.hh>
#include <jetstream/memory/attributes.hh>

#include <cmath>
#include <limits>
#include <optional>

namespace Jetstream::Blocks {

namespace {

constexpr F64 kChannelOffset = 25e3;
constexpr F64 kChannelBandwidth = 48e3;
constexpr F64 kFilterTapsPerRatio = 20.0;
constexpr const char* kFmMode = "narrow";
constexpr const char* kFmDeemphasis = "none";

std::optional<U64> FilterTaps(const F64 sampleRate) {
    const F64 ratio = sampleRate / kChannelBandwidth;
    if (!std::isfinite(ratio) || ratio < 1.0) {
        return U64{1};
    }

    const F64 halfTaps = std::floor(ratio * kFilterTapsPerRatio / 2.0);
    if (halfTaps > static_cast<F64>(std::numeric_limits<U32>::max())) {
        return std::nullopt;
    }

    return 2 * static_cast<U64>(halfTaps) + 1;
}

}  // namespace

struct AisImpl : public Block::Impl, public DynamicConfig<Blocks::Ais> {
    Result validate() override;
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::optional<F32> inputRate() const;

    std::shared_ptr<Modules::Filter> filterConfig = std::make_shared<Modules::Filter>();
    std::shared_ptr<Modules::FM> fmConfig = std::make_shared<Modules::FM>();
    std::shared_ptr<Modules::Ais> aisConfig = std::make_shared<Modules::Ais>();
};

std::optional<F32> AisImpl::inputRate() const {
    std::optional<F32> rate;
    if (inputs().contains("signal") &&
        ReadAttribute(inputs().at("signal").tensor, "sampleRate", rate) != Result::SUCCESS) {
        rate.reset();
    }
    return rate;
}

Result AisImpl::validate() {
    const F64 signalRate = inputRate().value_or(candidate()->sampleRate);
    if (!FilterTaps(signalRate)) {
        JST_ERROR("[BLOCK_AIS] Sample rate ({:.2f} MHz) needs more filter taps than supported.",
                  signalRate / 1e6);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result AisImpl::configure() {
    const F64 signalRate = inputRate().value_or(sampleRate);

    filterConfig->sampleRate = signalRate;
    filterConfig->bandwidth = kChannelBandwidth;
    filterConfig->center = {-kChannelOffset, kChannelOffset};
    filterConfig->taps = FilterTaps(signalRate).value_or(1);

    fmConfig->mode = kFmMode;
    fmConfig->deemphasis = kFmDeemphasis;
    fmConfig->sampleRate = kChannelBandwidth;

    aisConfig->slot = slot;

    return Result::SUCCESS;
}

Result AisImpl::define() {
    JST_CHECK(defineInterfaceInput("signal",
                                   "Input",
                                   "Capture tuned to 162 MHz."));

    JST_CHECK(defineInterfaceMetric("shipTable",
                                    "Ships",
                                    "Tracked ships from decoded AIS messages.",
                                    {{"type", "table"}},
        [this]() -> std::any {
            return moduleReadout<Parser::Map>("ais", "shipTable").value_or(Parser::Map{});
        }));

    JST_CHECK(defineInterfaceConfig("slot",
                                    "Map Slot",
                                    "Map that shows the ships. Set a Map block to the same slot.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Slot A"}, {"value", "A"}},
                                        Parser::Map{{"label", "Slot B"}, {"value", "B"}},
                                        Parser::Map{{"label", "Slot C"}, {"value", "C"}},
                                        Parser::Map{{"label", "Slot D"}, {"value", "D"}},
                                    }}}));

    if (!inputRate()) {
        JST_CHECK(defineInterfaceConfig("sampleRate",
                                        "Sample Rate",
                                        "Sample rate of an input that carries none.",
                                        {{"type", "float"}, {"unit", "MHz"}, {"scale", 1.0e6f}, {"precision", 3}}));
    }

    return Result::SUCCESS;
}

Result AisImpl::create() {
    JST_CHECK(moduleCreate("filter", filterConfig, {
        {"signal", inputs().at("signal")}
    }));

    JST_CHECK(moduleCreate("fm", fmConfig, {
        {"signal", moduleGetOutput({"filter", "buffer"})}
    }));

    JST_CHECK(moduleCreate("ais", aisConfig, {
        {"signal", moduleGetOutput({"fm", "signal"})}
    }));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(AisImpl, {"filter"}, {"fm"}, {"ais"});

}  // namespace Jetstream::Blocks
