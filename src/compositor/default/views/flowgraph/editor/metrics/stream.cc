#include "stream.hh"

#include "progressbar.hh"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>

namespace Jetstream {

namespace {

constexpr auto kSampleInterval = std::chrono::milliseconds(250);
constexpr const char* kTitle = "Stream";
constexpr const char* kCaption = "Buffer";
constexpr const char* kRateLabel = "BW";
constexpr const char* kSweepLabel = "Sweep";
constexpr const char* kLossLabel = "Loss";
constexpr const char* kWarningTextColorKey = "status_warning_border";
constexpr const char* kErrorTextColorKey = "tint_red_text";

struct Reading {
    std::string text = "N/A";
    F32 fraction = std::numeric_limits<F32>::quiet_NaN();
    std::string colorKey;
    std::string textColorKey;
};

Reading Read(const FlowgraphMetricConfig& member) {
    Reading reading;
    if (const auto* metric = std::any_cast<std::pair<std::string, F32>>(&member.value)) {
        reading.text = metric->first;
        if (std::isfinite(metric->second)) {
            reading.fraction = metric->second;
            const auto level = FlowgraphMetricProgressBar::LevelColorKey(member.format, metric->second);
            if (level == "progress_warning") {
                reading.colorKey = level;
                reading.textColorKey = kWarningTextColorKey;
            } else if (level == "progress_error") {
                reading.colorKey = level;
                reading.textColorKey = kErrorTextColorKey;
            }
        }
    } else if (const auto* text = std::any_cast<std::string>(&member.value)) {
        reading.text = *text;
    }
    return reading;
}

bool IsNumber(const std::string& text) {
    char* end = nullptr;
    std::strtod(text.c_str(), &end);
    return !text.empty() && end == text.c_str() + text.size();
}

std::string WithoutNominal(const std::string& text) {
    const auto slash = text.find(" / ");
    if (slash == std::string::npos) {
        return {};
    }
    const std::string actual = text.substr(0, slash);
    const std::string nominal = text.substr(slash + 3);
    const auto unit = nominal.find(' ');
    if (unit == std::string::npos || !IsNumber(actual) || !IsNumber(nominal.substr(0, unit)) ||
        unit + 1 == nominal.size() || nominal.find(' ', unit + 1) != std::string::npos) {
        return {};
    }
    return actual + nominal.substr(unit);
}

std::optional<F32> Threshold(const Parser::Map& format, const char* key) {
    F32 value = 0.0f;
    if (!format.contains(key) || Parser::Deserialize(format, key, value) != Result::SUCCESS || !std::isfinite(value)) {
        return std::nullopt;
    }
    return value;
}

}  // namespace

void FlowgraphMetricStream::sample(const F32 fill, std::string colorKey, const bool flowing) {
    const auto now = std::chrono::steady_clock::now();
    if (!flowing || (sampledAt && now - *sampledAt < kSampleInterval)) {
        return;
    }
    sampledAt = now;
    ++samples;
    history.push_back({.fill = std::isfinite(fill) ? fill : 0.0f, .colorKey = std::move(colorKey)});
    while (history.size() > Sakura::NodeStreamScope::HistoryCapacity) {
        history.pop_front();
    }
}

void FlowgraphMetricStream::update(Config config) {
    if (config.id != streamId) {
        streamId = config.id;
        history.clear();
        samples = 0;
        sampledAt.reset();
    }

    Sakura::NodeStreamScope::Config next{
        .id = config.id,
        .thresholdColorKey = kWarningTextColorKey,
        .caption = kCaption,
    };
    Reading fill;
    bool flowing = false;
    for (const auto& member : config.members) {
        const auto reading = Read(member);
        if (member.name == "bufferFill") {
            fillHelp.update(member.id, member.help);
            fill = reading;
            next.threshold = Threshold(member.format, "warning_above");
            next.fill = {.text = reading.text, .colorKey = reading.colorKey, .textColorKey = reading.textColorKey, .tooltip = fillHelp.overlay()};
        } else if (member.name == "bufferLoss") {
            lossHelp.update(member.id, member.help);
            next.loss = {.label = kLossLabel, .text = reading.text, .colorKey = reading.colorKey, .textColorKey = reading.textColorKey, .tooltip = lossHelp.overlay()};
        } else {
            rateHelp.update(member.id, member.help);
            next.rate = {.label = member.name == "sweepSpeed" ? kSweepLabel : kRateLabel, .text = reading.text,
                         .colorKey = reading.colorKey, .textColorKey = reading.textColorKey, .tooltip = rateHelp.overlay(),
                         .compact = WithoutNominal(reading.text)};
            flowing = std::isfinite(reading.fraction) ? reading.fraction > 0.0f
                                                      : std::strtod(reading.text.c_str(), nullptr) > 0.0;
        }
    }
    sample(fill.fraction, fill.colorKey, flowing);
    next.history.assign(history.begin(), history.end());
    next.samples = samples;
    scope.update(std::move(next));

    frame.update({
        .id = config.id,
        .label = kTitle,
        .background = false,
        .content = &scope,
    });
}

Sakura::Component& FlowgraphMetricStream::component() {
    return frame;
}

}  // namespace Jetstream
