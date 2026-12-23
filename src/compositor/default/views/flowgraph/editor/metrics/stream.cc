#include "stream.hh"

#include "progressbar.hh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>

namespace Jetstream {

namespace {

constexpr auto kSampleInterval = std::chrono::milliseconds(250);
constexpr const char* kTitle = "Stream";
constexpr const char* kCaption = "Buffer";
constexpr const char* kRateLabel = "BW";
constexpr std::string_view kRateSuffix = " MB/s";
constexpr F32 kPeakHeight = 0.8f;
constexpr const char* kStateLabel = "State";
constexpr const char* kDropsLabel = "Drops";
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

bool ParseNumber(const std::string& text, F64& value) {
    if (text.empty() || std::isspace(static_cast<unsigned char>(text.front()))) {
        return false;
    }
    std::istringstream input(text);
    input.imbue(std::locale::classic());
    F64 parsed = 0.0;
    input >> parsed;
    if (input.fail() || input.peek() != std::char_traits<char>::eof() || !std::isfinite(parsed)) {
        return false;
    }
    value = parsed;
    return true;
}

bool IsNumber(const std::string& text) {
    F64 value = 0.0;
    return ParseNumber(text, value);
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

void FlowgraphMetricStream::update(Config config) {
    const auto now = config.now.value_or(Clock::now());
    const auto mode = Parser::Get<std::string>(config.format, "mode");
    const bool paused = Parser::Get<bool>(config.format, "paused");
    if (config.id != streamId || mode != streamMode) {
        streamId = config.id;
        streamMode = mode;
        resetHistory();
    }

    Sakura::NodeStreamScope::Config next{
        .id = config.id,
        .compact = Parser::Get<bool>(config.format, "compact"),
    };
    if (mode == "sendRate") {
        sendRate(config, next, now, paused);
    } else {
        bufferFill(config, next, now, paused);
    }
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

void FlowgraphMetricStream::resetHistory() {
    history.clear();
    samples = 0;
    sampledAt.reset();
}

void FlowgraphMetricStream::sample(const F32 value, std::string colorKey, const Clock::time_point now) {
    if (sampledAt && now - *sampledAt < kSampleInterval) {
        return;
    }
    sampledAt = now;
    ++samples;
    history.push_back({.fill = std::isfinite(value) ? value : 0.0f, .colorKey = std::move(colorKey)});
    while (history.size() > Sakura::NodeStreamScope::HistoryCapacity) {
        history.pop_front();
    }
}

void FlowgraphMetricStream::sendRate(const Config& config, Sakura::NodeStreamScope::Config& next,
                                     const Clock::time_point now, const bool paused) {
    next.caption = kRateSuffix.substr(1);
    const bool hasPrimary = std::any_of(config.members.begin(), config.members.end(), [](const auto& member) {
        return member.name == "clients" || member.name == "connection" || member.name == "peers";
    });
    for (const auto& member : config.members) {
        const auto reading = Read(member);
        if (member.name != "throughput") {
            const bool buffers = member.name == "droppedBuffers";
            const bool drops = buffers || member.name == "droppedPackets";
            const bool secondary = drops && hasPrimary;
            auto& help = secondary ? lossHelp : rateHelp;
            auto& readout = secondary ? next.loss : next.rate;
            help.update(member.id, member.help);
            readout = {.label = member.label, .text = reading.text, .tooltip = help.overlay()};
            if (member.name == "connection") {
                readout.label = kStateLabel;
            } else if (drops) {
                readout.label = kDropsLabel;
                if (reading.text != "N/A") {
                    readout.compact = reading.text;
                    readout.text += buffers ? " buffer" : " packet";
                    if (reading.text != "1") {
                        readout.text += "s";
                    }
                }
            }
            continue;
        }

        fillHelp.update(member.id, member.help + " Bars scale to the recent peak.");
        next.fill = {.text = "N/A", .tooltip = fillHelp.overlay()};
        const std::string_view text = reading.text;
        if (!text.ends_with(kRateSuffix)) {
            resetHistory();
            continue;
        }
        const std::string number(text.substr(0, text.size() - kRateSuffix.size()));
        F64 rate = 0.0;
        if (!ParseNumber(number, rate) || rate < 0.0) {
            resetHistory();
            continue;
        }
        next.fill.text = number;
        if (!paused && (rate > 0.0 || !history.empty())) {
            sample(static_cast<F32>(rate), {}, now);
        }
    }

    const auto peak = std::ranges::max_element(history, {}, &Sakura::NodeStreamScope::Sample::fill);
    if (peak == history.end() || peak->fill == 0.0f) {
        resetHistory();
        return;
    }
    next.history.assign(history.begin(), history.end());
    for (auto& entry : next.history) {
        entry.fill = kPeakHeight * (entry.fill / peak->fill);
    }
}

void FlowgraphMetricStream::bufferFill(const Config& config, Sakura::NodeStreamScope::Config& next,
                                       const Clock::time_point now, const bool paused) {
    next.thresholdColorKey = kWarningTextColorKey;
    next.caption = kCaption;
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
            F64 leading = 0.0;
            const auto space = reading.text.find(' ');
            const std::string leadText = space == std::string::npos ? reading.text : reading.text.substr(0, space);
            flowing = std::isfinite(reading.fraction) ? reading.fraction > 0.0f
                                                      : (ParseNumber(leadText, leading) && leading > 0.0);
        }
    }
    if (!paused && flowing) {
        sample(fill.fraction, fill.colorKey, now);
    }
    next.history.assign(history.begin(), history.end());
}

}  // namespace Jetstream
