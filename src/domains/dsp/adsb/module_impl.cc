#include "module_impl.hh"

#include <algorithm>
#include <array>
#include <optional>

#include "jetstream/memory/attributes.hh"
#include "jetstream/memory/axis.hh"

namespace Jetstream::Modules {

namespace {

constexpr std::array<const char*, 4> kSlots = {"A", "B", "C", "D"};
constexpr U64 kMapPublishIntervalMilliseconds = 250;

}  // namespace

Result AdsbImpl::validate() {
    validatedSampleAxis = 0;
    validatedBatchAxis.reset();
    validatedMapKey.clear();

    const auto& config = *candidate();
    if (std::ranges::find(kSlots, config.slot) == kSlots.end()) {
        JST_ERROR("[MODULE_ADSB] Slot must be A, B, C or D ({}).", config.slot);
        return Result::ERROR;
    }
    validatedMapKey = jst::fmt::format("geo/{}/{}", config.slot, name());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    SignalAxes axes;
    if (ResolveSignalAxes(inputTensor, axes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_ADSB] Input must contain valid signal axis metadata.");
        return Result::ERROR;
    }
    if (axes.channel) {
        JST_ERROR("[MODULE_ADSB] Channel inputs are not supported.");
        return Result::ERROR;
    }
    const Index expectedRank = axes.batch ? 2 : 1;
    if (inputTensor.rank() != expectedRank) {
        JST_ERROR("[MODULE_ADSB] Input must contain only a sample axis and "
                  "an optional batch axis.");
        return Result::ERROR;
    }

    std::optional<F32> frequency;
    std::optional<F32> sampleRate;
    JST_CHECK(ReadAttribute(inputTensor, "frequency", frequency));
    JST_CHECK(ReadAttribute(inputTensor, "sampleRate", sampleRate));
    if (sampleRate && *sampleRate != 2.0e6f) {
        JST_ERROR("[MODULE_ADSB] Input sample rate must be 2 MHz ({}).",
                  *sampleRate);
        return Result::ERROR;
    }

    validatedSampleAxis = *axes.sample;
    validatedBatchAxis = axes.batch;

    return Result::SUCCESS;
}

Result AdsbImpl::define() {
    JST_CHECK(defineInterfaceInput("signal"));

    JST_CHECK(defineReadout("aircraftTable", [this]() -> std::any { return aircraftTable.get(); }));

    return Result::SUCCESS;
}

Result AdsbImpl::create() {
    input = inputs().at("signal").tensor;
    sampleAxis = validatedSampleAxis;
    batchAxis = validatedBatchAxis;
    mapKey = validatedMapKey;

    std::optional<F32> frequency;
    std::optional<F32> sampleRate;
    JST_CHECK(ReadAttribute(input, "frequency", frequency));
    JST_CHECK(ReadAttribute(input, "sampleRate", sampleRate));
    if (frequency) {
        JST_INFO("[MODULE_ADSB] Input frequency: {:.2f} MHz", *frequency / 1e6f);
    }
    if (sampleRate) {
        JST_INFO("[MODULE_ADSB] Input sample rate: {:.2f} MHz", *sampleRate / 1e6f);
    }

    aircraftMap.clear();
    aircraftTableDirty = true;
    mapTargetsDirty = false;
    lastMapPublish.reset();
    updateAircraftTable();

    return Result::SUCCESS;
}

void AdsbImpl::updateAircraftTable() {
    if (!aircraftTableDirty) {
        return;
    }

    std::vector<std::string> columns{"ICAO", "Callsign", "Alt (ft)", "Speed (kt)", "Hdg", "Lat", "Lon"};
    std::vector<std::vector<std::string>> rows;
    for (const auto& [icao, ac] : aircraftMap) {
        rows.push_back({jst::fmt::format("{:06X}", icao),
            ac.hasCallsign ? ac.callsign : "-",
            ac.hasAltitude ? jst::fmt::format("{}", ac.altitude) : "-",
            ac.hasVelocity ? jst::fmt::format("{:.0f}", ac.speed) : "-",
            ac.hasVelocity ? jst::fmt::format("{:.0f}", ac.heading) : "-",
            ac.hasPosition ? jst::fmt::format("{:.4f}", ac.latitude) : "-",
            ac.hasPosition ? jst::fmt::format("{:.4f}", ac.longitude) : "-"});
    }

    Parser::Map nextAircraftTable;
    (void)Parser::Serialize(nextAircraftTable, "columns", columns);
    (void)Parser::Serialize(nextAircraftTable, "rows", rows);
    aircraftTableDirty = false;
    aircraftTable.publish(std::move(nextAircraftTable));
}

Result AdsbImpl::publishMapTargets(const U64 steadyNow, const U64 systemNow) {
    if (!mapTargetsDirty || !environment()) {
        return Result::SUCCESS;
    }
    if (lastMapPublish && steadyNow >= *lastMapPublish &&
        steadyNow - *lastMapPublish < kMapPublishIntervalMilliseconds) {
        return Result::SUCCESS;
    }

    JST_CHECK(environment()->set(mapKey, MapTargets(aircraftMap, steadyNow, systemNow)));
    lastMapPublish = steadyNow;
    mapTargetsDirty = false;

    return Result::SUCCESS;
}

const std::string& AdsbImpl::getMapKey() const {
    return mapKey;
}

Parser::Map AdsbImpl::MapTargets(const std::map<U32, AircraftInfo>& aircraft,
                                 const U64 steadyNow,
                                 const U64 systemNow) {
    Parser::Sequence targets;
    for (const auto& [icao, ac] : aircraft) {
        if (!ac.hasPosition) {
            continue;
        }

        Parser::Sequence track;
        for (const auto& [latitude, longitude] : ac.track) {
            track.push_back(Parser::Sequence{latitude, longitude});
        }

        const U64 age = steadyNow >= ac.lastPositionTimestamp ? steadyNow - ac.lastPositionTimestamp : 0;
        Parser::Map target{
            {"id", jst::fmt::format("{:06X}", icao)},
            {"label", ac.hasCallsign ? ac.callsign : std::string()},
            {"latitude", ac.latitude},
            {"longitude", ac.longitude},
            {"updated", systemNow >= age ? systemNow - age : U64{0}},
            {"track", std::move(track)},
        };
        if (ac.hasAltitude) {
            target["altitude"] = static_cast<F64>(ac.altitude);
        }
        if (ac.hasVelocity) {
            target["heading"] = static_cast<F64>(ac.heading);
            target["speed"] = static_cast<F64>(ac.speed);
        }
        targets.push_back(std::move(target));
    }

    return Parser::Map{
        {"kind", std::string("targets")},
        {"style", std::string("adsb")},
        {"category", std::string("aircraft")},
        {"targets", std::move(targets)},
    };
}

Result AdsbImpl::destroy() {
    if (environment() && lastMapPublish) {
        JST_CHECK(environment()->clear(mapKey));
    }
    mapKey.clear();
    lastMapPublish.reset();

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
