#include "module_impl.hh"

#include <algorithm>
#include <array>
#include <optional>

#include "jetstream/memory/attributes.hh"

namespace Jetstream::Modules {

namespace {

constexpr std::array<const char*, 4> kSlots = {"A", "B", "C", "D"};
constexpr U64 kMapPublishIntervalMilliseconds = 250;
constexpr F32 kDefaultSampleRate = 48e3f;
constexpr F32 kMinimumSampleRate = 38.4e3f;
constexpr F32 kMaximumSampleRate = 20e6f;

}  // namespace

Result AisImpl::validate() {
    validatedSignalAxes = {};
    validatedLaneCount = 0;
    validatedSampleRate = 0.0f;
    validatedMapKey.clear();

    const auto& config = *candidate();
    if (std::ranges::find(kSlots, config.slot) == kSlots.end()) {
        JST_ERROR("[MODULE_AIS] Slot must be A, B, C or D ({}).", config.slot);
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

    if (ResolveSignalAxes(inputTensor, validatedSignalAxes) != Result::SUCCESS) {
        JST_ERROR("[MODULE_AIS] Input must contain valid signal axis metadata.");
        return Result::ERROR;
    }

    std::optional<F32> inputSampleRate;
    JST_CHECK(ReadAttribute(inputTensor, "sampleRate", inputSampleRate));
    validatedSampleRate = inputSampleRate.value_or(kDefaultSampleRate);
    if (validatedSampleRate < kMinimumSampleRate) {
        JST_ERROR("[MODULE_AIS] Input sample rate must be at least 38.4 kHz ({}).", validatedSampleRate);
        return Result::ERROR;
    }
    if (validatedSampleRate > kMaximumSampleRate) {
        JST_ERROR("[MODULE_AIS] Input sample rate must not exceed 20 MHz ({}).", validatedSampleRate);
        return Result::ERROR;
    }

    validatedLaneCount = inputTensor.size() / inputTensor.shape(*validatedSignalAxes.sample);
    if (validatedSignalAxes.batch) {
        validatedLaneCount /= inputTensor.shape(*validatedSignalAxes.batch);
    }

    return Result::SUCCESS;
}

Result AisImpl::define() {
    JST_CHECK(defineInterfaceInput("signal"));

    JST_CHECK(defineReadout("shipTable", [this]() -> std::any { return shipTable.get(); }));

    return Result::SUCCESS;
}

Result AisImpl::create() {
    input = inputs().at("signal").tensor;
    signalAxes = validatedSignalAxes;
    laneCount = validatedLaneCount;
    sampleRate = validatedSampleRate;
    mapKey = validatedMapKey;

    shipMap.clear();
    shipTableDirty = true;
    mapTargetsDirty = false;
    lastMapPublish.reset();
    updateShipTable();

    return Result::SUCCESS;
}

void AisImpl::updateShipTable() {
    if (!shipTableDirty) {
        return;
    }

    std::vector<std::string> columns{"MMSI", "Name", "Speed (kt)", "Hdg", "Lat", "Lon"};
    std::vector<std::vector<std::string>> rows;
    for (const auto& [mmsi, ship] : shipMap) {
        rows.push_back({jst::fmt::format("{:09d}", mmsi),
            ship.hasName ? ship.name : "-",
            ship.hasSpeed ? jst::fmt::format("{:.1f}", ship.speed) : "-",
            ship.hasHeading ? jst::fmt::format("{:.0f}", ship.heading) : "-",
            ship.hasPosition ? jst::fmt::format("{:.4f}", ship.latitude) : "-",
            ship.hasPosition ? jst::fmt::format("{:.4f}", ship.longitude) : "-"});
    }

    Parser::Map nextShipTable;
    (void)Parser::Serialize(nextShipTable, "columns", columns);
    (void)Parser::Serialize(nextShipTable, "rows", rows);
    shipTableDirty = false;
    shipTable.publish(std::move(nextShipTable));
}

Result AisImpl::publishMapTargets(const U64 steadyNow, const U64 systemNow) {
    if (!mapTargetsDirty || !environment()) {
        return Result::SUCCESS;
    }
    if (lastMapPublish && steadyNow >= *lastMapPublish &&
        steadyNow - *lastMapPublish < kMapPublishIntervalMilliseconds) {
        return Result::SUCCESS;
    }

    JST_CHECK(environment()->set(mapKey, MapTargets(shipMap, steadyNow, systemNow)));
    lastMapPublish = steadyNow;
    mapTargetsDirty = false;

    return Result::SUCCESS;
}

const std::string& AisImpl::getMapKey() const {
    return mapKey;
}

Parser::Map AisImpl::MapTargets(const std::map<U32, ShipInfo>& ships,
                                const U64 steadyNow,
                                const U64 systemNow) {
    Parser::Sequence targets;
    for (const auto& [mmsi, ship] : ships) {
        if (!ship.hasPosition) {
            continue;
        }

        Parser::Sequence track;
        for (const auto& [latitude, longitude] : ship.track) {
            track.push_back(Parser::Sequence{latitude, longitude});
        }

        const U64 age = steadyNow >= ship.lastPositionTimestamp ? steadyNow - ship.lastPositionTimestamp : 0;
        Parser::Map target{
            {"id", jst::fmt::format("{:09d}", mmsi)},
            {"label", ship.hasName ? ship.name : std::string()},
            {"latitude", ship.latitude},
            {"longitude", ship.longitude},
            {"updated", systemNow >= age ? systemNow - age : U64{0}},
            {"track", std::move(track)},
        };
        if (ship.hasHeading) {
            target["heading"] = static_cast<F64>(ship.heading);
        }
        if (ship.hasSpeed) {
            target["speed"] = static_cast<F64>(ship.speed);
        }
        targets.push_back(std::move(target));
    }

    return Parser::Map{
        {"kind", std::string("targets")},
        {"style", std::string("ais")},
        {"category", std::string("ship")},
        {"targets", std::move(targets)},
    };
}

Result AisImpl::destroy() {
    if (environment() && lastMapPublish) {
        JST_CHECK(environment()->clear(mapKey));
    }
    mapKey.clear();
    lastMapPublish.reset();

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
