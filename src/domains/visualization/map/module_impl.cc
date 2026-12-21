#include "module_impl.hh"

#include <algorithm>
#include <any>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "jetstream/render/base.hh"
#include "tools/annotations.hh"
#include "tools/value.hh"

namespace Jetstream::Modules {

using Render::Components::Annotations;

namespace {

constexpr std::array<const char*, 4> kSlots = {"A", "B", "C", "D"};
constexpr F64 kTimestampLimit = static_cast<F64>(std::numeric_limits<U64>::max());
constexpr F64 kMinimumSpan = 1.0e-9;
constexpr F64 kMaxLatitude = 90.0;
constexpr F64 kMaxLongitude = 180.0;

std::optional<F64> ReadNumber(const Parser::Map& map, const std::string& key) {
    if (!map.contains(key)) {
        return std::nullopt;
    }

    return Value::AnyNumber(map.at(key));
}

std::string ReadText(const Parser::Map& map, const std::string& key) {
    if (!map.contains(key)) {
        return {};
    }

    if (const auto* text = std::any_cast<std::string>(&map.at(key))) {
        return *text;
    }

    return {};
}

std::optional<std::pair<F64, F64>> ReadPosition(const Parser::Map& map) {
    const auto latitude = ReadNumber(map, "latitude");
    const auto longitude = ReadNumber(map, "longitude");
    if (!latitude || !longitude || std::abs(*latitude) > kMaxLatitude || std::abs(*longitude) > kMaxLongitude) {
        return std::nullopt;
    }

    return std::pair{*latitude, *longitude};
}

std::optional<MapField::Bounds> ReadBounds(const std::any& value) {
    const auto* map = std::any_cast<Parser::Map>(&value);
    if (!map) {
        return std::nullopt;
    }

    const auto north = ReadNumber(*map, "north");
    const auto south = ReadNumber(*map, "south");
    const auto west = ReadNumber(*map, "west");
    const auto east = ReadNumber(*map, "east");
    if (!north || !south || !west || !east ||
        std::abs(*north) > kMaxLatitude || std::abs(*south) > kMaxLatitude ||
        std::abs(*west) > kMaxLongitude || std::abs(*east) > kMaxLongitude) {
        return std::nullopt;
    }

    const F64 width = *east - *west + (*east < *west ? 2 * kMaxLongitude : 0);
    const F64 height = *north - *south;
    if (width < kMinimumSpan || height < kMinimumSpan) {
        return std::nullopt;
    }

    return MapField::Bounds{*west, *north, width, height};
}

void ReadAnnotations(const Parser::Map& source,
                     Annotations::Space space,
                     std::vector<Annotations::Entry>& entries) {
    for (const auto& attribute : Value::AnnotationAttributes) {
        if (source.contains(attribute.key)) {
            Value::ParseAnnotations(attribute.kind, source.at(attribute.key), space, entries);
        }
    }
}

U32 TargetKey(const std::string& id) {
    return static_cast<U32>(std::hash<std::string>{}(id));
}

std::vector<std::pair<F64, F64>> ReadTrack(const Parser::Map& map) {
    std::vector<std::pair<F64, F64>> track;
    if (!map.contains("track")) {
        return track;
    }

    const auto* points = std::any_cast<Parser::Sequence>(&map.at("track"));
    if (!points) {
        return track;
    }

    for (const auto& point : *points) {
        const auto pair = Value::AnyNumbers(point);
        if (!pair || pair->size() != 2) {
            continue;
        }

        const F64 latitude = pair->at(0);
        const F64 longitude = pair->at(1);
        if (!std::isfinite(latitude) || !std::isfinite(longitude) ||
            std::abs(latitude) > kMaxLatitude || std::abs(longitude) > kMaxLongitude) {
            continue;
        }

        track.emplace_back(latitude, longitude);
    }

    if (track.size() > MapState::MaxTrackPoints) {
        track.erase(track.begin(), track.end() - MapState::MaxTrackPoints);
    }

    return track;
}

std::optional<MapCategory> ParseCategory(const std::string& name) {
    if (name == "aircraft") {
        return MapCategory::Aircraft;
    }
    if (name == "ship") {
        return MapCategory::Ship;
    }
    if (name == "balloon") {
        return MapCategory::Balloon;
    }
    if (name == "vehicle") {
        return MapCategory::Vehicle;
    }
    if (name == "station") {
        return MapCategory::Station;
    }
    if (name == "generic") {
        return MapCategory::Generic;
    }

    return std::nullopt;
}

}  // namespace

std::vector<MapImpl::Entry> MapImpl::ParseTargets(const Parser::Map& source) {
    std::vector<Entry> targets;
    if (ReadText(source, "kind") != "targets" || !source.contains("targets")) {
        return targets;
    }

    const auto* entries = std::any_cast<Parser::Sequence>(&source.at("targets"));
    if (!entries) {
        return targets;
    }

    const auto fallback = ParseCategory(ReadText(source, "category"))
        .value_or(ReadText(source, "style") == "adsb" ? MapCategory::Aircraft : MapCategory::Generic);

    for (const auto& item : *entries) {
        const auto* entry = std::any_cast<Parser::Map>(&item);
        if (!entry) {
            continue;
        }

        const auto position = ReadPosition(*entry);
        if (!position) {
            continue;
        }

        Entry result;
        auto& target = result.target;
        target.id = ReadText(*entry, "id");
        target.key = TargetKey(target.id);
        target.category = ParseCategory(ReadText(*entry, "category")).value_or(fallback);
        target.label = ReadText(*entry, "label");
        target.latitude = static_cast<F32>(position->first);
        target.longitude = static_cast<F32>(position->second);
        target.track = ReadTrack(*entry);

        if (const auto altitude = ReadNumber(*entry, "altitude")) {
            target.altitude = static_cast<F32>(*altitude);
            target.hasAltitude = true;
        }

        const auto heading = ReadNumber(*entry, "heading");
        const auto speed = ReadNumber(*entry, "speed");
        if (heading || speed) {
            target.heading = heading ? static_cast<F32>(*heading) : std::numeric_limits<F32>::quiet_NaN();
            target.speed = speed ? static_cast<F32>(*speed) : std::numeric_limits<F32>::quiet_NaN();
            target.hasVelocity = true;
        }

        if (const auto updated = ReadNumber(*entry, "updated");
            updated && *updated >= 0.0 && *updated < kTimestampLimit) {
            result.updated = static_cast<U64>(*updated);
        }

        targets.push_back(std::move(result));
    }

    return targets;
}

std::optional<MapObserver> MapImpl::ParseObserver(const Parser::Map& source) {
    if (ReadText(source, "kind") != "observer") {
        return std::nullopt;
    }

    const auto position = ReadPosition(source);
    if (!position) {
        return std::nullopt;
    }

    MapObserver observer;
    observer.label = ReadText(source, "label");
    observer.latitude = static_cast<F32>(position->first);
    observer.longitude = static_cast<F32>(position->second);

    if (const auto accuracy = ReadNumber(source, "accuracy"); accuracy && *accuracy > 0.0) {
        observer.accuracy = static_cast<F32>(*accuracy);
    }

    if (source.contains("rings")) {
        for (const auto radius : Value::AnyNumbers(source.at("rings")).value_or(std::vector<F64>{})) {
            if (observer.rings.size() == MapState::MaxRings) {
                break;
            }
            if (std::isfinite(radius) && radius > 0.0) {
                observer.rings.push_back(static_cast<F32>(radius));
            }
        }
    }

    return observer;
}

std::vector<MapCircle> MapImpl::ParseCircles(const Parser::Map& source) {
    std::vector<MapCircle> circles;
    if (ReadText(source, "kind") != "areas" || !source.contains("circles")) {
        return circles;
    }

    const auto* entries = std::any_cast<Parser::Sequence>(&source.at("circles"));
    if (!entries) {
        return circles;
    }

    const auto fallback = ParseCategory(ReadText(source, "category")).value_or(MapCategory::Generic);

    for (const auto& item : *entries) {
        if (circles.size() == MapState::MaxCircles) {
            break;
        }

        const auto* entry = std::any_cast<Parser::Map>(&item);
        if (!entry) {
            continue;
        }

        const auto position = ReadPosition(*entry);
        const auto radius = ReadNumber(*entry, "radius");
        if (!position || !radius || *radius <= 0.0) {
            continue;
        }

        circles.push_back({
            .label = ReadText(*entry, "label"),
            .category = ParseCategory(ReadText(*entry, "category")).value_or(fallback),
            .latitude = static_cast<F32>(position->first),
            .longitude = static_cast<F32>(position->second),
            .radius = static_cast<F32>(*radius),
        });
    }

    return circles;
}

std::shared_ptr<const MapField> MapImpl::ParseField(const Parser::Map& source) {
    if (ReadText(source, "kind") != "annotations" || !source.contains("bounds") ||
        !source.contains("grid")) {
        return {};
    }

    const auto bounds = ReadBounds(source.at("bounds"));
    const auto* rows = std::any_cast<Parser::Sequence>(&source.at("grid"));
    if (!bounds || !rows || rows->empty() || rows->size() > MapState::MaxSamples) {
        return {};
    }

    auto field = std::make_shared<MapField>();
    field->bounds = *bounds;
    if (source.contains("contours")) {
        field->contours = Value::ParseContours(source.at("contours"));
    }
    field->size.y = rows->size();
    for (const auto& row : *rows) {
        const auto values = Value::AnyNumbers(row);
        if (!values || values->empty() || values->size() > MapState::MaxSamples / rows->size()) {
            return {};
        }
        if (!field->size.x) {
            field->size.x = values->size();
            if (!field->contours.levels.empty()) {
                field->pixels.reserve(field->size.x * field->size.y);
            }
        }
        if (field->size.x != values->size() ||
            std::any_of(values->begin(), values->end(), [](F64 sample) {
                return !std::isfinite(sample) || std::abs(sample) > std::numeric_limits<F32>::max();
            })) {
            return {};
        }
        if (!field->contours.levels.empty()) {
            field->pixels.insert(field->pixels.end(), values->begin(), values->end());
        }
    }
    ReadAnnotations(source, Annotations::Space::Pixels, field->entries);

    if (field->entries.empty() && field->contours.levels.empty()) {
        return {};
    }

    return field;
}

std::vector<MapTarget> MapImpl::CollectTargets(const std::map<std::string, Source>& sources,
                                               const U64 now) {
    std::vector<MapTarget> targets;
    std::unordered_map<std::string, std::pair<U64, U64>> newest;
    for (const auto& [_, source] : sources) {
        for (const auto& entry : source.targets) {
            auto collected = entry.target;
            if (entry.updated) {
                collected.positionAgeSeconds =
                    static_cast<F32>(now >= *entry.updated ? now - *entry.updated : 0) / 1000.0f;
            }

            if (entry.target.id.empty()) {
                targets.push_back(std::move(collected));
                continue;
            }

            const U64 updated = entry.updated.value_or(0);
            const auto [slot, inserted] = newest.try_emplace(entry.target.id, targets.size(), updated);
            if (inserted) {
                targets.push_back(std::move(collected));
            } else if (updated > slot->second.second) {
                targets[slot->second.first] = std::move(collected);
                slot->second.second = updated;
            }
        }
    }

    return targets;
}

Result MapImpl::validate() {
    validatedPrefix.clear();

    const auto& config = *candidate();
    if (std::ranges::find(kSlots, config.slot) == kSlots.end()) {
        JST_ERROR("[MODULE_MAP] Slot must be A, B, C or D ({}).", config.slot);
        return Result::ERROR;
    }

    validatedPrefix = jst::fmt::format("geo/{}/", config.slot);

    return Result::SUCCESS;
}

Result MapImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::SURFACE));
    JST_CHECK(defineTaint(Module::Taint::STATIC_OUTPUT));

    return Result::SUCCESS;
}

Result MapImpl::create() {
    prefix = validatedPrefix;
    sources.clear();

    return Result::SUCCESS;
}

Result MapImpl::destroy() {
    JST_CHECK(destroyPresent());
    sources.clear();

    return Result::SUCCESS;
}

Result MapImpl::refreshSources() {
    if (!environment()) {
        return Result::SUCCESS;
    }

    std::vector<std::pair<std::string, U64>> versions;
    JST_CHECK(environment()->versions(versions));

    std::unordered_set<std::string> present;
    for (const auto& [key, version] : versions) {
        if (!key.starts_with(prefix)) {
            continue;
        }

        present.insert(key);
        auto& source = sources[key];
        if (source.version == version) {
            continue;
        }

        Parser::Map value;
        JST_CHECK(environment()->get(key, value));
        source.targets = ParseTargets(value);
        source.observer = ParseObserver(value);
        source.circles = ParseCircles(value);
        source.field = ParseField(value);
        source.entries.clear();
        if (ReadText(value, "kind") == "annotations" && !value.contains("grid")) {
            ReadAnnotations(value, Annotations::Space::Geographic, source.entries);
        }
        source.version = version;
    }

    std::erase_if(sources, [&](const auto& item) { return !present.contains(item.first); });

    return Result::SUCCESS;
}

Result MapImpl::createPresent() {
    auto& window = render();
    if (!window) {
        return Result::SUCCESS;
    }

    mapState = std::make_shared<MapState>();
    geoMapComponent = std::make_unique<Render::Components::GeoMap>(
        Render::Components::GeoMap::Config{});
    JST_CHECK(AddMapLayers(*geoMapComponent, mapState));
    if (savedMapView) {
        JST_CHECK(geoMapComponent->updateUniforms(*savedMapView));
    }
    const SurfaceEvent initialView{SurfaceEventType::Resize, viewSize, viewScale};
    JST_CHECK(geoMapComponent->processInteraction({&initialView, 1}, {}));
    JST_CHECK(geoMapComponent->create(window.get()));

    {
        Render::Texture::Config cfg;
        cfg.size = viewSize;
        JST_CHECK(window->build(framebufferTexture, cfg));
    }
    {
        Render::Surface::Config cfg;
        cfg.framebuffer = framebufferTexture;
        cfg.multisampled = false;
        cfg.retained = true;
        JST_CHECK(geoMapComponent->surface(cfg));
        JST_CHECK(window->build(renderSurface, cfg));
        JST_CHECK(window->bind(renderSurface));
    }
    return surfaceCreateManifest({
        .id = "default",
        .size = viewSize,
        .surface = framebufferTexture,
    });
}

Result MapImpl::destroyPresent() {
    auto& window = render();
    if (!window) {
        return Result::SUCCESS;
    }
    // The surface must release its programs before layer resources are torn
    // down. This also handles a partially completed createPresent().
    if (renderSurface) {
        JST_CHECK(window->unbind(renderSurface));
    }
    if (geoMapComponent) {
        savedMapView = geoMapComponent->getUniforms();
        JST_CHECK(geoMapComponent->destroy(window.get()));
    }
    renderSurface.reset();
    framebufferTexture.reset();
    geoMapComponent.reset();
    mapState.reset();
    return Result::SUCCESS;
}

Result MapImpl::capture() {
    JST_CHECK(refreshSources());

    if (!renderSurface || !geoMapComponent) {
        return Result::SUCCESS;
    }

    // One coherent presentation snapshot: icon positions, tracks and picking
    // no longer read independently from compute-owned tensors and maps.
    const auto now = static_cast<U64>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    mapState->targets = CollectTargets(sources, now);
    mapState->observers.clear();
    mapState->entries.clear();
    mapState->field.reset();
    for (const auto& [_, source] : sources) {
        if (source.field) {
            mapState->field = source.field;
            break;
        }
    }
    const U64 fieldEntries = mapState->field ? mapState->field->entries.size() : 0;
    const U64 remaining = Annotations::MaxEntries - fieldEntries;
    mapState->circles.clear();
    for (const auto& [_, source] : sources) {
        const auto count = std::min<U64>(source.entries.size(), remaining - mapState->entries.size());
        mapState->entries.insert(mapState->entries.end(), source.entries.begin(), source.entries.begin() + count);
        if (source.observer && mapState->observers.size() < MapState::MaxObservers) {
            mapState->observers.push_back(*source.observer);
        }
        for (const auto& circle : source.circles) {
            if (mapState->circles.size() == MapState::MaxCircles) {
                break;
            }
            mapState->circles.push_back(circle);
        }
    }

    return Result::SUCCESS;
}

Result MapImpl::present() {
    if (!renderSurface || !geoMapComponent) {
        return Result::SUCCESS;
    }

    const auto now = static_cast<U64>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
    const auto surfaceEvents = surfaceConsumeSurfaceEvents();
    std::vector<MouseEvent> mouseEvents;
    for (const auto& input : surfaceConsumeInputEvents()) {
        if (const auto mouse = SurfaceMouseEvent(input)) {
            mouseEvents.push_back(*mouse);
        }
    }
    JST_CHECK(geoMapComponent->processInteraction(surfaceEvents, mouseEvents));
    if (mapAutoFit.active()) {
        std::vector<MapTarget> positions = mapState->targets;
        if (std::ranges::any_of(positions, MapTargetVisible)) {
            for (const auto& observer : mapState->observers) {
                positions.push_back({.latitude = observer.latitude, .longitude = observer.longitude});
            }
        }
        if (const auto fitted = mapAutoFit.update(positions, geoMapComponent->getContext(),
                                                   mouseEvents, now, mapState->field.get())) {
            JST_CHECK(geoMapComponent->updateUniforms(*fitted));
        }
    }
    const auto& view = geoMapComponent->getUniforms();
    const Extent2D<U64> nextSize = {
        static_cast<U64>(view.viewportWidth), static_cast<U64>(view.viewportHeight),
    };
    if (nextSize.x != viewSize.x || nextSize.y != viewSize.y) {
        viewSize = nextSize;
        renderSurface->size(viewSize);
        JST_CHECK(surfaceUpdateManifestSize("default", viewSize));
    }
    viewScale = view.surfaceScale;
    return geoMapComponent->present();
}

}  // namespace Jetstream::Modules
