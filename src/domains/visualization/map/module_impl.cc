#include "module_impl.hh"

#include <algorithm>
#include <any>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "jetstream/render/base.hh"

namespace Jetstream::Modules {

namespace {

constexpr std::array<const char*, 4> kSlots = {"A", "B", "C", "D"};
constexpr F64 kTimestampLimit = static_cast<F64>(std::numeric_limits<U64>::max());

template<typename... Ts>
std::optional<F64> AnyCastNumber(const std::any& value) {
    std::optional<F64> result;
    const auto cast = [&]<typename T>() {
        if (const auto* typed = std::any_cast<T>(&value)) {
            result = static_cast<F64>(*typed);
            return true;
        }
        return false;
    };
    (cast.template operator()<Ts>() || ...);
    return result;
}

std::optional<F64> AnyNumber(const std::any& value) {
    const auto number = AnyCastNumber<F64, F32, I64, U64, I32, U32, I16, U16, I8, U8>(value);
    if (!number || !std::isfinite(*number)) {
        return std::nullopt;
    }

    return number;
}

template<typename T>
std::optional<std::vector<F64>> TypedVectorNumbers(const std::any& value) {
    const auto* typed = std::any_cast<std::vector<T>>(&value);
    if (!typed) {
        return std::nullopt;
    }
    return std::vector<F64>(typed->begin(), typed->end());
}

std::optional<std::vector<F64>> AnyNumbers(const std::any& value) {
    if (auto numbers = TypedVectorNumbers<F64>(value)) {
        return numbers;
    }
    if (auto numbers = TypedVectorNumbers<F32>(value)) {
        return numbers;
    }
    if (auto numbers = TypedVectorNumbers<U64>(value)) {
        return numbers;
    }
    if (auto numbers = TypedVectorNumbers<I64>(value)) {
        return numbers;
    }
    if (const auto* sequence = std::any_cast<Parser::Sequence>(&value)) {
        std::vector<F64> numbers;
        numbers.reserve(sequence->size());
        for (const auto& item : *sequence) {
            const auto number = AnyNumber(item);
            if (!number) {
                return std::nullopt;
            }
            numbers.push_back(*number);
        }
        return numbers;
    }
    return std::nullopt;
}

std::optional<F64> ReadNumber(const Parser::Map& map, const std::string& key) {
    if (!map.contains(key)) {
        return std::nullopt;
    }

    return AnyNumber(map.at(key));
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

U32 TargetIdentifier(const std::string& id) {
    U32 icao = 0;
    const auto* end = id.data() + id.size();
    const auto [last, error] = std::from_chars(id.data(), end, icao, 16);
    if (!id.empty() && error == std::errc() && last == end && icao <= 0xFFFFFF) {
        return icao;
    }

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
        const auto pair = AnyNumbers(point);
        if (!pair || pair->size() != 2) {
            continue;
        }

        const F64 latitude = pair->at(0);
        const F64 longitude = pair->at(1);
        if (!std::isfinite(latitude) || !std::isfinite(longitude) ||
            std::abs(latitude) > 90.0 || std::abs(longitude) > 180.0) {
            continue;
        }

        track.emplace_back(latitude, longitude);
    }

    if (track.size() > AdsbMapState::MaxTrackPoints) {
        track.erase(track.begin(), track.end() - AdsbMapState::MaxTrackPoints);
    }

    return track;
}

}  // namespace

std::vector<MapImpl::Target> MapImpl::ParseTargets(const Parser::Map& source) {
    std::vector<Target> targets;
    if (ReadText(source, "kind") != "targets" || !source.contains("targets")) {
        return targets;
    }

    const auto* entries = std::any_cast<Parser::Sequence>(&source.at("targets"));
    if (!entries) {
        return targets;
    }

    for (const auto& item : *entries) {
        const auto* entry = std::any_cast<Parser::Map>(&item);
        if (!entry) {
            continue;
        }

        const auto latitude = ReadNumber(*entry, "latitude");
        const auto longitude = ReadNumber(*entry, "longitude");
        if (!latitude || !longitude || std::abs(*latitude) > 90.0 || std::abs(*longitude) > 180.0) {
            continue;
        }

        Target target;
        target.id = ReadText(*entry, "id");
        auto& aircraft = target.aircraft;
        aircraft.icao = TargetIdentifier(target.id);
        aircraft.callsign = ReadText(*entry, "label");
        aircraft.latitude = static_cast<F32>(*latitude);
        aircraft.longitude = static_cast<F32>(*longitude);
        aircraft.track = ReadTrack(*entry);

        if (const auto altitude = ReadNumber(*entry, "altitude")) {
            aircraft.altitude = static_cast<F32>(*altitude);
            aircraft.hasAltitude = true;
        }

        const auto heading = ReadNumber(*entry, "heading");
        const auto speed = ReadNumber(*entry, "speed");
        if (heading || speed) {
            aircraft.heading = heading ? static_cast<F32>(*heading) : std::numeric_limits<F32>::quiet_NaN();
            aircraft.groundSpeed = speed ? static_cast<F32>(*speed) : std::numeric_limits<F32>::quiet_NaN();
            aircraft.hasVelocity = true;
        }

        if (const auto updated = ReadNumber(*entry, "updated");
            updated && *updated >= 0.0 && *updated < kTimestampLimit) {
            target.updated = static_cast<U64>(*updated);
        }

        targets.push_back(std::move(target));
    }

    return targets;
}

std::vector<AdsbMapAircraft> MapImpl::CollectTargets(const std::map<std::string, Source>& sources,
                                                     const U64 now) {
    std::vector<AdsbMapAircraft> aircraft;
    std::unordered_map<std::string, std::pair<U64, U64>> newest;
    for (const auto& [_, source] : sources) {
        for (const auto& target : source.targets) {
            auto collected = target.aircraft;
            if (target.updated) {
                collected.positionAgeSeconds =
                    static_cast<F32>(now >= *target.updated ? now - *target.updated : 0) / 1000.0f;
            }

            if (target.id.empty()) {
                aircraft.push_back(std::move(collected));
                continue;
            }

            const U64 updated = target.updated.value_or(0);
            const auto [entry, inserted] = newest.try_emplace(target.id, aircraft.size(), updated);
            if (inserted) {
                aircraft.push_back(std::move(collected));
            } else if (updated > entry->second.second) {
                aircraft[entry->second.first] = std::move(collected);
                entry->second.second = updated;
            }
        }
    }

    return aircraft;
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
        source.version = version;
    }

    std::erase_if(sources, [&](const auto& item) { return !present.contains(item.first); });

    return Result::SUCCESS;
}

Result MapImpl::createPresent() {
    auto& window = render();
    if (!window) return Result::SUCCESS;

    mapState = std::make_shared<AdsbMapState>();
    geoMapComponent = std::make_unique<Render::Components::GeoMap>(
        Render::Components::GeoMap::Config{});
    // This is the entire domain-specific contribution to the base map. Layer
    // implementations and their shaders live alongside this module.
    JST_CHECK(AddAdsbMapLayers(*geoMapComponent, mapState));
    if (savedMapView) JST_CHECK(geoMapComponent->updateUniforms(*savedMapView));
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
    if (!window) return Result::SUCCESS;
    // The surface must release its programs before layer resources are torn
    // down. This also handles a partially completed createPresent().
    if (renderSurface) JST_CHECK(window->unbind(renderSurface));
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

    if (!renderSurface || !geoMapComponent) return Result::SUCCESS;

    // One coherent presentation snapshot: icon positions, tracks and picking
    // no longer read independently from compute-owned tensors and maps.
    const auto now = static_cast<U64>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    mapState->aircraft = CollectTargets(sources, now);

    return Result::SUCCESS;
}

Result MapImpl::present() {
    if (!renderSurface || !geoMapComponent) return Result::SUCCESS;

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
    if (const auto fitted = mapAutoFit.update(mapState->aircraft,
                                              geoMapComponent->getContext(), mouseEvents, now)) {
        JST_CHECK(geoMapComponent->updateUniforms(*fitted));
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
