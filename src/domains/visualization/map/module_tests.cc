#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <any>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/instance.hh"
#include "jetstream/platform.hh"
#include "jetstream/scheduler_context.hh"
#include "jetstream/domains/visualization/map/module.hh"
#include "jetstream/render/base/program.hh"
#include "jetstream/render/base/window.hh"

#include "module_impl.hh"
#include "flowgraph_fixture.hh"
#include "map_shaders.hh"
#include "render/components/geomap_tiles.hh"
#include "surface_fixture.hh"

using namespace Jetstream;
using Render::Components::Annotations;

namespace {

struct MapImplAccess : Modules::MapImpl {
    static auto sourcesMember() { return &MapImplAccess::sources; }
    static auto mapMember() { return &MapImplAccess::geoMapComponent; }
    static auto mapStateMember() { return &MapImplAccess::mapState; }
    static auto mapAutoFitMember() { return &MapImplAccess::mapAutoFit; }
};

Parser::Map AircraftSource(const Parser::Sequence& targets) {
    return Parser::Map{
        {"kind", std::string("targets")},
        {"style", std::string("adsb")},
        {"targets", targets},
    };
}

}  // namespace

TEST_CASE("Map parses published targets with any numeric type",
          "[modules][map][environment]") {
    const auto targets = Modules::MapImpl::ParseTargets(AircraftSource({
        Parser::Map{
            {"id", std::string("ABC123")},
            {"label", std::string("UAL123")},
            {"latitude", F64{38.5}},
            {"longitude", F32{-122.25f}},
            {"altitude", I64{32000}},
            {"heading", I32{45}},
            {"speed", U64{240}},
            {"updated", U64{1000}},
            {"track", Parser::Sequence{
                Parser::Sequence{F64{38.0}, F64{-122.5}},
                Parser::Sequence{I64{38}, I64{-122}},
                std::vector<F64>{38.1, -121.9},
                std::vector<F32>{38.25f, -121.75f},
                Parser::Sequence{F64{91.0}, F64{0.0}},
                std::vector<F64>{38.0},
                std::string("bad"),
            }},
        },
        Parser::Map{
            {"id", std::string("north-receiver")},
            {"latitude", I16{-10}},
            {"longitude", U8{20}},
            {"heading", F64{90.0}},
        },
        Parser::Map{
            {"id", std::string("DEF456")},
            {"label", std::string("SWA22")},
            {"latitude", F64{37.0}},
            {"longitude", F64{-121.0}},
            {"speed", F64{240.0}},
        },
    }));

    REQUIRE(targets.size() == 3);

    const auto& first = targets[0];
    REQUIRE(first.target.id == "ABC123");
    REQUIRE(first.target.key == static_cast<U32>(std::hash<std::string>{}("ABC123")));
    REQUIRE(first.target.category == Modules::MapCategory::Aircraft);
    REQUIRE(first.target.label == "UAL123");
    REQUIRE(first.target.latitude == 38.5f);
    REQUIRE(first.target.longitude == -122.25f);
    REQUIRE(first.target.hasAltitude);
    REQUIRE(first.target.altitude == 32000.0f);
    REQUIRE(first.target.hasVelocity);
    REQUIRE(first.target.heading == 45.0f);
    REQUIRE(first.target.speed == 240.0f);
    REQUIRE(first.updated == U64{1000});
    REQUIRE(first.target.track == std::vector<std::pair<F64, F64>>{
        {38.0, -122.5}, {38.0, -122.0}, {38.1, -121.9}, {38.25, -121.75}});
    REQUIRE(Modules::FormatMapDataBlock(first.target) == "UAL123\n320 24\nAGE ?");

    const auto& second = targets[1];
    REQUIRE(second.target.key != 0);
    REQUIRE(second.target.latitude == -10.0f);
    REQUIRE(second.target.longitude == 20.0f);
    REQUIRE(second.target.label.empty());
    REQUIRE_FALSE(second.target.hasAltitude);
    REQUIRE(second.target.hasVelocity);
    REQUIRE(std::isnan(second.target.speed));
    REQUIRE_FALSE(second.updated.has_value());
    REQUIRE(second.target.track.empty());

    const auto& third = targets[2];
    REQUIRE(third.target.hasVelocity);
    REQUIRE(std::isnan(third.target.heading));
    REQUIRE(third.target.speed == 240.0f);
    REQUIRE(Modules::FormatMapDataBlock(third.target) == "SWA22\n--- 24\nAGE ?");
}

TEST_CASE("Map shows an aircraft reported by several sources once, from the newest report",
          "[modules][map][environment]") {
    std::map<std::string, Modules::MapImpl::Source> sources;
    sources["geo/A/north"].targets = {
        {.target = {.key = 0xABC123, .id = "ABC123", .latitude = 38}, .updated = 9000},
        {.target = {.key = 1, .id = "1", .latitude = 1}},
        {.target = {.latitude = 10}},
    };
    sources["geo/A/south"].targets = {
        {.target = {.key = 0xABC123, .id = "ABC123", .latitude = 39}, .updated = 9500},
        {.target = {.key = 1, .id = "1", .latitude = 2}},
        {.target = {.key = 1, .id = "01", .latitude = 3}},
        {.target = {.latitude = 11}},
    };
    sources["geo/A/west"].targets = {
        {.target = {.key = 0xABC123, .id = "ABC123", .latitude = 37}, .updated = 9200},
    };

    const auto aircraft = Modules::MapImpl::CollectTargets(sources, 10000);
    REQUIRE(aircraft.size() == 5);
    REQUIRE(aircraft[0].key == 0xABC123);
    REQUIRE(aircraft[0].latitude == 39.0f);
    REQUIRE(aircraft[0].positionAgeSeconds == 0.5f);
    REQUIRE(aircraft[1].latitude == 1.0f);
    REQUIRE_FALSE(aircraft[1].positionAgeSeconds.has_value());
    REQUIRE(aircraft[2].latitude == 10.0f);
    REQUIRE(aircraft[3].latitude == 3.0f);
    REQUIRE(aircraft[4].latitude == 11.0f);
}

TEST_CASE("Map reads target categories from the entry and from each target",
          "[modules][map][environment]") {
    const auto targets = Modules::MapImpl::ParseTargets({
        {"kind", std::string("targets")},
        {"category", std::string("ship")},
        {"targets", Parser::Sequence{
            Parser::Map{{"id", std::string("366123456")}, {"latitude", F64{37.8}},
                        {"longitude", F64{-122.4}}, {"speed", F64{12.0}}},
            Parser::Map{{"id", std::string("SONDE")}, {"category", std::string("balloon")},
                        {"latitude", F64{38.0}}, {"longitude", F64{-121.0}}},
            Parser::Map{{"id", std::string("X")}, {"category", std::string("spaceship")},
                        {"latitude", F64{38.0}}, {"longitude", F64{-121.0}}},
        }},
    });
    REQUIRE(targets.size() == 3);
    CHECK(targets[0].target.category == Modules::MapCategory::Ship);
    CHECK(targets[0].target.id == "366123456");
    CHECK(targets[1].target.category == Modules::MapCategory::Balloon);
    CHECK(targets[2].target.category == Modules::MapCategory::Ship);

    const auto plain = Modules::MapImpl::ParseTargets({
        {"kind", std::string("targets")},
        {"targets", Parser::Sequence{Parser::Map{{"latitude", F64{1.0}}, {"longitude", F64{2.0}}}}},
    });
    REQUIRE(plain.size() == 1);
    CHECK(plain[0].target.category == Modules::MapCategory::Generic);

    Render::Components::MapContext context;
    auto view = context.view;
    view.centerLat = 37.8f;
    view.centerLon = -122.4f;
    REQUIRE(context.update(view) == Result::SUCCESS);
    const auto visible = Modules::MapVisibleTargets(std::vector{targets[0].target}, context);
    REQUIRE(visible.size() == 1);
    CHECK_FALSE(visible[0].heading.has_value());
}

TEST_CASE("Map reads observers and areas", "[modules][map][environment]") {
    const Parser::Map source = {
        {"kind", std::string("observer")},
        {"label", std::string("RX")},
        {"latitude", F64{37.87}},
        {"longitude", F64{-122.25}},
        {"accuracy", F64{25.0}},
        {"rings", std::vector<F64>{50000.0, -1.0, 100000.0, 150000.0, 200000.0, 250000.0, 300000.0, 350000.0}},
    };
    REQUIRE(Modules::MapImpl::ParseTargets(source).empty());
    REQUIRE(Modules::MapImpl::ParseCircles(source).empty());
    const auto observer = Modules::MapImpl::ParseObserver(source);
    REQUIRE(observer.has_value());
    CHECK(observer->label == "RX");
    CHECK(observer->accuracy == 25.0f);
    REQUIRE(observer->rings.size() == Modules::MapState::MaxRings);
    CHECK(observer->rings.front() == 50000.0f);
    CHECK(observer->rings.back() == 300000.0f);

    const auto sequenceRings = Modules::MapImpl::ParseObserver({
        {"kind", std::string("observer")},
        {"latitude", I64{37}},
        {"longitude", I64{-122}},
        {"accuracy", F64{0.0}},
        {"rings", Parser::Sequence{I64{10000}, F64{20000.0}}},
    });
    REQUIRE(sequenceRings.has_value());
    CHECK_FALSE(sequenceRings->accuracy.has_value());
    CHECK(sequenceRings->rings == std::vector<F32>{10000.0f, 20000.0f});

    CHECK_FALSE(Modules::MapImpl::ParseObserver({{"kind", std::string("observer")},
                                                 {"latitude", F64{95.0}},
                                                 {"longitude", F64{0.0}}}).has_value());

    const Parser::Map areas = {
        {"kind", std::string("areas")},
        {"category", std::string("aircraft")},
        {"circles", Parser::Sequence{
            Parser::Map{{"label", std::string("Class B")}, {"latitude", F64{37.62}},
                        {"longitude", F64{-122.38}}, {"radius", F64{55560.0}}},
            Parser::Map{{"label", std::string("Harbor")}, {"category", std::string("ship")},
                        {"latitude", F64{37.8}}, {"longitude", F64{-122.3}}, {"radius", I64{3000}}},
            Parser::Map{{"latitude", F64{37.8}}, {"longitude", F64{-122.3}}, {"radius", F64{0.0}}},
            Parser::Map{{"latitude", F64{37.8}}, {"radius", F64{10.0}}},
        }},
    };
    CHECK_FALSE(Modules::MapImpl::ParseObserver(areas).has_value());
    const auto circles = Modules::MapImpl::ParseCircles(areas);
    REQUIRE(circles.size() == 2);
    CHECK(circles[0].label == "Class B");
    CHECK(circles[0].category == Modules::MapCategory::Aircraft);
    CHECK(circles[0].radius == 55560.0f);
    CHECK(circles[1].category == Modules::MapCategory::Ship);
    CHECK(circles[1].radius == 3000.0f);

    Parser::Sequence many;
    for (U64 i = 0; i < Modules::MapState::MaxCircles + 4; ++i) {
        many.push_back(Parser::Map{{"latitude", F64{1.0}}, {"longitude", F64{2.0}}, {"radius", F64{100.0}}});
    }
    CHECK(Modules::MapImpl::ParseCircles({{"kind", std::string("areas")}, {"circles", many}}).size() ==
          Modules::MapState::MaxCircles);
}

TEST_CASE("Map skips sources and targets it cannot place",
          "[modules][map][environment]") {
    REQUIRE(Modules::MapImpl::ParseTargets({}).empty());
    REQUIRE(Modules::MapImpl::ParseTargets({{"kind", std::string("path")},
                                      {"targets", Parser::Sequence{}}}).empty());
    REQUIRE(Modules::MapImpl::ParseTargets({{"kind", std::string("targets")},
                                      {"targets", std::string("none")}}).empty());

    const auto targets = Modules::MapImpl::ParseTargets(AircraftSource({
        std::string("not a map"),
        Parser::Map{{"id", std::string("1")}, {"latitude", F64{10.0}}},
        Parser::Map{{"id", std::string("2")}, {"latitude", F64{91.0}}, {"longitude", F64{0.0}}},
        Parser::Map{{"id", std::string("3")}, {"latitude", F64{0.0}}, {"longitude", F64{181.0}}},
        Parser::Map{{"id", std::string("4")}, {"latitude", std::string("0")}, {"longitude", F64{0.0}}},
        Parser::Map{{"id", std::string("5")},
                    {"latitude", std::numeric_limits<F64>::quiet_NaN()},
                    {"longitude", F64{0.0}}},
        Parser::Map{{"id", std::string("6")}, {"latitude", F64{1.0}}, {"longitude", F64{2.0}},
                    {"updated", F64{-1.0}}},
        Parser::Map{{"id", std::string("7")}, {"latitude", F64{1.0}}, {"longitude", F64{2.0}},
                    {"updated", F64{18446744073709551616.0}}},
    }));

    REQUIRE(targets.size() == 2);
    REQUIRE(targets[0].target.id == "6");
    REQUIRE_FALSE(targets[0].updated.has_value());
    REQUIRE(targets[1].target.id == "7");
    REQUIRE_FALSE(targets[1].updated.has_value());
}

TEST_CASE("Map keeps every target and bounds its track points",
          "[modules][map][environment]") {
    Parser::Sequence track;
    for (U64 i = 0; i < Modules::MapState::MaxTrackPoints + 10; ++i) {
        track.push_back(Parser::Sequence{F64{0.0}, static_cast<F64>(i) * 0.01});
    }

    Parser::Sequence entries;
    for (U64 i = 0; i < Modules::MapState::MaxTargets + 5; ++i) {
        entries.push_back(Parser::Map{
            {"id", jst::fmt::format("{:06X}", i)},
            {"latitude", F64{0.0}},
            {"longitude", F64{0.0}},
            {"track", track},
        });
    }

    const auto targets = Modules::MapImpl::ParseTargets(AircraftSource(entries));
    REQUIRE(targets.size() == Modules::MapState::MaxTargets + 5);
    REQUIRE(targets.front().target.track.size() == Modules::MapState::MaxTrackPoints);
    REQUIRE(targets.front().target.track.front().second == Catch::Approx(0.1));
}

TEST_CASE("Map rejects slots outside A to D",
          "[modules][map][validation]") {
    const auto implementations = Registry::ListAvailableModules("map");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            for (const auto* slot : {"A", "B", "C", "D"}) {
                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("map", impl.device, impl.runtime,
                                              impl.provider, module) == Result::SUCCESS);
                Modules::Map config;
                config.slot = slot;
                REQUIRE(module->create("test", config, {}) == Result::SUCCESS);
                REQUIRE(module->outputs().empty());
                REQUIRE(module->destroy() == Result::SUCCESS);
            }

            for (const auto* slot : {"", "E", "a", "AB"}) {
                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("map", impl.device, impl.runtime,
                                              impl.provider, module) == Result::SUCCESS);
                Modules::Map config;
                config.slot = slot;
                REQUIRE(module->create("test", config, {}) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            }
        }
    }
}

TEST_CASE_METHOD(FlowgraphFixture,
                 "Map follows the environment entries of its slot",
                 "[modules][map][environment]") {
    const auto implementations = Registry::ListAvailableModules("map");
    REQUIRE(!implementations.empty());

    const std::shared_ptr<Flowgraph::Environment> environment(
        std::shared_ptr<void>{}, &flowgraph->environment());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            REQUIRE(environment->clearAll() == Result::SUCCESS);

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("map", impl.device, impl.runtime,
                                          impl.provider, module, environment) == Result::SUCCESS);
            Modules::Map config;
            config.slot = "B";
            REQUIRE(module->create("test", config, {}) == Result::SUCCESS);

            auto* map = module->getImpl<Modules::MapImpl>();
            REQUIRE(map != nullptr);
            const auto& sources = map->*MapImplAccess::sourcesMember();
            const auto scheduler = module->context()->scheduler();

            const auto target = [](F64 latitude) {
                return AircraftSource({Parser::Map{
                    {"id", std::string("ABC123")},
                    {"latitude", latitude},
                    {"longitude", F64{0.0}},
                }});
            };

            REQUIRE(environment->set("geo/A/other", target(1.0)) == Result::SUCCESS);
            REQUIRE(environment->set("geo/B/first", target(2.0)) == Result::SUCCESS);
            REQUIRE(environment->set("geo/Bx/near", target(3.0)) == Result::SUCCESS);
            REQUIRE(scheduler->presentCapture() == Result::SUCCESS);
            REQUIRE(sources.size() == 1);
            REQUIRE(sources.at("geo/B/first").targets.size() == 1);
            REQUIRE(sources.at("geo/B/first").targets[0].target.latitude == 2.0f);

            REQUIRE(environment->set("geo/B/first", target(4.0)) == Result::SUCCESS);
            REQUIRE(environment->set("geo/B/second", target(5.0)) == Result::SUCCESS);
            REQUIRE(scheduler->presentCapture() == Result::SUCCESS);
            REQUIRE(sources.size() == 2);
            REQUIRE(sources.at("geo/B/first").targets[0].target.latitude == 4.0f);
            REQUIRE(sources.at("geo/B/second").targets[0].target.latitude == 5.0f);

            REQUIRE(environment->clear("geo/B/first") == Result::SUCCESS);
            REQUIRE(scheduler->presentCapture() == Result::SUCCESS);
            REQUIRE(sources.size() == 1);
            REQUIRE(sources.contains("geo/B/second"));

            Parser::Map shapes{
                {"kind", std::string("annotations")},
                {"markers", Parser::Map{{"latitude", 50.0}, {"longitude", 20.0}}},
            };
            REQUIRE(environment->set("geo/B/second", shapes) == Result::SUCCESS);
            REQUIRE(scheduler->presentCapture() == Result::SUCCESS);
            const auto& source = sources.at("geo/B/second");
            CHECK(source.targets.empty());
            REQUIRE(source.entries.size() == 1);
            CHECK(source.entries.front().kind == Annotations::Kind::Marker);
            shapes["grid"] = Parser::Sequence{std::vector<F32>{0, 1}, std::vector<F32>{2, 3}};
            shapes["bounds"] = Parser::Map{{"north", 3.0}, {"south", 1.0}, {"west", 1.0}, {"east", 3.0}};
            shapes["contours"] = Parser::Map{{"levels", std::vector<F32>{1.5f}}};
            REQUIRE(environment->set("geo/B/second", shapes) == Result::SUCCESS);
            REQUIRE(scheduler->presentCapture() == Result::SUCCESS);
            REQUIRE(source.field);
            CHECK(source.entries.empty());
            const auto snapshot = source.field;
            REQUIRE(scheduler->presentCapture() == Result::SUCCESS);
            CHECK(source.field == snapshot);
            REQUIRE(environment->set("geo/B/second", target(6.0)) == Result::SUCCESS);
            REQUIRE(scheduler->presentCapture() == Result::SUCCESS);
            CHECK_FALSE(source.field);
            CHECK(snapshot->pixels.size() == 4);

            REQUIRE(module->destroy() == Result::SUCCESS);
            REQUIRE(sources.empty());
        }
    }
}

TEST_CASE("Map startup fit waits for positions and frames the collected aircraft only once",
          "[modules][map][render][fit]") {
    Modules::MapAutoFit autoFit;
    Render::Components::MapContext context;
    REQUIRE_FALSE(autoFit.update({}, context, {}, 0).has_value());
    std::vector<Modules::MapTarget> aircraft = {{.latitude = 37, .longitude = -124}};
    constexpr U64 start = 10000;
    constexpr U64 delay = Modules::MapAutoFit::CollectionMilliseconds;
    REQUIRE_FALSE(autoFit.update(aircraft, context, {}, start).has_value());
    aircraft.push_back({.latitude = 39, .longitude = -120});
    const std::array<MouseEvent, 2> passiveEvents = {{
        {.type = MouseEventType::Move, .position = {0.5f, 0.5f}},
        {.type = MouseEventType::Click, .button = MouseButton::Right, .position = {0.5f, 0.5f}},
    }};
    REQUIRE_FALSE(autoFit.update(aircraft, context, passiveEvents, start + delay - 1).has_value());
    const auto fitted = autoFit.update(aircraft, context, {}, start + delay);
    REQUIRE(fitted.has_value());
    REQUIRE(fitted->centerLon == Catch::Approx(-122));
    REQUIRE(fitted->centerLat == Catch::Approx(38));
    REQUIRE(fitted->zoom > 0);
    REQUIRE(fitted->zoom <= 5);
    REQUIRE(context.update(*fitted) == Result::SUCCESS);
    for (const auto& ac : aircraft) {
        F32 x, y;
        REQUIRE(context.projectLonLat(ac.longitude, ac.latitude, x, y));
        REQUIRE(std::abs(x) <= 0.8001f);
        REQUIRE(std::abs(y) <= 0.8001f);
    }
    aircraft.push_back({.latitude = 0, .longitude = 0});
    REQUIRE_FALSE(autoFit.update(aircraft, context, {}, start + 2 * delay).has_value());
    // The policy survives a recreated map and a new stream of fixes.
    Render::Components::MapContext recreated;
    REQUIRE(recreated.update(*fitted) == Result::SUCCESS);
    REQUIRE_FALSE(autoFit.update({}, recreated, {}, start + 3 * delay).has_value());
    REQUIRE_FALSE(autoFit.update(aircraft, recreated, {}, start + 4 * delay).has_value());
    REQUIRE(recreated.view == *fitted);
}

TEST_CASE("Map startup fit ignores expired and invalid positions and restarts an empty collection",
          "[modules][map][render][fit]") {
    Modules::MapAutoFit autoFit;
    Render::Components::MapContext context;
    const F32 nan = std::numeric_limits<F32>::quiet_NaN();
    std::vector<Modules::MapTarget> aircraft = {
        {.latitude = 0, .longitude = 0, .positionAgeSeconds = 121},
        {.latitude = nan, .longitude = 0}, {.latitude = 91, .longitude = 0},
        {.latitude = 0, .longitude = nan}, {.positionAgeSeconds = nan},
    };
    constexpr U64 delay = Modules::MapAutoFit::CollectionMilliseconds;
    REQUIRE_FALSE(autoFit.update(aircraft, context, {}, 0).has_value());
    REQUIRE_FALSE(autoFit.update(aircraft, context, {}, delay).has_value());
    aircraft.push_back({.latitude = 38, .longitude = -122, .positionAgeSeconds = 0});
    REQUIRE_FALSE(autoFit.update(aircraft, context, {}, 2 * delay).has_value());
    REQUIRE_FALSE(autoFit.update({}, context, {}, 3 * delay).has_value());
    REQUIRE_FALSE(autoFit.update(aircraft, context, {}, 4 * delay).has_value());
    const auto fitted = autoFit.update(aircraft, context, {}, 5 * delay);
    REQUIRE(fitted.has_value());
    REQUIRE(fitted->centerLon == Catch::Approx(-122));
    REQUIRE(fitted->centerLat == Catch::Approx(38));
    REQUIRE(fitted->zoom == 5);
}

TEST_CASE("Map startup fit yields to map navigation before or during collection",
          "[modules][map][render][fit]") {
    const std::array<Modules::MapTarget, 1> aircraft{{{.latitude = 38, .longitude = -122}}};
    const std::array<MouseEvent, 2> interactions = {{
        {.type = MouseEventType::Click, .button = MouseButton::Left, .position = {0.5f, 0.5f}},
        {.type = MouseEventType::Scroll, .position = {0.5f, 0.5f}, .scroll = {0, 1}},
    }};
    constexpr U64 delay = Modules::MapAutoFit::CollectionMilliseconds;
    for (const auto& event : interactions) {
        for (const bool collecting : {false, true}) {
            Modules::MapAutoFit autoFit;
            Render::Components::MapContext context;
            if (collecting) REQUIRE_FALSE(autoFit.update(aircraft, context, {}, 0).has_value());
            REQUIRE_FALSE(autoFit.update({}, context, {&event, 1}, delay).has_value());
            REQUIRE_FALSE(autoFit.update(aircraft, context, {}, 2 * delay).has_value());
            REQUIRE_FALSE(autoFit.update(aircraft, context, {}, 3 * delay).has_value());
        }
    }
}

TEST_CASE("Map radar history uses bounded geographic fixes across the antimeridian",
          "[modules][map][render]") {
    Modules::MapTarget ac;
    ac.longitude = -170;
    ac.track = {{0, 170}, {0, -176}, {0, -173}, {0, -170}};
    Render::Components::MapContext context;
    auto view = context.view;
    view.centerLon = 180;
    view.zoom = 2;
    REQUIRE(context.update(view) == Result::SUCCESS);
    auto dots = Modules::MapHistoryDots(ac, context);
    REQUIRE(dots.size() == 3);
    F32 x, y;
    REQUIRE(context.projectLonLat(-173, 0, x, y));
    REQUIRE(dots[0].x == x);
    REQUIRE(dots[0].y == y);
    const auto pixel = context.pixelSize();
    for (U64 i = 1; i < dots.size(); ++i) {
        REQUIRE(std::hypot((dots[i].x - dots[i - 1].x) / pixel.x,
                           (dots[i].y - dots[i - 1].y) / pixel.y) >= 7 * Modules::MapTrackingScale);
    }
    ac.track.clear();
    REQUIRE(Modules::MapHistoryDots(ac, context).empty());
    for (int i = 0; i < 50; ++i) ac.track.emplace_back(0, -180 + i * 0.2);
    dots = Modules::MapHistoryDots(ac, context);
    REQUIRE_FALSE(dots.empty());
    REQUIRE(dots.size() <= 6);
    ac.positionAgeSeconds = 121;
    REQUIRE(Modules::MapHistoryDots(ac, context).empty());
}

TEST_CASE("Map radar projection uses current camera and hides back-side aircraft",
          "[modules][map][render]") {
    Render::Components::MapContext context;
    const std::vector<Modules::MapTarget> aircraft = {
        {.key = 1, .longitude = 180}, {.key = 2, .longitude = 0},
    };
    auto targets = Modules::MapVisibleTargets(aircraft, context);
    REQUIRE(targets.size() == 1);
    REQUIRE(aircraft[targets[0].index].key == 2);
    auto view = context.view;
    view.centerLon = 180;
    REQUIRE(context.update(view) == Result::SUCCESS);
    targets = Modules::MapVisibleTargets(aircraft, context);
    REQUIRE(targets.size() == 1);
    REQUIRE(aircraft[targets[0].index].key == 1);
    REQUIRE(Modules::MapVisibleTargets({}, context).empty());
}

TEST_CASE("Map radar headings align with geographic motion through the globe camera",
          "[modules][map][render][heading]") {
    struct ViewCase {
        Extent2D<F32> center;
        Extent2D<F32> position;
        F32 zoom;
    };
    const std::array<ViewCase, 5> views = {{
        {{0, 60}, {60, 60}, 0},
        {{0, -60}, {-60, -60}, 0},
        {{170, 60}, {-179, 65}, 0},
        {{179, 85}, {-179, 85}, 2},
        {{-122, 38}, {-122, 38}, Render::Components::MapContext::MaxZoom},
    }};
    for (const auto& viewCase : views) {
        for (const auto size : {Extent2D<F32>{800, 600}, Extent2D<F32>{600, 800}}) {
            for (const F32 scale : {1.0f, 2.0f}) {
                Render::Components::MapContext context;
                auto view = context.view;
                view.centerLon = viewCase.center.x;
                view.centerLat = viewCase.center.y;
                view.zoom = viewCase.zoom;
                view.viewportWidth = size.x;
                view.viewportHeight = size.y;
                view.aspectRatio = size.x / size.y;
                view.surfaceScale = scale;
                REQUIRE(context.update(view) == Result::SUCCESS);

                Modules::MapTarget ac;
                ac.longitude = viewCase.position.x;
                ac.latitude = viewCase.position.y;
                ac.hasVelocity = true;
                for (const F32 heading : {0.0f, 45.0f, 90.0f, 180.0f, 270.0f}) {
                    CAPTURE(viewCase.center, viewCase.position, viewCase.zoom, size, scale, heading);
                    ac.heading = heading;
                    const auto targets = Modules::MapVisibleTargets({&ac, 1}, context);
                    REQUIRE(targets.size() == 1);
                    REQUIRE(targets.front().heading.has_value());

                    // Independent oracle: project nearby geographic fixes on a
                    // great-circle course, instead of differentiating the camera.
                    const F64 lon = ac.longitude * JST_PI / 180.0;
                    const F64 lat = ac.latitude * JST_PI / 180.0;
                    const F64 bearing = heading * JST_PI / 180.0;
                    auto projectFix = [&](F64 distance) {
                        const F64 nextLat = std::asin(std::sin(lat) * std::cos(distance) +
                            std::cos(lat) * std::sin(distance) * std::cos(bearing));
                        const F64 nextLon = lon + std::atan2(
                            std::sin(bearing) * std::sin(distance) * std::cos(lat),
                            std::cos(distance) - std::sin(lat) * std::sin(nextLat));
                        Extent2D<F32> ndc;
                        REQUIRE(context.projectLonLat(
                            static_cast<F32>(nextLon * 180.0 / JST_PI),
                            static_cast<F32>(nextLat * 180.0 / JST_PI), ndc.x, ndc.y));
                        return ndc;
                    };
                    const auto before = projectFix(-1e-4);
                    const auto after = projectFix(1e-4);
                    const auto pixel = context.pixelSize();
                    const F32 x = (after.x - before.x) / pixel.x;
                    const F32 y = (after.y - before.y) / pixel.y;
                    const F32 length = std::hypot(x, y);
                    REQUIRE(length > 0);
                    const F32 projected = *targets.front().heading;
                    REQUIRE(std::sin(projected) == Catch::Approx(x / length).margin(0.003f));
                    REQUIRE(std::cos(projected) == Catch::Approx(y / length).margin(0.003f));
                }
            }
        }
    }
}

TEST_CASE("Map radar targets have no directional heading without valid velocity",
          "[modules][map][render][heading]") {
    Render::Components::MapContext context;
    Modules::MapTarget ac;
    auto targets = Modules::MapVisibleTargets({&ac, 1}, context);
    REQUIRE(targets.size() == 1);
    REQUIRE_FALSE(targets.front().heading.has_value());

    ac.hasVelocity = true;
    for (const F32 heading : {std::numeric_limits<F32>::quiet_NaN(),
                              std::numeric_limits<F32>::infinity()}) {
        ac.heading = heading;
        targets = Modules::MapVisibleTargets({&ac, 1}, context);
        REQUIRE(targets.size() == 1);
        REQUIRE_FALSE(targets.front().heading.has_value());
    }
}

TEST_CASE("Map radar data blocks distinguish reported and unavailable fields", "[modules][map][render]") {
    Modules::MapTarget ac;
    ac.key = 0xABC123;
    ac.id = "abc123";
    ac.category = Modules::MapCategory::Aircraft;
    ac.label = "ual123";
    ac.altitude = 8000;
    ac.speed = 240;
    ac.positionAgeSeconds = 0;
    REQUIRE(Modules::FormatMapDataBlock(ac) == "UAL123\n--- --");
    ac.hasAltitude = ac.hasVelocity = true;
    REQUIRE(Modules::FormatMapDataBlock(ac) == "UAL123\n080 24");
    ac.altitude = 0;
    ac.speed = 0;
    REQUIRE(Modules::FormatMapDataBlock(ac) == "UAL123\n000 00");
    ac.altitude = std::numeric_limits<F32>::quiet_NaN();
    ac.speed = std::numeric_limits<F32>::infinity();
    REQUIRE(Modules::FormatMapDataBlock(ac) == "UAL123\n--- --");
    ac.positionAgeSeconds = 15;
    REQUIRE(Modules::FormatMapDataBlock(ac).find("STALE 15s") != std::string::npos);
    REQUIRE(Modules::MapTargetVisible(ac));
    ac.positionAgeSeconds = 121;
    REQUIRE_FALSE(Modules::MapTargetVisible(ac));
    ac.positionAgeSeconds.reset();
    ac.label.clear();
    REQUIRE(Modules::FormatMapDataBlock(ac) == "ICAO ABC123\n--- --\nAGE ?");
    ac.label = "AB\n123";
    REQUIRE(Modules::FormatMapDataBlock(ac) == "ICAO ABC123\n--- --\nAGE ?");
}

TEST_CASE("Map data blocks follow the target category", "[modules][map][render]") {
    Modules::MapTarget target;
    target.id = "366123456";
    target.category = Modules::MapCategory::Ship;
    target.positionAgeSeconds = 0;
    REQUIRE(Modules::FormatMapDataBlock(target) == "MMSI 366123456\n-- KT");
    target.label = "Golden Gate-1";
    target.speed = 12.34f;
    target.hasVelocity = true;
    REQUIRE(Modules::FormatMapDataBlock(target) == "GOLDEN GATE-1\n12.3 KT");
    target.label = "A very long vessel name";
    REQUIRE(Modules::FormatMapDataBlock(target) == "MMSI 366123456\n12.3 KT");
    target.id = "FERRY-01";
    REQUIRE(Modules::FormatMapDataBlock(target) == "FERRY-01\n12.3 KT");

    target = {.id = "W1-SONDE", .category = Modules::MapCategory::Balloon, .positionAgeSeconds = 20};
    REQUIRE(Modules::FormatMapDataBlock(target) == "W1-SONDE\n--- FT\nSTALE 20s");
    target.altitude = 82000;
    target.hasAltitude = true;
    REQUIRE(Modules::FormatMapDataBlock(target) == "W1-SONDE\n82000 FT\nSTALE 20s");

    target.altitude = 105000;
    REQUIRE(Modules::FormatMapDataBlock(target) == "W1-SONDE\n105000 FT\nSTALE 20s");
    target.altitude = 3e38f;
    REQUIRE(Modules::FormatMapDataBlock(target) == "W1-SONDE\n--- FT\nSTALE 20s");

    target = {.label = "Mt Diablo", .category = Modules::MapCategory::Station, .positionAgeSeconds = 1};
    REQUIRE(Modules::FormatMapDataBlock(target) == "MT DIABLO");
    target = {.id = "wx_station_1", .category = Modules::MapCategory::Station, .positionAgeSeconds = 1};
    REQUIRE(Modules::FormatMapDataBlock(target) == "WX_STATION_1");

    target = {.label = "KJ6ABC-9", .category = Modules::MapCategory::Vehicle, .positionAgeSeconds = 1};
    REQUIRE(Modules::FormatMapDataBlock(target) == "KJ6ABC-9");
    target.speed = 54.6f;
    target.hasVelocity = true;
    REQUIRE(Modules::FormatMapDataBlock(target) == "KJ6ABC-9\n55 KT");

    target = {.category = Modules::MapCategory::Generic, .positionAgeSeconds = 1};
    REQUIRE(Modules::FormatMapDataBlock(target) == "TARGET");
    target = {.id = "SAT-1", .category = Modules::MapCategory::Generic, .speed = 14000.0f, .hasVelocity = true,
              .positionAgeSeconds = 1};
    REQUIRE(Modules::FormatMapDataBlock(target) == "SAT-1\n14000 KT");
    target.speed = 3e38f;
    REQUIRE(Modules::FormatMapDataBlock(target) == "SAT-1");

    target = {.id = "ABC123", .label = "UAL-12", .category = Modules::MapCategory::Aircraft,
              .positionAgeSeconds = 1};
    REQUIRE(Modules::FormatMapDataBlock(target) == "ICAO ABC123\n--- --");
    target.id = "12345";
    REQUIRE(Modules::FormatMapDataBlock(target) == "ICAO 012345\n--- --");
    target.id = "N523SP";
    REQUIRE(Modules::FormatMapDataBlock(target) == "N523SP\n--- --");
    target.id = "0123456";
    REQUIRE(Modules::FormatMapDataBlock(target) == "0123456\n--- --");
    target.id = "G-ABCD";
    target.label = "TOO LONG CALLSIGN";
    REQUIRE(Modules::FormatMapDataBlock(target) == "G-ABCD\n--- --");
}

TEST_CASE("Map formats distances and receiver labels", "[modules][map][render]") {
    CHECK(Modules::FormatMapDistance(50000.0f) == "50 KM");
    CHECK(Modules::FormatMapDistance(500.0f) == "500 M");
    CHECK(Modules::FormatMapDistance(1100.0f) == "1.1 KM");
    CHECK(Modules::FormatMapDistance(1400.0f) == "1.4 KM");
    CHECK(Modules::FormatMapDistance(55560.0f) == "55.6 KM");
    CHECK(Modules::FormatMapLabel("Class b") == "CLASS B");
    CHECK(Modules::FormatMapLabel("RX\nSECOND").empty());
    CHECK(Modules::FormatMapLabel(std::string(21, 'A')).empty());
}

TEST_CASE("Map old or hidden records cannot crowd live targets out of the display", "[modules][map][render]") {
    std::vector<Modules::MapTarget> aircraft(Modules::MapState::MaxTargets + 1);
    for (auto& ac : aircraft) ac.positionAgeSeconds = 121;
    aircraft.back().positionAgeSeconds = 0;
    Render::Components::MapContext context;
    const auto targets = Modules::MapVisibleTargets(aircraft, context);
    REQUIRE(targets.size() == 1);
    REQUIRE(targets[0].index == Modules::MapState::MaxTargets);
    for (auto& ac : aircraft) ac.positionAgeSeconds = 0;
    REQUIRE(Modules::MapVisibleTargets(aircraft, context).size() == Modules::MapState::MaxTargets);
}

// Opt-in because it creates a real graphics window. Run with the [.gpu] filter
// on a desktop with Metal/Vulkan support; ordinary CI remains display-free.
TEST_CASE("Map layered surface presents, resizes, clears and recreates",
          "[.gpu][modules][map][render]") {
#if defined(JETSTREAM_VIEWPORT_GLFW_AVAILABLE) && \
    (defined(JETSTREAM_RENDER_METAL_AVAILABLE) || defined(JETSTREAM_RENDER_VULKAN_AVAILABLE))
    struct Guard {
        std::shared_ptr<Instance> instance = std::make_shared<Instance>();
        std::shared_ptr<Module> module;
        bool created = false;
        bool started = false;
        ~Guard() {
            try {
                if (module && module->state() == Module::State::CREATED) module->destroy();
                if (started) instance->stop();
                if (created) instance->destroy();
            } catch (...) {}
        }
    } guard;
    Platform::IgnoreBrokenPipe();
    REQUIRE(guard.instance->create({.size = {800, 600}}) == Result::SUCCESS);
    guard.created = true;
    std::shared_ptr<Render::Window> window;
    REQUIRE(guard.instance->renderGet(window) == Result::SUCCESS);
    REQUIRE(Registry::BuildModule("map", DeviceType::CPU, RuntimeType::NATIVE,
                                   "generic", guard.module) == Result::SUCCESS);
    REQUIRE(guard.module->create("test", Modules::Map{}, {}, window) == Result::SUCCESS);
    const auto scheduler = guard.module->context()->scheduler();
    REQUIRE(scheduler->presentInitialize() == Result::SUCCESS);
    auto* mapImpl = guard.module->getImpl<Modules::MapImpl>();
    REQUIRE(mapImpl != nullptr);
    auto& map = mapImpl->*MapImplAccess::mapMember();
    auto& state = mapImpl->*MapImplAccess::mapStateMember();
    auto& sources = mapImpl->*MapImplAccess::sourcesMember();
    {
        Render::Surface::Config composition;
        REQUIRE(map->surface(composition) == Result::SUCCESS);
        const Render::Buffer* solidDash = nullptr;
        const Render::Buffer* markerQuad = nullptr;
        std::set<const Render::Buffer*> dashedBuffers;
        std::set<const Render::Buffer*> tileRanges;
        U64 solidCategories = 0;
        U64 markersAndStars = 0;
        U64 cityLights = 0;
        for (const auto& program : composition.programs) {
            const auto& config = program->getConfig();
            for (const auto& draw : config.draws) {
                const auto& vertex = draw->getConfig().buffer->getConfig();
                if (vertex.instances.size() == 2 &&
                    vertex.instances[0].second == 4 && vertex.instances[1].second == 2) {
                    REQUIRE(config.buffers.front().first->byteSize() == sizeof(Render::Components::MapContext::GpuUniforms));
                    const auto* camera = static_cast<const Render::Components::MapContext::GpuUniforms*>(
                        config.buffers.front().first->getConfig().buffer);
                    const auto& ranges = vertex.instances[1].first;
                    REQUIRE(ranges->size() >= vertex.instances[0].first->size() / 2);
                    if (config.shaders == ShadersPackage.at("tileroad")) {
                        tileRanges.insert(ranges.get());
                    } else if (camera->lineStyle > 0.5f) {
                        dashedBuffers.insert(ranges.get());
                    } else {
                        if (!solidDash) {
                            solidDash = ranges.get();
                        }
                        REQUIRE(ranges.get() == solidDash);
                        ++solidCategories;
                    }
                }
                if (!vertex.indices && vertex.vertices.size() == 1 &&
                    vertex.vertices[0].second == 2 && vertex.instances.size() == 1 &&
                    vertex.instances[0].second == 4) {
                    const auto* quad = vertex.vertices[0].first.get();
                    if (!markerQuad) {
                        markerQuad = quad;
                    }
                    REQUIRE(quad == markerQuad);
                    if (config.shaders == ShadersPackage.at("citylight")) {
                        ++cityLights;
                    } else {
                        ++markersAndStars;
                    }
                }
            }
        }
        REQUIRE(solidCategories > 1);
        REQUIRE(dashedBuffers.size() == 2); // Tropics and polar circles only.
        REQUIRE_FALSE(dashedBuffers.contains(solidDash));
        REQUIRE(tileRanges.size() == Render::Components::GeoMapTiles::LineCount);
        REQUIRE_FALSE(tileRanges.contains(solidDash));
        for (const auto* dashed : dashedBuffers) {
            CHECK_FALSE(tileRanges.contains(dashed));
        }
        REQUIRE(markersAndStars == 5);
        REQUIRE(cityLights == 1);
    }
    // No compute runs in this fixture; mutation is synchronized with present.
    auto& published = sources["geo/A/test"].targets;
    published.push_back({
        .target = {
            .key = 0xABC123, .id = "ABC123", .label = "POC123",
            .category = Modules::MapCategory::Aircraft, .latitude = 38, .longitude = -122,
            .heading = 45, .altitude = 32000, .speed = 240,
            .hasAltitude = true, .hasVelocity = true,
            .track = {{37.7, -122.5}, {37.9, -122.3}, {38, -122}},
        },
        .updated = static_cast<U64>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count()),
    });
    // Prime the collection clock without sleeping; present() must apply the
    // fitted view from the published targets after processing the resize.
    const Modules::MapTarget startup{.latitude = 38, .longitude = -122};
    auto& autoFit = mapImpl->*MapImplAccess::mapAutoFitMember();
    const U64 start = static_cast<U64>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
    REQUIRE_FALSE(autoFit.update({&startup, 1}, map->getContext(), {},
        start - Modules::MapAutoFit::CollectionMilliseconds).has_value());
    guard.module->surface()->pushSurfaceEvent({SurfaceEventType::Resize, {800, 600}, 1});
    guard.module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Move,
                                                       .position = {0.5f, 0.5f}});
    REQUIRE(guard.instance->start() == Result::SUCCESS);
    guard.started = true;
    auto frame = [&] {
        REQUIRE(guard.instance->poll(false) == Result::SUCCESS);
        REQUIRE(guard.instance->present([&] { return PresentFrame(*scheduler); }) == Result::SUCCESS);
        REQUIRE(window->synchronize() == Result::SUCCESS);
    };
    frame();
    REQUIRE(map->getUniforms().centerLon == Catch::Approx(-122));
    REQUIRE(map->getUniforms().centerLat == Catch::Approx(38));
    REQUIRE(map->getUniforms().zoom == 5);
    const auto initialFit = map->getUniforms();
    published.push_back({.target = {.key = 0xDEF456, .latitude = -38, .longitude = 58}});
    frame();
    REQUIRE(map->getUniforms() == initialFit);
    REQUIRE(state->targets.size() == 2);
    sources["geo/A/receiver"].observer = Modules::MapObserver{
        .label = "RX", .latitude = 38, .longitude = -122, .accuracy = 500, .rings = {25000, 50000}};
    sources["geo/A/zones"].circles = {{.label = "ZONE", .latitude = 38, .longitude = -122, .radius = 10000}};
    frame();
    REQUIRE(state->observers.size() == 1);
    REQUIRE(state->circles.size() == 1);
    const auto targets = Modules::MapVisibleTargets(state->targets, map->getContext());
    REQUIRE(targets.size() == 1);
    REQUIRE(state->targets[targets[0].index].key == 0xABC123);
    const auto manifests = guard.module->surface()->manifests();
    REQUIRE(manifests.size() == 1);
    REQUIRE(manifests[0].surface->raw() != 0);
    REQUIRE(manifests[0].size.x == 800);
    REQUIRE(manifests[0].size.y == 600);

    // Aircraft are passive overlays: a drag starting on a target navigates the map.
    const auto beforeDrag = map->getUniforms();
    guard.module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Click,
        .button = MouseButton::Left, .position = {0.5f, 0.5f}});
    guard.module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Move,
        .position = {0.6f, 0.5f}});
    guard.module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Release,
        .button = MouseButton::Left, .position = {0.6f, 0.5f}});
    frame();
    REQUIRE(map->getUniforms().centerLon != beforeDrag.centerLon);
    const auto beforeRightClick = map->getUniforms();
    guard.module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Click,
        .button = MouseButton::Right, .position = {0.5f, 0.5f}});
    guard.module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Release,
        .button = MouseButton::Right, .position = {0.5f, 0.5f}});
    frame();
    REQUIRE(map->getUniforms() == beforeRightClick);

    sources.clear();
    guard.module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Leave});
    guard.module->surface()->pushSurfaceEvent({SurfaceEventType::Resize, {600, 800}, 2});
    frame();
    REQUIRE(state->targets.empty());
    REQUIRE_FALSE(map->getContext().cursor.has_value());
    REQUIRE(map->getUniforms().surfaceScale == 2);
    REQUIRE(guard.module->surface()->manifests()[0].size.x == 600);
    REQUIRE(guard.module->surface()->manifests()[0].size.y == 800);
    const auto savedView = map->getUniforms();
    REQUIRE(guard.module->destroy() == Result::SUCCESS);
    REQUIRE(guard.module->create("test", Modules::Map{}, {}, window) == Result::SUCCESS);
    REQUIRE(scheduler->presentInitialize() == Result::SUCCESS);
    REQUIRE(map->getUniforms() == savedView);
    REQUIRE_FALSE(autoFit.update({&startup, 1}, map->getContext(), {}, start + 10000).has_value());
    REQUIRE_FALSE(autoFit.update({&startup, 1}, map->getContext(), {}, start + 20000).has_value());
    frame();
#else
    SKIP("Requires a desktop Metal or Vulkan renderer.");
#endif
}

TEST_CASE("Map clips geographic arcs without drawing a chord across a zoomed view",
          "[modules][map][annotations]") {
    Render::Components::MapContext context;
    auto view = context.view;
    view.zoom = Render::Components::MapContext::MaxZoom;
    view.centerLon = 0.0013;
    REQUIRE(context.update(view) == Result::SUCCESS);

    Annotations::Entry meridian;
    meridian.kind = Annotations::Kind::Polyline;
    meridian.points = {{0, -1}, {0, 1}};
    const auto projected = Modules::MapAnnotationGeometry({meridian}, context);
    const auto& points = projected.front().points;
    REQUIRE(points.size() > 2);
    U64 crossing = 0;
    for (U64 i = 1; i < points.size(); ++i) {
        Annotations::Screen a, b;
        if (context.projectSegment(points[i - 1], points[i], a, b) &&
            std::min(a.y, b.y) <= 1 && std::max(a.y, b.y) >= -1) {
            ++crossing;
            CHECK(std::max(a.x, b.x) < -1);
        }
    }
    CHECK(crossing > 0);

    view.centerLon = 180;
    REQUIRE(context.update(view) == Result::SUCCESS);
    meridian.points = {{179, 0}, {-179, 0}};
    const auto wrapped = Modules::MapAnnotationGeometry({meridian}, context);
    const auto& arc = wrapped.front().points;
    REQUIRE(arc.size() > 2);
    CHECK(std::abs(arc[arc.size() / 2].x) == Catch::Approx(180));
}

TEST_CASE("Map reads a rectangular grid and projects its pixel edges across the date line",
          "[modules][map][annotations]") {
    Parser::Map bounds{{"north", 20.0}, {"south", -10.0}, {"west", 170.0}, {"east", -170.0}};
    Parser::Map data{
        {"kind", std::string("annotations")},
        {"bounds", bounds},
        {"grid", Parser::Sequence{std::vector<F32>{1, 2, 3}, std::vector<F64>{4, 5, 6}}},
        {"contours", Parser::Map{{"levels", std::vector<F64>{2.5, 4.5}}}},
        {"circles", Parser::Map{{"x", 1.5}, {"y", 1.0}, {"radius", 0.25}}},
    };
    auto field = Modules::MapImpl::ParseField(data);
    REQUIRE(field);
    CHECK(field->size == Extent2D<U64>{3, 2});
    CHECK(field->pixels == std::vector<F32>{1, 2, 3, 4, 5, 6});
    CHECK(field->contours.levels == std::vector<F32>{2.5f, 4.5f});
    REQUIRE(field->entries.size() == 1);
    const auto& circle = field->entries.front();
    CHECK(field->bounds.position({circle.x / field->size.x, circle.y / field->size.y}) ==
          Annotations::Point{180, 5});
    CHECK(field->bounds.position({0, 0}) == Annotations::Point{170, 20});
    CHECK(field->bounds.position({1, 1}) == Annotations::Point{190, -10});

    SECTION("Grid paths follow the unwrapped longitude interval through the visible hemisphere") {
        Render::Components::MapContext context;
        Modules::MapField grid;
        grid.size = {2, 2};
        auto& line = grid.entries.emplace_back();
        line.kind = Annotations::Kind::Polyline;
        line.points = {{0, 1}, {2, 1}};
        for (const auto width : {200.0, 360.0}) {
            grid.bounds = {-width / 2, 10, width, 20};
            const auto projected = Modules::MapAnnotationGeometry(grid.entries, context, &grid);
            REQUIRE(projected.size() == 1);
            const auto& points = projected.front().points;
            REQUIRE(points.size() > 2);
            CHECK(points.front() == Annotations::Point{-width / 2, 0});
            CHECK(points.back() == Annotations::Point{width / 2, 0});
            CHECK(points[points.size() / 2] == Annotations::Point{0, 0});
            CHECK(points.size() <= Modules::MapField::MaxSegments + 1);
        }
        grid.bounds = field->bounds;
        const auto projected = Modules::MapAnnotationGeometry(grid.entries, context, &grid);
        const auto& points = projected.front().points;
        CHECK(points.front() == Annotations::Point{170, 5});
        CHECK(points.back() == Annotations::Point{190, 5});
        CHECK(points[points.size() / 2] == Annotations::Point{180, 5});
        // At maximum zoom the original endpoints are both above the screen.
        grid.bounds = {-1, 61, 2, 2};
        auto view = context.view;
        view.centerLat = 60;
        view.zoom = Render::Components::MapContext::MaxZoom;
        REQUIRE(context.update(view) == Result::SUCCESS);
        const auto local = Modules::MapAnnotationGeometry(grid.entries, context, &grid);
        const auto& detail = local.front().points;
        REQUIRE(detail.size() > 2);
        CHECK(detail.size() <= Modules::MapField::MaxSegments + 1);
        const auto center = detail[detail.size() / 2];
        F32 x, y;
        REQUIRE(context.projectLonLat(center.x, center.y, x, y));
        CHECK(std::abs(x) < 1e-5f);
        CHECK(std::abs(y) < 1e-5f);
        // The top edge still crosses the center when sharing a tessellation
        // budget with the rest of a full-width polygon.
        grid.bounds = {-180, 80, 360, 40};
        line.kind = Annotations::Kind::Polygon;
        line.points = {{0, 1}, {2, 1}, {2, 1.5}, {1, 1.5}, {0, 1.5}};
        const auto polygon = Modules::MapAnnotationGeometry(grid.entries, context, &grid);
        const auto& outline = polygon.front().points;
        CHECK(outline.size() <= Modules::MapField::MaxSegments);
        CHECK(std::ranges::any_of(outline, [&](const auto& point) {
            return context.projectLonLat(point.x, point.y, x, y) &&
                   std::abs(x) < 1e-5f && std::abs(y) < 1e-5f;
        }));
    }
    SECTION("Removing contours preserves the shapes") {
        data.erase("contours");
        const auto shapes = Modules::MapImpl::ParseField(data);
        REQUIRE(shapes);
        CHECK(shapes->entries.size() == 1);
        CHECK(shapes->contours.levels.empty());
    }
    SECTION("The initial view can fit a small grid across the date line") {
        Modules::MapAutoFit fit;
        Render::Components::MapContext context;
        Modules::MapField small;
        small.bounds = {179.99, 1.01, 0.02, 0.02};
        REQUIRE_FALSE(fit.update({}, context, {}, 0, &small));
        const auto view = fit.update({}, context, {}, Modules::MapAutoFit::CollectionMilliseconds, &small);
        REQUIRE(view);
        CHECK(std::abs(view->centerLon) == Catch::Approx(180.0).margin(0.001));
        CHECK(view->centerLat == Catch::Approx(1.0));
        CHECK(view->zoom > 5);
    }
    SECTION("A global grid preserves the regional view around one target") {
        Modules::MapAutoFit fit;
        Render::Components::MapContext context;
        Modules::MapField global;
        global.bounds = {-180, 90, 360, 180};
        const std::vector<Modules::MapTarget> targets = {{.latitude = 37, .longitude = -124}};
        REQUIRE_FALSE(fit.update(targets, context, {}, 0, &global));
        const auto view = fit.update(targets, context, {}, Modules::MapAutoFit::CollectionMilliseconds, &global);
        REQUIRE(view);
        CHECK(view->zoom <= 5);
    }
    SECTION("A target on the opposite hemisphere still gets a startup view") {
        Modules::MapAutoFit fit;
        Render::Components::MapContext context;
        Modules::MapField regional;
        regional.bounds = {-1, 1, 2, 2};
        const std::vector<Modules::MapTarget> targets = {{.latitude = 0, .longitude = 180}};
        REQUIRE_FALSE(fit.update(targets, context, {}, 0, &regional));
        const auto view = fit.update(targets, context, {}, Modules::MapAutoFit::CollectionMilliseconds, &regional);
        REQUIRE(view);
        CHECK(std::abs(view->centerLon) == Catch::Approx(180));
        CHECK(view->zoom <= 5);
        CHECK_FALSE(fit.active());
    }
    SECTION("Grid samples must be finite when stored as F32") {
        for (const F64 sample : {std::numeric_limits<F64>::quiet_NaN(), std::numeric_limits<F64>::infinity(),
                                 std::numeric_limits<F64>::max()}) {
            data["grid"] = Parser::Sequence{std::vector<F64>{1, sample}};
            CHECK_FALSE(Modules::MapImpl::ParseField(data));
            data["grid"] = Parser::Sequence{Parser::Sequence{1.0, sample}};
            CHECK_FALSE(Modules::MapImpl::ParseField(data));
        }
    }
    SECTION("A grid cannot be ragged") {
        data["grid"] = Parser::Sequence{std::vector<F32>{1, 2}, std::vector<F32>{3}};
        CHECK_FALSE(Modules::MapImpl::ParseField(data));
    }
    SECTION("Missing bounds have no implicit location") {
        data.erase("bounds");
        CHECK_FALSE(Modules::MapImpl::ParseField(data));
    }
    SECTION("Bounds must span a valid region") {
        for (const auto& [name, value] : std::array<std::pair<std::string, F64>, 4>{{
                 {"north", -10}, {"south", -91}, {"west", -170}, {"east", 181},
             }}) {
            auto invalid = bounds;
            invalid[name] = value;
            data["bounds"] = invalid;
            CHECK_FALSE(Modules::MapImpl::ParseField(data));
        }
    }
}
