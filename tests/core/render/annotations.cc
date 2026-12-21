#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <numbers>

#include "jetstream/render/components/annotations.hh"

using namespace Jetstream;
using Render::Components::Annotations;

TEST_CASE("Annotation outlines rotate about the center in pixel coordinates",
          "[core][render][annotations]") {
    Annotations::Entry region;
    region.x = 10;
    region.y = 20;
    region.width = 6;
    region.height = 2;
    region.rotation = 90;
    const auto box = Annotations::Outline(region, Annotations::Space::Pixels);
    REQUIRE(box.size() == 5);
    CHECK(box.front().x == Catch::Approx(14.0));
    CHECK(box.front().y == Catch::Approx(18.0));
    CHECK(box.back() == box.front());

    region.kind = Annotations::Kind::Ellipse;
    const auto ellipse = Annotations::Outline(region, Annotations::Space::Pixels);
    REQUIRE(ellipse.size() == 129);
    CHECK(ellipse.front().x == Catch::Approx(11.0));
    CHECK(ellipse.front().y == Catch::Approx(20.0));
    CHECK(ellipse.front() == ellipse.back());
}

TEST_CASE("Annotation polygons close the last edge and polylines stay open",
          "[core][render][annotations]") {
    Annotations::Entry path;
    path.points = {{0, 1}, {2, 3}, {4, 5}};
    path.kind = Annotations::Kind::Polyline;
    CHECK(Annotations::Outline(path, Annotations::Space::Pixels) == path.points);
    path.kind = Annotations::Kind::Polygon;
    const auto polygon = Annotations::Outline(path, Annotations::Space::Pixels);
    REQUIRE(polygon.size() == 4);
    CHECK(polygon.front() == polygon.back());
}

TEST_CASE("Annotation circles need a positive radius", "[core][render][annotations]") {
    Annotations::Entry circle;
    circle.kind = Annotations::Kind::Circle;
    for (const auto space : {Annotations::Space::Pixels, Annotations::Space::Geographic}) {
        for (const auto diameter : {0.0, -2.0}) {
            circle.width = circle.height = diameter;
            CHECK(Annotations::Outline(circle, space).empty());
        }
    }
}

TEST_CASE("Geographic circles keep their radius across the date line", "[core][render][annotations]") {
    constexpr F64 radius = 150000.0;
    constexpr F64 earth = 6371008.8;
    for (const auto& [latitude, longitude] : {std::pair{37.8, -122.3}, std::pair{65.0, 179.5}}) {
        Annotations::Entry circle;
        circle.kind = Annotations::Kind::Circle;
        circle.x = longitude;
        circle.y = latitude;
        circle.width = circle.height = 2 * radius;
        const auto points = Annotations::Outline(circle, Annotations::Space::Geographic);
        REQUIRE(points.size() == 129);
        CHECK(points.front().y == Catch::Approx(latitude + radius / earth * 180.0 / std::numbers::pi));
        CHECK(points.front().x == Catch::Approx(longitude));
        CHECK(points.front() == points.back());
        for (const auto& [pointLongitude, pointLatitude] : points) {
            REQUIRE(std::abs(pointLongitude) <= 180.0);
            const F64 lat1 = latitude * std::numbers::pi / 180.0;
            const F64 lat2 = pointLatitude * std::numbers::pi / 180.0;
            const F64 dlat = lat2 - lat1;
            const F64 dlon = (pointLongitude - longitude) * std::numbers::pi / 180.0;
            const F64 a = std::sin(dlat / 2) * std::sin(dlat / 2) +
                          std::cos(lat1) * std::cos(lat2) * std::sin(dlon / 2) * std::sin(dlon / 2);
            REQUIRE(2 * earth * std::asin(std::sqrt(a)) == Catch::Approx(radius).epsilon(1e-6));
        }
    }
}

TEST_CASE("Geographic circles and ellipses wind around either pole", "[core][render][annotations]") {
    for (const F64 latitude : {-90.0, 90.0}) {
        for (const auto kind : {Annotations::Kind::Circle, Annotations::Kind::Ellipse}) {
            Annotations::Entry entry;
            entry.kind = kind;
            entry.y = latitude;
            entry.width = 1000000;
            entry.height = kind == Annotations::Kind::Circle ? entry.width : 500000;
            const auto points = Annotations::Outline(entry, Annotations::Space::Geographic);
            REQUIRE(points.size() == 129);
            F64 winding = 0;
            for (U64 i = 1; i < points.size(); ++i) {
                const auto angle = std::remainder(points[i].x - points[i - 1].x, 360.0);
                REQUIRE(std::abs(angle) < 6);
                winding += angle;
            }
            CHECK(std::abs(winding) == Catch::Approx(360.0));
            CHECK(std::abs(latitude - points[32].y) == Catch::Approx(500000.0 / 6371008.8 * 180 / std::numbers::pi));
        }
    }
}

TEST_CASE("Annotation labels avoid occupied labels and stay inside the viewport", "[core][render][annotations]") {
    const auto first = Annotations::PlaceLabel({150, 150}, {80, 36}, {300, 300}, {});
    REQUIRE(first.box.x == 150 + 30.0f);
    REQUIRE(first.box.y == 150 - 30.0f - 36);
    const std::array<Annotations::LabelBox, 1> occupied{first.box};
    const auto second = Annotations::PlaceLabel({150, 150}, {80, 36}, {300, 300}, occupied);
    REQUIRE(second.direction != first.direction);
    REQUIRE((second.box.y >= first.box.y + first.box.height ||
             second.box.x >= first.box.x + first.box.width ||
             second.box.y + second.box.height <= first.box.y ||
             second.box.x + second.box.width <= first.box.x));
    const auto stable = Annotations::PlaceLabel({150, 150}, {80, 36}, {300, 300}, {}, 5);
    REQUIRE(stable.direction == 5);
    for (const auto anchor : {Extent2D<F32>{0, 0}, Extent2D<F32>{300, 300}}) {
        const auto placement = Annotations::PlaceLabel(anchor, {80, 36}, {300, 300}, {});
        REQUIRE(placement.box.x >= 6);
        REQUIRE(placement.box.y >= 6);
        REQUIRE(placement.box.x + placement.box.width <= 294);
        REQUIRE(placement.box.y + placement.box.height <= 294);
    }
}
