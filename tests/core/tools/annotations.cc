#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <string>
#include <vector>

#include "jetstream/parser.hh"
#include "tools/annotations.hh"

using namespace Jetstream;
using Render::Components::Annotations;
using Kind = Annotations::Kind;
using Space = Annotations::Space;

namespace {

std::vector<Annotations::Entry> ParseBoxes(const std::any& value, U64& rejected) {
    std::vector<Annotations::Entry> entries;
    rejected = Value::ParseAnnotations(Kind::Box, value, Annotations::Space::Pixels, entries);

    return entries;
}

Parser::Map BoxEntry(const std::any& x,
                     const std::any& y,
                     const std::any& width,
                     const std::any& height) {
    Parser::Map entry;
    entry["x"] = x;
    entry["y"] = y;
    entry["width"] = width;
    entry["height"] = height;
    return entry;
}

}  // namespace

TEST_CASE("Annotation parsing accepts box attributes and skips malformed entries", "[core][tools][annotations][boxes]") {
    U64 rejected = 0;

    SECTION("Missing attribute and empty list draw nothing") {
        REQUIRE(ParseBoxes(std::any{}, rejected).empty());
        REQUIRE(rejected == 0);
        REQUIRE(ParseBoxes(Parser::Sequence{}, rejected).empty());
        REQUIRE(rejected == 0);
    }

    SECTION("Numbers of any width, labels, and colors") {
        auto first = BoxEntry(static_cast<U64>(10), static_cast<I64>(-4), 2.5,
                              static_cast<F32>(8.0f));
        first["label"] = std::string("pulse");
        first["color"] = std::vector<F64>{1.0, 0.5, 2.0};
        auto second = BoxEntry(0.0, 0.0, 1.0, 1.0);
        second["color"] = std::string("#FF000080");
        auto third = BoxEntry(1.0, 2.0, 3.0, 4.0);
        third["color"] = Parser::Sequence{static_cast<U64>(0), 1.0, static_cast<U64>(0), 0.25};

        const auto boxes = ParseBoxes(Parser::Sequence{first, second, third}, rejected);
        REQUIRE(rejected == 0);
        REQUIRE(boxes.size() == 3);
        REQUIRE(boxes[0].x == 10.0f);
        REQUIRE(boxes[0].y == -4.0f);
        REQUIRE(boxes[0].width == 2.5f);
        REQUIRE(boxes[0].height == 8.0f);
        REQUIRE(boxes[0].label == "pulse");
        REQUIRE(boxes[0].color == ColorRGBA<F32>{1.0f, 0.5f, 1.0f, 1.0f});
        REQUIRE(boxes[1].label.empty());
        REQUIRE(boxes[1].color.r == 1.0f);
        REQUIRE(boxes[1].color.g == 0.0f);
        REQUIRE(boxes[1].color.a == Catch::Approx(128.0f / 255.0f));
        REQUIRE(boxes[2].color == ColorRGBA<F32>{0.0f, 1.0f, 0.0f, 0.25f});
    }

    SECTION("A single map is one box") {
        const auto boxes = ParseBoxes(BoxEntry(1.0, 2.0, 3.0, 4.0), rejected);
        REQUIRE(rejected == 0);
        REQUIRE(boxes.size() == 1);
    }

    SECTION("Malformed entries are rejected") {
        auto missing = BoxEntry(1.0, 2.0, 3.0, 4.0);
        missing.erase("height");
        auto negative = BoxEntry(1.0, 2.0, -3.0, 4.0);
        auto nonFinite = BoxEntry(std::numeric_limits<F64>::quiet_NaN(), 2.0, 3.0, 4.0);
        auto text = BoxEntry(std::string("1"), 2.0, 3.0, 4.0);
        auto badColor = BoxEntry(1.0, 2.0, 3.0, 4.0);
        badColor["color"] = std::vector<F64>{1.0, 0.0};
        auto badLabel = BoxEntry(1.0, 2.0, 3.0, 4.0);
        badLabel["label"] = 3.0;

        const auto boxes = ParseBoxes(Parser::Sequence{
            missing, negative, nonFinite, text, badColor, badLabel, 7.0,
            BoxEntry(0.0, 0.0, 1.0, 1.0),
        }, rejected);
        REQUIRE(rejected == 7);
        REQUIRE(boxes.size() == 1);
        REQUIRE(ParseBoxes(std::string("box"), rejected).empty());
        REQUIRE(rejected == 1);
    }

    SECTION("Labels are truncated and the box count is capped") {
        auto entry = BoxEntry(0.0, 0.0, 1.0, 1.0);
        entry["label"] = std::string(200, 'a');
        Parser::Sequence many(Value::MaxAnnotationBoxes + 3, entry);
        const auto boxes = ParseBoxes(many, rejected);
        REQUIRE(boxes.size() == Value::MaxAnnotationBoxes);
        REQUIRE(rejected == 3);
        REQUIRE(boxes[0].label.size() == Value::MaxAnnotationLabelCharacters);
    }
}

TEST_CASE("Annotation parsing accepts pixel geometry, rotation, and styling", "[core][tools][annotations]") {
    std::vector<Annotations::Entry> entries;
    Parser::Map region = BoxEntry(10.0, 20.0, 6.0, 2.0);
    region["rotation"] = 90.0;
    region["color"] = std::string("#00FF0080");
    region["opacity"] = 0.5;
    region["stroke"] = 2.0;
    REQUIRE(Value::ParseAnnotations(Kind::Box, region, Space::Pixels, entries) == 0);
    REQUIRE(Value::ParseAnnotations(Kind::Ellipse, region, Space::Pixels, entries) == 0);
    REQUIRE(entries.size() == 2);
    CHECK(entries[0].rotation == 90.0);
    CHECK(entries[1].width == 6.0);
    CHECK(entries[1].height == 2.0);
    CHECK(entries[0].color.a == Catch::Approx(64.0 / 255.0));
    CHECK(entries[0].stroke == 2.0f);

    for (const auto symbol : {"dot", "crosshair", "diamond", "arrow"}) {
        region["symbol"] = std::string(symbol);
        REQUIRE(Value::ParseAnnotations(Kind::Marker, region, Space::Pixels, entries) == 0);
        CHECK(entries.back().kind == Annotations::Kind::Marker);
    }
    region["symbol"] = std::string("unknown");
    CHECK(Value::ParseAnnotations(Kind::Marker, region, Space::Pixels, entries) == 1);
    region["radius"] = 0.0;
    CHECK(Value::ParseAnnotations(Kind::Circle, region, Space::Pixels, entries) == 1);
    region["radius"] = -1.0;
    CHECK(Value::ParseAnnotations(Kind::Circle, region, Space::Pixels, entries) == 1);

    Parser::Map path{{"points", Parser::Sequence{
        std::vector<F32>{0, 1}, std::vector<F64>{2, 3}, std::vector<U64>{4, 5},
    }}};
    REQUIRE(Value::ParseAnnotations(Kind::Polyline, path, Space::Pixels, entries) == 0);
    CHECK(entries.back().points.size() == 3);
    REQUIRE(Value::ParseAnnotations(Kind::Polygon, path, Space::Pixels, entries) == 0);
    CHECK(entries.back().kind == Kind::Polygon);
    CHECK(entries.back().points == entries[entries.size() - 2].points);
    path["points"] = Parser::Sequence{std::vector<F32>{0, 1}, std::vector<F32>{2}};
    CHECK(Value::ParseAnnotations(Kind::Polyline, path, Space::Pixels, entries) == 1);
}

TEST_CASE("Contour attributes use explicit scalar levels and reject invalid styles", "[core][tools][annotations]") {
    REQUIRE(Value::ParseContours({}).levels.empty());
    Parser::Map style{{"levels", std::vector<F64>{-8, 0, 1, 4}}, {"stroke", 2.0}};
    const auto contours = Value::ParseContours(style);
    CHECK(contours.levels == std::vector<F32>{-8, 0, 1, 4});
    CHECK(contours.stroke == 2.0f);
    for (const auto& values : {std::vector<F32>{}, std::vector<F32>{1, std::numeric_limits<F32>::infinity()},
                               std::vector<F32>(Annotations::MaxLevels + 1, 0)}) {
        style["levels"] = values;
        CHECK(Value::ParseContours(style).levels.empty());
    }
    style["levels"] = std::vector<F32>{0};
    style["stroke"] = 0.0;
    CHECK(Value::ParseContours(style).levels.empty());
    style["stroke"] = 1.0;
    style["opacity"] = 1.5;
    CHECK(Value::ParseContours(style).levels.empty());
}

TEST_CASE("Geographic annotations use latitude, longitude, and meter distances",
          "[core][tools][annotations]") {
    std::vector<Annotations::Entry> entries;
    Parser::Map circle{{"latitude", 0.0}, {"longitude", 5.0}, {"radius", 1000.0}};
    REQUIRE(Value::ParseAnnotations(Kind::Circle, circle, Space::Geographic, entries) == 0);
    CHECK(Value::ParseAnnotations(Kind::Circle, circle, Space::Pixels, entries) == 1);
    circle["radius"] = 0.0;
    CHECK(Value::ParseAnnotations(Kind::Circle, circle, Space::Geographic, entries) == 1);
    circle["radius"] = 1000.0;
    circle["latitude"] = 93.0;
    CHECK(Value::ParseAnnotations(Kind::Circle, circle, Space::Geographic, entries) == 1);
    Parser::Map track{{"points", Parser::Sequence{std::vector<F64>{10, -170}, std::vector<F64>{12, -175}}}};
    REQUIRE(Value::ParseAnnotations(Kind::Polyline, track, Space::Geographic, entries) == 0);
    CHECK(entries.back().points.front() == Annotations::Point{-170, 10});
}

TEST_CASE("Annotation limits apply across keys in input order", "[core][tools][annotations]") {
    std::vector<Annotations::Entry> entries;
    const Parser::Map box = BoxEntry(1.0, 2.0, 3.0, 4.0);
    const Parser::Sequence boxes(Value::MaxAnnotationBoxes, box);
    REQUIRE(Value::ParseAnnotations(Kind::Box, boxes, Space::Pixels, entries) == 0);
    CHECK(Value::ParseAnnotations(Kind::Box, box, Space::Pixels, entries) == 1);
    const Parser::Sequence markers(Annotations::MaxEntries - Value::MaxAnnotationBoxes + 1, box);
    REQUIRE(Value::ParseAnnotations(Kind::Marker, markers, Space::Pixels, entries) == 1);
    REQUIRE(entries.size() == Annotations::MaxEntries);
    CHECK(entries.front().kind == Kind::Box);
    CHECK(entries.back().kind == Kind::Marker);
}
