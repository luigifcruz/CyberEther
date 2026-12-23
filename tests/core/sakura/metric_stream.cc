#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/node/stream_scope.hh>

#include "component_harness.hh"
#include "compositor/default/views/flowgraph/editor/metrics/stream.hh"
#include "harness.hh"
#include "render/sakura/metrics.hh"
#include "scene.hh"

using namespace Jetstream;
using namespace SakuraTest;

namespace {

constexpr const char* kTags = "[core][sakura][metrics][stream]";

Sakura::Context NodeContext(const Scene& scene) {
    auto ctx = scene.context();
    ctx.fontSize = Sakura::kNodeFont;
    return ctx;
}

}  // namespace

TEST_CASE("Send rate charts scale recent measurements and clear unavailable history", kTags) {
    const Scene scene;
    const auto ctx = NodeContext(scene);
    FlowgraphMetricStream stream;
    auto& panel = stream.component();
    Host host(panel);
    FlowgraphMetricConfig config{
        .id = "sender",
        .format = {{"type", std::string("stream")}, {"mode", std::string("sendRate")}, {"compact", true}},
        .members = {{.name = "throughput"}, {.name = "clients", .label = "Clients", .value = std::string("1")}},
    };
    const auto render = [&](const std::string& rate, const I64 milliseconds) {
        config.members.front().value = rate;
        config.now = FlowgraphMetricStream::Clock::time_point{} + std::chrono::milliseconds(milliseconds);
        stream.update(config);
        host.place(ctx, {0.0f, 0.0f, 300.0f, 80.0f});
        std::vector<F32> heights;
        for (const auto* box : Find<Sakura::Box>(panel)) {
            if (box->config().capacity == Sakura::NodeStreamScope::HistoryCapacity) {
                for (const auto& bar : box->config().instances) {
                    heights.push_back(bar.rect.height);
                }
            }
        }
        return heights;
    };
    CHECK(render("0.0 MB/s", 0).empty());
    CHECK(Texts(panel, "0.0").size() == 1);
    const auto first = render("8.0 MB/s", 250);
    REQUIRE(first.size() == 1);
    CHECK(render("16.0 MB/s", 300) == first);
    const auto second = render("16.0 MB/s", 500);
    REQUIRE(second.size() == 2);
    CHECK(second.back() == first.front());
    CHECK(second.front() * 2 == second.back());
    CHECK(Texts(panel, "16.0").size() == 1);
    CHECK(Texts(panel, "MB/s").size() == 1);
    CHECK(Texts(panel, "Clients").size() == 1);
    CHECK(Texts(panel, "Loss").empty());
    CHECK(Texts(panel, "Buffer").empty());
    CHECK(Texts(panel, "50%").empty());
    const auto idle = render("0.0 MB/s", 750);
    REQUIRE(idle.size() == 3);
    CHECK(idle.back() < second.front());
    CHECK(render("N/A", 800).empty());
    CHECK(Texts(panel, "N/A").size() == 1);
    CHECK(render("1.0 MB/s", 810) == first);
    config.id = "other";
    CHECK(render("0.5 MB/s", 820) == first);
    CHECK(render("NaN MB/s", 850).empty());
    CHECK(render("12.0 Mb/s", 900).empty());
}

TEST_CASE("Narrow transmitter streams keep connection state and distinguish packet and buffer drops", kTags) {
    const Scene scene;
    const auto ctx = NodeContext(scene);
    FlowgraphMetricStream stream;
    auto& panel = stream.component();
    Host host(panel);
    FlowgraphMetricConfig config{
        .id = "sender",
        .format = {{"type", std::string("stream")}, {"mode", std::string("sendRate")}, {"compact", true}},
        .members = {{.name = "throughput", .value = std::string("16.0 MB/s")}},
    };
    const auto render = [&](const F32 width) {
        stream.update(config);
        const auto size = host.measureOf(ctx, {width, kInfinite});
        host.place(ctx, {0.0f, 0.0f, size.x, size.y});
    };
    config.members.push_back({.name = "connection", .label = "Connection", .value = std::string("Connecting")});
    render(120.0f);
    CHECK(Texts(panel, "Connecting").size() == 1);
    config.members.back() = {.name = "droppedPackets", .label = "Dropped Packets", .value = std::string("1")};
    render(120.0f);
    CHECK(Texts(panel, "1 packet").size() == 1);
    config.members.back().value = std::string("1234567");
    render(120.0f);
    CHECK(Texts(panel, "1234567").size() == 1);
    config.members.back() = {.name = "peers", .label = "Peers", .value = std::string("2")};
    config.members.push_back({.name = "droppedBuffers", .label = "Dropped Buffers", .value = std::string("12")});
    render(330.0f);
    REQUIRE(Texts(panel, "Peers").size() == 1);
    REQUIRE(Texts(panel, "12 buffers").size() == 1);
    CHECK(Texts(panel, "Peers").front().rect.y == Texts(panel, "12 buffers").front().rect.y);
    render(150.0f);
    REQUIRE(Texts(panel, "Peers").size() == 1);
    REQUIRE(Texts(panel, "12 buffers").size() == 1);
    CHECK(Texts(panel, "Peers").front().rect.y < Texts(panel, "12 buffers").front().rect.y);
    config.members.back() = {.name = "droppedPackets", .label = "Dropped Packets", .value = std::string("7")};
    render(330.0f);
    REQUIRE(Texts(panel, "Peers").size() == 1);
    REQUIRE(Texts(panel, "7 packets").size() == 1);
    CHECK(Texts(panel, "Peers").front().rect.y == Texts(panel, "7 packets").front().rect.y);
}

TEST_CASE("Buffered stream metrics follow the presenter compact flag", kTags) {
    const Scene scene;
    const auto ctx = NodeContext(scene);
    FlowgraphMetricStream stream;
    auto& panel = stream.component();
    Host host(panel);
    FlowgraphMetricConfig config{
        .id = "receiver",
        .format = {{"type", std::string("stream")}, {"mode", std::string("bufferFill")}, {"compact", false}},
        .members = {
            {.name = "bufferFill", .format = {{"type", std::string("progressbar")}}, .value = std::pair<std::string, F32>{"25.0%", 0.25f}},
            {.name = "bufferLoss", .format = {{"type", std::string("progressbar")}}, .value = std::pair<std::string, F32>{"0.00%", 0.0f}},
            {.name = "throughput", .format = {{"type", std::string("label")}}, .value = std::string("16.0 MB/s")},
        },
    };
    stream.update(config);
    const F32 regularHeight = host.measureOf(ctx, {330.0f, kInfinite}).y;

    config.format["compact"] = true;
    stream.update(config);
    const F32 compactHeight = host.measureOf(ctx, {330.0f, kInfinite}).y;

    CHECK(compactHeight < regularHeight);
}

TEST_CASE("Switching stream mode on the same identity clears prior history", kTags) {
    const Scene scene;
    const auto ctx = NodeContext(scene);
    FlowgraphMetricStream stream;
    auto& panel = stream.component();
    Host host(panel);

    const auto bars = [&]() {
        host.place(ctx, {0.0f, 0.0f, 300.0f, 80.0f});
        U64 count = 0;
        for (const auto* box : Find<Sakura::Box>(panel)) {
            if (box->config().capacity == Sakura::NodeStreamScope::HistoryCapacity) {
                count += box->config().instances.size();
            }
        }
        return count;
    };

    const auto start = FlowgraphMetricStream::Clock::time_point{};
    FlowgraphMetricConfig buffered{
        .id = "node:metric:stream",
        .format = {{"type", std::string("stream")}, {"mode", std::string("bufferFill")}, {"compact", true}},
        .members = {
            {.name = "bufferFill", .format = {{"type", std::string("progressbar")}}, .value = std::pair<std::string, F32>{"25.0%", 0.25f}},
            {.name = "bufferLoss", .format = {{"type", std::string("progressbar")}}, .value = std::pair<std::string, F32>{"0.00%", 0.0f}},
            {.name = "throughput", .format = {{"type", std::string("label")}}, .value = std::string("16.0 MB/s")},
        },
    };
    buffered.now = start + std::chrono::milliseconds(250);
    stream.update(buffered);
    buffered.now = start + std::chrono::milliseconds(500);
    stream.update(buffered);
    REQUIRE(bars() == 2);

    buffered.format["paused"] = true;
    buffered.now = start + std::chrono::milliseconds(750);
    stream.update(buffered);
    CHECK(bars() == 2);

    FlowgraphMetricConfig rate{
        .id = "node:metric:stream",
        .format = {{"type", std::string("stream")}, {"mode", std::string("sendRate")}, {"compact", true}},
        .members = {
            {.name = "throughput", .value = std::string("0.0 MB/s")},
            {.name = "clients", .label = "Clients", .value = std::string("0")},
        },
        .now = start + std::chrono::milliseconds(1000),
    };
    stream.update(rate);
    CHECK(bars() == 0);

    rate.members.front().value = std::string("16.0 MB/s");
    rate.now = start + std::chrono::milliseconds(1250);
    stream.update(rate);
    REQUIRE(bars() == 1);

    rate.format["paused"] = true;
    rate.now = start + std::chrono::milliseconds(1500);
    stream.update(rate);
    CHECK(bars() == 1);
}
