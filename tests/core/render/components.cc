#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <new>
#include <numbers>
#include <utility>

#include "jetstream/backend/base.hh"
#include "jetstream/render/base.hh"
#include "jetstream/render/components/annotations.hh"
#include "jetstream/render/components/font.hh"
#include "jetstream/render/components/image.hh"
#include "jetstream/render/components/map_context.hh"
#include "jetstream/render/components/shapes.hh"
#include "jetstream/render/components/text.hh"
#include "../../../resources/fonts/compressed_jbmm.hh"
#include "component_test_support.hh"

using namespace Jetstream;
using namespace Jetstream::Render::Components;

namespace {

thread_local int allocationCountdown = -1;

std::pair<Result, bool> FailAllocation(int countdown, auto&& operation) {
    allocationCountdown = countdown;
    try {
        const Result result = operation();
        const bool injected = allocationCountdown < 0;
        allocationCountdown = -1;
        return {result, injected};
    } catch (...) {
        allocationCountdown = -1;
        throw;
    }
}

class UnsupportedWindow final : public Render::Window {
 public:
    UnsupportedWindow() : Window(Config{}) {}
    std::string info() const override { return "UnsupportedWindow"; }
    DeviceType device() const override {
        ++deviceQueries;
        return DeviceType::None;
    }
    mutable U64 deviceQueries = 0;

 protected:
    Result bindSurface(const std::shared_ptr<Render::Surface>&) override { return Result::ERROR; }
    Result unbindSurface(const std::shared_ptr<Render::Surface>&) override { return Result::ERROR; }
    Result underlyingCreate() override { return Result::SUCCESS; }
    Result underlyingDestroy() override { return Result::SUCCESS; }
    Result underlyingBegin() override { return Result::SUCCESS; }
    Result underlyingEnd() override { return Result::SUCCESS; }
    Result underlyingSynchronize() override { return Result::SUCCESS; }

};

class UnallocatedTexture final : public Render::Texture {
 public:
    UnallocatedTexture() : Texture(Config{.size = {1, 1}}) {}
    Result create() override { return Result::ERROR; }
    Result destroy() override { return Result::SUCCESS; }
    U64 raw() const override { return 0; }
};

class StateSurface final : public Render::Surface {
 public:
    using Surface::Surface;
    Result create() override { return Result::SUCCESS; }
    Result destroy() override { return Result::SUCCESS; }
    const Extent2D<U64>& size(const Extent2D<U64>&) override { return NullSize2D; }
    bool draw(bool visible = true) {
        if (!shouldDraw()) return false;
        const bool graphics = shouldDrawGraphics(visible);
        commitDraw();
        return graphics;
    }
};

F32 Pixel(const std::vector<F32>& pixels, U64 x, U64 y, U64 channel = 3) {
    return pixels[(y * 64 + x) * 4 + channel];
}

template<DeviceType D>
auto Frame() {
    return std::make_shared<ComponentTexture<D>>(Render::Texture::Config{
        .size = {64, 64}, .ptype = Render::Texture::PixelType::F32,
    });
}

template<DeviceType D>
auto Attach(ComponentWindow<D>& window, auto& component,
            const std::shared_ptr<ComponentTexture<D>>& texture,
            ColorRGBA<F32> clear = {0, 0, 0, 0}) {
    Render::Surface::Config config;
    config.framebuffer = texture;
    config.clearColor = clear;
    config.retained = true;
    REQUIRE(component.surface(config) == Result::SUCCESS);
    auto surface = std::make_shared<ComponentSurface<D>>(config);
    REQUIRE(window.bind(surface) == Result::SUCCESS);
    return surface;
}

template<DeviceType D>
void NoUploads(ComponentWindow<D>& window) {
    Render::Transfer::Batch batch;
    REQUIRE(window.collect(batch) == Result::SUCCESS);
    CHECK(batch.empty());
}

template<DeviceType D>
void RetryUploads(ComponentWindow<D>& window, ComponentDriver<D>& driver,
                  auto& component, int failures, U64 buffers, auto&& update) {
    int errors = 0;
    bool exhausted = false;
    for (int allocation = 0; allocation < 128; ++allocation) {
        CAPTURE(allocation);
        update(allocation);
        const auto [result, injected] = FailAllocation(allocation, [&] { return component.present(); });
        if (result == Result::ERROR) {
            REQUIRE(injected);
            ++errors;
            REQUIRE(component.present() == Result::SUCCESS);
        } else {
            REQUIRE(result == Result::SUCCESS);
        }
        // Successful notification-allocation recovery must retain every upload
        // without a retry that could conceal lost work.
        {
            Render::Transfer::Batch batch;
            REQUIRE(window.collect(batch) == Result::SUCCESS);
            CHECK(batch.buffers().size() == buffers);
        }
        driver.render(window);
        REQUIRE(component.present() == Result::SUCCESS);
        NoUploads(window);
        if (!injected) {
            exhausted = true;
            break;
        }
    }
    REQUIRE(exhausted);
    CHECK(errors == failures);
}

template<DeviceType D>
void ReleaseComponentSurface(ComponentWindow<D>& window, const std::shared_ptr<ComponentSurface<D>>& surface) {
    REQUIRE(window.unbind(surface) == Result::SUCCESS);
    REQUIRE(window.surfaces.empty());
    REQUIRE(window.start() == Result::SUCCESS);
    for (U64 frame = 0; frame < 5; ++frame) {
        REQUIRE(window.begin() == Result::SUCCESS);
        REQUIRE(window.end() == Result::SUCCESS);
    }
    REQUIRE(window.stop() == Result::SUCCESS);
}

template<DeviceType D>
void CheckImages(ComponentDriver<D>& driver) {
    ComponentWindow<D> window;
    REQUIRE(window.create() == Result::SUCCESS);
    std::array<U8, 4> bytes = {255, 0, 0, 128};
    auto source = std::make_shared<ComponentTexture<D>>(Render::Texture::Config{
        .size = {1, 1}, .buffer = bytes.data(),
    });
    REQUIRE(window.bind(source) == Result::SUCCESS);
    window.eraseSupported = false;
    Image unsupported({.texture = source, .punch = true});
    REQUIRE(unsupported.create(&window) == Result::ERROR);
    window.eraseSupported = true;
    Image image({.texture = source});
    REQUIRE(image.create(&window) == Result::SUCCESS);
    REQUIRE(image.update({64, 64}, {0, 0}, {8, 8, 48, 48}, 12, 0.5f) == Result::SUCCESS);
    auto texture = Frame<D>();
    auto surface = Attach(window, image, texture);
    REQUIRE(image.present() == Result::SUCCESS);
    driver.render(window);
    const auto straight = driver.pixels(texture);
    CHECK(std::abs(Pixel(straight, 32, 32) - 128.0f / 510) < 0.002f);
    CHECK(std::abs(Pixel(straight, 32, 32, 0) - Pixel(straight, 32, 32)) < 0.002f);
    CHECK(Pixel(straight, 8, 8) < 0.001f);
    REQUIRE(image.update({64, 64}, {0, 0}, {0, 0, 64, 64}, 0, 0.5f) == Result::SUCCESS);
    REQUIRE(image.present() == Result::SUCCESS);
    driver.render(window);

    Image consumer({.texture = texture, .sourceAlpha = Image::SourceAlpha::PREMULTIPLIED});
    REQUIRE(consumer.create(&window) == Result::SUCCESS);
    REQUIRE(consumer.update({64, 64}, {0, 0}, {0, 0, 64, 64}, 12, 0.5f) == Result::SUCCESS);
    auto destination = Frame<D>();
    auto consumerSurface = Attach(window, consumer, destination);
    REQUIRE(consumer.present() == Result::SUCCESS);
    driver.render(window);
    const auto premultiplied = driver.pixels(destination);
    for (U64 y = 0; y < 64; ++y) {
        for (U64 x = 0; x < 64; ++x) {
            const F32 qx = std::abs(static_cast<F32>(x) + 0.5f - 32) - 20;
            const F32 qy = std::abs(static_cast<F32>(y) + 0.5f - 32) - 20;
            const F32 distance = std::hypot(std::max(qx, 0.0f), std::max(qy, 0.0f)) +
                                 std::min(std::max(qx, qy), 0.0f) - 12;
            const F32 expected = 128.0f / 1020 * std::clamp(0.5f - distance, 0.0f, 1.0f);
            CHECK(std::isfinite(Pixel(premultiplied, x, y, 0)));
            CHECK(std::abs(Pixel(premultiplied, x, y, 0) - expected) < 0.002f);
            CHECK(std::abs(Pixel(premultiplied, x, y) - expected) < 0.002f);
        }
    }
    REQUIRE(consumer.update({64, 64}, {0, 0}, {0, 0, 64, 64}, 0, 1) == Result::SUCCESS);
    REQUIRE(consumer.present() == Result::SUCCESS);
    driver.render(window);
    CHECK(std::abs(Pixel(driver.pixels(destination), 32, 32, 0) - Pixel(straight, 32, 32, 0)) < 0.002f);
    image.enabled(false);
    NoUploads(window);
    driver.render(window);
    CHECK(Pixel(driver.pixels(texture), 32, 32) < 0.001f);
    const auto transparent = driver.pixels(destination);
    CHECK(std::isfinite(Pixel(transparent, 32, 32, 0)));
    CHECK(Pixel(transparent, 32, 32, 0) == 0.0f);
    CHECK(Pixel(transparent, 32, 32) == 0.0f);
    image.enabled(true);
    NoUploads(window);
    driver.render(window);
    CHECK(Pixel(driver.pixels(texture), 32, 32) > 0.25f);
    REQUIRE(image.updateScissorRect(Render::ScissorRect{0, 0, 1, 1}) == Result::SUCCESS);
    NoUploads(window);
    driver.render(window, surface.get());
    CHECK(Pixel(driver.pixels(texture), 32, 32) > 0.25f);
    driver.render(window);
    CHECK(Pixel(driver.pixels(texture), 32, 32) < 0.001f);
    REQUIRE(image.updateScissorRect(std::nullopt) == Result::SUCCESS);
    NoUploads(window);
    driver.render(window);
    CHECK(Pixel(driver.pixels(texture), 32, 32) > 0.25f);
    RetryUploads(window, driver, image, 2, 1, [&](int i) {
        REQUIRE(image.update({64, 64}, {0, 0}, {8, 8, 48, 48}, 12, 0.6f + i * 0.1f) == Result::SUCCESS);
    });
    REQUIRE(window.destroy() == Result::SUCCESS);

    REQUIRE(window.create() == Result::SUCCESS);
    Image punch({.punch = true});
    REQUIRE(punch.create(&window) == Result::SUCCESS);
    REQUIRE(punch.update({64, 64}, {0, 0}, {8, 8, 48, 48}, 12, 0.5f) == Result::SUCCESS);
    texture = Frame<D>();
    surface = Attach(window, punch, texture, {0.4f, 0.3f, 0.2f, 0.8f});
    REQUIRE(punch.present() == Result::SUCCESS);
    driver.render(window);
    const auto punched = driver.pixels(texture);
    CHECK(std::abs(Pixel(punched, 32, 32) - 0.4f) < 0.002f);
    CHECK(std::abs(Pixel(punched, 32, 32, 0) - 0.2f) < 0.002f);
    CHECK(std::abs(Pixel(punched, 8, 8) - 0.8f) < 0.002f);
    punch.enabled(false);
    NoUploads(window);
    driver.render(window);
    CHECK(std::abs(Pixel(driver.pixels(texture), 32, 32) - 0.8f) < 0.002f);
    punch.enabled(true);
    NoUploads(window);
    driver.render(window);
    CHECK(std::abs(Pixel(driver.pixels(texture), 32, 32) - 0.4f) < 0.002f);
    REQUIRE(window.destroy() == Result::SUCCESS);
}

template<DeviceType D>
void CheckShapeCoverage(ComponentDriver<D>& driver) {
    ComponentWindow<D> window;
    REQUIRE(window.create() == Result::SUCCESS);
    for (const auto type : {Shapes::Type::RECT, Shapes::Type::CIRCLE}) {
        CAPTURE(type);
        Shapes::Config config{.pixelSize = {2.0f / 64, 2.0f / 64}};
        config.elements["outline"] = {
            .type = type, .color = {0, 0, 0, 0}, .size = {32, 32},
            .borderWidth = 1, .borderColor = {1, 0, 0, 1},
        };
        config.elements["line"] = {.size = {1, 32}};
        Shapes shapes(config);
        REQUIRE(shapes.create(&window) == Result::SUCCESS);
        auto texture = Frame<D>();
        auto surface = Attach(window, shapes, texture);

        std::span<Extent2D<F32>> positions;
        std::span<Extent2D<F32>> linePositions;
        REQUIRE(shapes.getPositions("outline", positions) == Result::SUCCESS);
        REQUIRE(shapes.getPositions("line", linePositions) == Result::SUCCESS);
        for (const F32 shift : {0.0f, 0.25f, 0.5f, 0.75f}) {
            CAPTURE(shift);
            positions.front().x = shift * config.pixelSize.x;
            // Center the reference line eight pixels left of the outline's left stroke.
            linePositions.front().x = (shift - 23.5f) * config.pixelSize.x;
            REQUIRE(shapes.updatePositions() == Result::SUCCESS);
            REQUIRE(shapes.present() == Result::SUCCESS);
            driver.render(window);
            const auto pixels = driver.pixels(texture);

            // The one-pixel border keeps its weight as it crosses pixel centers.
            F32 coverage = 0;
            U64 partial = 0;
            for (U64 x = 14; x < 20; ++x) {
                const F32 alpha = Pixel(pixels, x, 32);
                coverage += alpha;
                partial += alpha > 0.01f && alpha < 0.99f;
                CHECK(std::abs(Pixel(pixels, x, 32, 0) - alpha) < 0.002f);
                CHECK(std::abs(Pixel(pixels, x - 8, 32) - alpha) < 0.015f);
            }
            CHECK(partial >= 2);
            CHECK(std::abs(coverage - 1.0f) < 0.01f);
            CHECK(Pixel(pixels, 32, 32) < 0.001f);
        }
        ReleaseComponentSurface(window, surface);
        REQUIRE(shapes.destroy(&window) == Result::SUCCESS);
    }
    REQUIRE(window.destroy() == Result::SUCCESS);
}

template<DeviceType D>
void CheckAnnotationMarkers(ComponentDriver<D>& driver) {
    ComponentWindow<D> window;
    REQUIRE(window.create() == Result::SUCCESS);
    Annotations annotations({});
    REQUIRE(annotations.create(&window) == Result::SUCCESS);
    auto texture = Frame<D>();
    auto surface = Attach(window, annotations, texture);

    using Symbol = Annotations::Symbol;
    Annotations::Entry crosshair;
    crosshair.kind = Annotations::Kind::Marker;
    crosshair.symbol = Symbol::Crosshair;
    crosshair.size = 16;
    crosshair.stroke = 3;
    crosshair.color = {1, 0, 0, 0.5f};
    const Annotations::View view{{2.0f / 64, 2.0f / 64}, 1};
    const auto draw = [&] {
        REQUIRE(annotations.begin(view) == Result::SUCCESS);
        REQUIRE(annotations.draw({&crosshair, 1}, [](Annotations::Point) {
            return Annotations::Screen{-0.5f, 0};
        }) == Result::SUCCESS);
        annotations.marker({0, 0}, Symbol::Chevron, {0, 1, 0, 1}, 10, std::numbers::pi_v<F32> / 2);
        annotations.marker({0.5f, 0}, Symbol::Observer, {0, 0, 1, 1}, 10);
        REQUIRE(annotations.present() == Result::SUCCESS);
    };
    draw();
    driver.render(window);
    const auto pixels = driver.pixels(texture);
    // A translucent crosshair blends once even where its strokes meet.
    CHECK(std::abs(Pixel(pixels, 16, 32, 0) - 0.5f) < 0.002f);
    CHECK(std::abs(Pixel(pixels, 21, 32, 0) - 0.5f) < 0.002f);
    CHECK(Pixel(pixels, 21, 37) == 0.0f);
    // A clockwise quarter turn puts the chevron tip to the right.
    CHECK(Pixel(pixels, 37, 32, 1) > 0.95f);
    CHECK(Pixel(pixels, 38, 32, 1) > 0.5f);
    CHECK(Pixel(pixels, 39, 32, 1) < Pixel(pixels, 38, 32, 1));
    CHECK(Pixel(pixels, 25, 32, 1) == 0.0f);
    CHECK(Pixel(pixels, 48, 32, 2) > 0.9f);
    CHECK(Pixel(pixels, 53, 32, 2) < 0.01f);
    CHECK(Pixel(pixels, 55, 32, 2) > 0.9f);
    draw();
    NoUploads(window);

    const Annotations::View zoomed{{4.0f / 64, 4.0f / 64}, 2, {0.5f, 1}};
    REQUIRE(annotations.begin(zoomed) == Result::SUCCESS);
    annotations.marker({0.5f, 0}, Symbol::Dot, {0, 1, 0, 1}, 5);
    REQUIRE(annotations.present() == Result::SUCCESS);
    driver.render(window);
    const auto clipped = driver.pixels(texture);
    CHECK(Pixel(clipped, 40, 32, 1) > 0.9f);
    CHECK(Pixel(clipped, 48, 32) == 0.0f);
    CHECK(Pixel(clipped, 16, 32) == 0.0f);

    REQUIRE(annotations.begin(zoomed) == Result::SUCCESS);
    REQUIRE(annotations.present() == Result::SUCCESS);
    driver.render(window);
    CHECK(Pixel(driver.pixels(texture), 40, 32) == 0.0f);
    ReleaseComponentSurface(window, surface);
    REQUIRE(annotations.destroy(&window) == Result::SUCCESS);
    REQUIRE(window.destroy() == Result::SUCCESS);
}

template<DeviceType D>
void CheckAnnotationContours(ComponentDriver<D>& driver) {
    ComponentWindow<D> window;
    REQUIRE(window.create() == Result::SUCCESS);
    std::array<F32, 64 * 64> samples{};
    Extent2D<U64> size{64, 1};
    std::shared_ptr<Render::Buffer> field;
    Render::Buffer::Config config;
    config.target = Render::Buffer::Target::STORAGE;
    config.size = samples.size();
    config.elementByteSize = sizeof(F32);
    config.buffer = samples.data();
    REQUIRE(window.build(field, config) == Result::SUCCESS);
    Annotations annotations({.field = field});
    REQUIRE(annotations.create(&window) == Result::SUCCESS);
    auto texture = Frame<D>();
    auto surface = Attach(window, annotations, texture);

    Annotations::Contours style;
    style.levels = {0.5f};
    style.stroke = 1;
    const auto render = [&] {
        REQUIRE(field->update() == Result::SUCCESS);
        REQUIRE(annotations.begin({{2.0f / 64, 2.0f / 64}, 1}) == Result::SUCCESS);
        REQUIRE(annotations.contours(style, {size, {-1, 1}, {2, -2}}) == Result::SUCCESS);
        REQUIRE(annotations.present() == Result::SUCCESS);
        driver.render(window);
        return driver.pixels(texture);
    };
    // At 1:1 a step can fall either within a derivative quad or between quads.
    for (const U64 edge : {32, 33}) {
        CAPTURE(edge);
        for (U64 x = 0; x < size.x; ++x) {
            samples[x] = x < edge ? 0 : 1;
        }
        const auto pixels = render();
        CHECK(std::abs(Pixel(pixels, edge - 1, 32) - 0.5f) < 0.002f);
        CHECK(std::abs(Pixel(pixels, edge, 32) - 0.5f) < 0.002f);
        CHECK(Pixel(pixels, edge - 2, 32) == 0.0f);
        CHECK(Pixel(pixels, edge + 1, 32) == 0.0f);
    }
    style.stroke = 4;
    style.levels = {-0.01f, 1.01f};
    const auto empty = render();
    for (U64 x = 0; x < size.x; ++x) {
        CHECK(Pixel(empty, x, 32) == 0.0f);
    }
    // The two thick strokes around an isolated peak overlap without gaps.
    samples.fill(0);
    samples[32] = 1;
    style.levels = {0.5f};
    const auto peak = render();
    for (U64 x = 30; x <= 34; ++x) {
        CAPTURE(x);
        CHECK(Pixel(peak, x, 32) > 0.9f);
    }
    CHECK(Pixel(peak, 28, 32) == 0);
    CHECK(Pixel(peak, 36, 32) == 0);
    // A compact 2D contour covers diagonal neighbors too.
    size = {64, 64};
    samples.fill(0);
    samples[32 * size.x + 32] = 1;
    const auto spot = render();
    for (U64 x = 31; x <= 33; ++x) {
        for (U64 y = 31; y <= 33; ++y) {
            CHECK(Pixel(spot, x, y) > 0.9f);
        }
    }
    // At 2x the peak lands between fragment centers. Neither center
    // reaches the level, but both pixels are covered by the stroke.
    size = {32, 32};
    samples.fill(0);
    for (U64 y = 0; y < size.y; ++y) {
        samples[y * size.x + 16] = 1;
    }
    style.levels = {0.875f};
    const auto magnified = render();
    CHECK(Pixel(magnified, 32, 32) > 0.9f);
    CHECK(Pixel(magnified, 33, 32) > 0.9f);
    CHECK(Pixel(magnified, 29, 32) == 0);
    CHECK(Pixel(magnified, 36, 32) == 0);

    // Center crop of a 1024-pixel globe at maximum zoom. The longitude
    // difference between adjacent fragments is less than one ULP at 180°.
    MapContext context;
    auto view = context.view;
    view.zoom = MapContext::MaxZoom;
    REQUIRE(context.update(view) == Result::SUCCESS);
    auto globe = context.globeProjection();
    globe[0] *= 64.0f / 1024;
    globe[1] *= 64.0f / 1024;
    const auto worldGrid = [&](F32 baseline, F64 longitude, U64 width, F32 level) {
        std::fill_n(samples.begin(), width * 2, baseline);
        samples[width - 1] = samples[2 * width - 1] = baseline + 1;
        style.levels = {baseline + level};
        style.stroke = 1;
        const F64 west = std::remainder(-180 - longitude, 360.0);
        REQUIRE(field->update() == Result::SUCCESS);
        REQUIRE(annotations.begin({{2.0f / 64, 2.0f / 64}, 1}) == Result::SUCCESS);
        REQUIRE(annotations.contours(style, {{width, 2}, {west, 90}, {360, -180}, globe}) == Result::SUCCESS);
        REQUIRE(annotations.present() == Result::SUCCESS);
        driver.render(window);
        return driver.pixels(texture);
    };
    // On a three-column grid, the crossing at x=2.25 is at 90° east.
    for (U64 width : {2, 3}) {
        CAPTURE(width);
        const auto world = width == 2 ? worldGrid(0, 0, 2, 0.5f) : worldGrid(0, 90, 3, 0.75f);
        for (U64 y : {1, 32, 62}) {
            CAPTURE(y);
            CHECK(std::abs(Pixel(world, 31, y) - 0.5f) < 0.01f);
            CHECK(std::abs(Pixel(world, 32, y) - 0.5f) < 0.01f);
            CHECK(Pixel(world, 30, y) == 0);
            CHECK(Pixel(world, 33, y) == 0);
        }
    }
    // Panning by 151 screen pixels moves the line out of the crop.
    // Adding a common offset to samples and levels must preserve that.
    for (const F32 baseline : {0.0f, 1024.0f}) {
        CAPTURE(baseline);
        const auto panned = worldGrid(baseline, 180.0 / 524288, 2, 0.5f);
        CHECK(std::ranges::all_of(panned, [](F32 component) { return component == 0; }));
    }
    // Looking directly at the date line must leave no seam in the equator.
    samples[0] = samples[1] = 0;
    samples[2] = samples[3] = 1;
    style.levels = {0.5f};
    REQUIRE(field->update() == Result::SUCCESS);
    REQUIRE(annotations.begin({{2.0f / 64, 2.0f / 64}, 1}) == Result::SUCCESS);
    REQUIRE(annotations.contours(style, {{2, 2}, {0, 90}, {360, -180}, globe}) == Result::SUCCESS);
    REQUIRE(annotations.present() == Result::SUCCESS);
    driver.render(window);
    const auto seam = driver.pixels(texture);
    for (U64 x = 0; x < 64; ++x) {
        CAPTURE(x);
        CHECK(std::abs(Pixel(seam, x, 31) - 0.5f) < 0.01f);
        CHECK(std::abs(Pixel(seam, x, 32) - 0.5f) < 0.01f);
    }
    ReleaseComponentSurface(window, surface);
    REQUIRE(annotations.destroy(&window) == Result::SUCCESS);
    REQUIRE(window.destroy() == Result::SUCCESS);
}

template<DeviceType D>
void CheckAnnotationLabels(ComponentDriver<D>& driver) {
    ComponentWindow<D> window;
    Font::Config font;
    font.data = jbmm_compressed_data;
    font.size = 24;
    REQUIRE(window.addFont("default_mono", std::make_shared<Font>(font)) == Result::SUCCESS);
    REQUIRE(window.create() == Result::SUCCESS);
    Annotations annotations({});
    REQUIRE(annotations.create(&window) == Result::SUCCESS);
    constexpr U64 size = 256;
    auto texture = std::make_shared<ComponentTexture<D>>(Render::Texture::Config{
        .size = {size, size}, .ptype = Render::Texture::PixelType::F32,
    });
    auto surface = Attach(window, annotations, texture);

    // Both horizontal edges cross the plot, with all four corners offscreen.
    Annotations::Entry box;
    box.x = -2;
    box.y = -0.5;
    box.width = 4;
    box.height = 1;
    box.label = "M";
    const auto labelPixels = [&](F32 scale) {
        const F32 pixel = 2 * scale / size;
        REQUIRE(annotations.begin({{pixel, pixel}, scale}) == Result::SUCCESS);
        REQUIRE(annotations.draw({&box, 1}, [](Annotations::Point p) {
            return Annotations::Screen{static_cast<F32>(p.x), static_cast<F32>(-p.y)};
        }) == Result::SUCCESS);
        REQUIRE(annotations.present() == Result::SUCCESS);
        driver.render(window);
        const auto pixels = driver.pixels(texture);
        U64 count = 0;
        // Exclude the two strokes and the translucent leader.
        for (U64 y = 0; y < size; ++y) {
            if (std::abs(static_cast<F32>(y % (size / 2)) - size / 4) < 4) {
                continue;
            }
            for (U64 x = 0; x < size; ++x) {
                count += pixels[(y * size + x) * 4] > 0.75f;
            }
        }
        return count;
    };
    const auto normal = labelPixels(1);
    CHECK(normal > 0);
    CHECK(labelPixels(2) > 2 * normal);
    CHECK(labelPixels(1) == normal);
    ReleaseComponentSurface(window, surface);
    REQUIRE(annotations.destroy(&window) == Result::SUCCESS);
    REQUIRE(window.removeFont("default_mono") == Result::SUCCESS);
    REQUIRE(window.destroy() == Result::SUCCESS);
}

template<DeviceType D>
void CheckNativeComponents() {
    if (!std::getenv("JETSTREAM_TEST_NATIVE_COMPONENTS")) {
        SKIP("Set JETSTREAM_TEST_NATIVE_COMPONENTS=1 to run headless GPU regressions.");
    }
    REQUIRE(Backend::Initialize<D>(Backend::Config{.validationEnabled = false, .headless = true}) == Result::SUCCESS);
    ComponentDriver<D> driver;
    CheckImages(driver);
    CheckShapeCoverage(driver);
    CheckAnnotationMarkers(driver);
    CheckAnnotationContours(driver);
    CheckAnnotationLabels(driver);
}

}  // namespace

void* operator new(std::size_t size) {
    if (allocationCountdown >= 0 && allocationCountdown-- == 0) {
        allocationCountdown = -1;
        throw std::bad_alloc();
    }
    if (auto memory = std::malloc(size ? size : 1)) return memory;
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }

TEST_CASE("Image rejects unsupported erase blending before construction", "[core][render][components][punch]") {
    UnsupportedWindow window;
    Image image({.texture = std::make_shared<UnallocatedTexture>(), .punch = true});
    REQUIRE(image.create(&window) == Result::ERROR);
    CHECK(window.deviceQueries == 0);
    Render::Surface::Config config;
    REQUIRE(image.surface(config) == Result::SUCCESS);
    REQUIRE(config.programs.size() == 1);
    CHECK_FALSE(config.programs.front());
}

TEST_CASE("Program state changes invalidate retained surfaces without transfers", "[core][render][components][retained]") {
    auto program = std::make_shared<Render::Program>(Render::Program::Config{});
    StateSurface surface({.programs = {program}, .retained = true});
    REQUIRE(surface.draw());
    CHECK_FALSE(surface.draw());
    program->setEnabled(false);
    CHECK(surface.draw());
    CHECK_FALSE(surface.draw());
    program->setEnabled(false);
    CHECK_FALSE(surface.draw());
    program->setEnabled(true);
    CHECK(surface.draw());
    program->scissorRect(Render::ScissorRect{1, 2, 3, 4});
    CHECK_FALSE(surface.draw(false));
    CHECK(surface.draw());
    CHECK_FALSE(surface.draw());
    program->scissorRect(Render::ScissorRect{1, 2, 3, 4});
    CHECK_FALSE(surface.draw());
    program->scissorRect(std::nullopt);
    CHECK(surface.draw());
    CHECK_FALSE(surface.draw());
}

#ifdef JETSTREAM_RENDER_METAL_AVAILABLE
TEST_CASE("Metal components retain state and retry failed uploads", "[core][render][components][native][metal]") {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    CheckNativeComponents<DeviceType::Metal>();
}

#endif

#ifdef JETSTREAM_RENDER_VULKAN_AVAILABLE
TEST_CASE("Vulkan surfaces report clears and redraws but not retained idle frames",
          "[core][render][native][vulkan][idle-submit]") {
    if (!std::getenv("JETSTREAM_TEST_NATIVE_COMPONENTS")) {
        SKIP("Set JETSTREAM_TEST_NATIVE_COMPONENTS=1 to run headless GPU regressions.");
    }
    constexpr auto device = DeviceType::Vulkan;
    REQUIRE(Backend::Initialize<device>(Backend::Config{
        .validationEnabled = false, .headless = true}) == Result::SUCCESS);
    ComponentDriver<device> driver;
    ComponentWindow<device> window;
    REQUIRE(window.create() == Result::SUCCESS);
    auto texture = Frame<device>();
    auto surface = std::make_shared<ComponentSurface<device>>(Render::Surface::Config{
        .framebuffer = texture, .clearColor = {1, 0, 0, 1}, .retained = true,
    });
    REQUIRE(window.bind(surface) == Result::SUCCESS);

    driver.render(window);
    CHECK(surface->hasCommands());
    CHECK(Pixel(driver.pixels(texture), 32, 32, 0) > 0.99f);
    for (U64 frame = 0; frame < 8; ++frame) {
        driver.render(window);
        CHECK_FALSE(surface->hasCommands());
    }

    surface->clearColor({0, 1, 0, 1});
    for (U64 frame = 0; frame < 8; ++frame) {
        driver.render(window, surface.get());
        CHECK_FALSE(surface->hasCommands());
    }
    CHECK(Pixel(driver.pixels(texture), 32, 32, 0) > 0.99f);
    driver.render(window);
    CHECK(surface->hasCommands());
    CHECK(Pixel(driver.pixels(texture), 32, 32, 1) > 0.99f);
    driver.render(window);
    CHECK_FALSE(surface->hasCommands());

    surface->size({32, 32});
    driver.render(window, surface.get());
    CHECK(surface->hasCommands());
    driver.render(window);
    CHECK_FALSE(surface->hasCommands());
    ReleaseComponentSurface(window, surface);
    REQUIRE(window.destroy() == Result::SUCCESS);
}

TEST_CASE("Vulkan hidden compute work still reports encoded commands",
          "[core][render][native][vulkan][idle-submit]") {
    if (!std::getenv("JETSTREAM_TEST_NATIVE_COMPONENTS")) {
        SKIP("Set JETSTREAM_TEST_NATIVE_COMPONENTS=1 to run headless GPU regressions.");
    }
    constexpr auto device = DeviceType::Vulkan;
    REQUIRE(Backend::Initialize<device>(Backend::Config{
        .validationEnabled = false, .headless = true}) == Result::SUCCESS);
    ComponentDriver<device> driver;
    ComponentWindow<device> window;
    REQUIRE(window.create() == Result::SUCCESS);
    Shapes::Config config{.pixelSize = {2.0f / 64, 2.0f / 64}};
    config.elements["rect"] = {
        .color = {1, 0, 0, 1}, .size = {32, 32},
    };
    Shapes shapes(config);
    REQUIRE(shapes.create(&window) == Result::SUCCESS);
    auto texture = Frame<device>();
    auto surface = Attach(window, shapes, texture);
    REQUIRE(shapes.present() == Result::SUCCESS);
    driver.render(window);
    CHECK(surface->hasCommands());
    const auto baseline = driver.pixels(texture);
    REQUIRE(Pixel(baseline, 32, 32, 0) > 0.99f);
    driver.render(window);
    CHECK_FALSE(surface->hasCommands());

    std::span<ColorRGBA<F32>> colors;
    REQUIRE(shapes.getColors("rect", colors) == Result::SUCCESS);
    colors[0] = {0, 1, 0, 1};
    REQUIRE(shapes.updateColors("rect") == Result::SUCCESS);
    REQUIRE(shapes.present() == Result::SUCCESS);
    driver.render(window, surface.get());
    CHECK(surface->hasCommands());
    CHECK(driver.pixels(texture) == baseline);
    driver.render(window, surface.get());
    CHECK_FALSE(surface->hasCommands());
    driver.render(window);
    CHECK(surface->hasCommands());
    CHECK(driver.pixels(texture) != baseline);
    ReleaseComponentSurface(window, surface);
    REQUIRE(shapes.destroy(&window) == Result::SUCCESS);
    REQUIRE(window.destroy() == Result::SUCCESS);
}

TEST_CASE("Vulkan components retain state and retry failed uploads", "[core][render][components][native][vulkan]") {
    CheckNativeComponents<DeviceType::Vulkan>();
}

#endif
