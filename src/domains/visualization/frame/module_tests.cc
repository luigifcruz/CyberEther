#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "jetstream/domains/visualization/frame/module.hh"
#include "jetstream/module_interface.hh"
#include "jetstream/parser.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/scheduler_context.hh"
#include "jetstream/testing.hh"

#include "module_impl.hh"
#include "surface_fixture.hh"
#include "tools/annotations.hh"

using namespace Jetstream;

namespace {

struct FrameImplAccess : Modules::FrameImpl {
    static auto viewMember() {
        return &FrameImplAccess::view;
    }

    static auto displayRangeMember() {
        return &FrameImplAccess::displayRange;
    }

    static auto renderSurfaceMember() {
        return &FrameImplAccess::renderSurface;
    }

    static auto textMember() {
        return &FrameImplAccess::text;
    }

    static auto axisMember() {
        return &FrameImplAccess::axis;
    }

    static auto layersMember() {
        return &FrameImplAccess::layers;
    }

    static auto entriesMember() {
        return &FrameImplAccess::entries;
    }

    static auto imageToPlotMember() {
        return &FrameImplAccess::imageToPlot;
    }

    static auto plotToImageMember() {
        return &FrameImplAccess::plotToImage;
    }
};

struct FrameViewFixture {
    std::shared_ptr<Module> module;
    Modules::FrameImpl* frame = nullptr;

    void create(const Extent2D<U64>& size, const std::string& fit) {
        Tensor input;
        REQUIRE(input.create(DeviceType::CPU, DataType::F32, {size.y, size.x}) ==
                Result::SUCCESS);
        TensorMap inputs;
        inputs["frame"].requested("test", "frame");
        inputs["frame"].tensor = input;

        REQUIRE(Registry::BuildModule("frame", DeviceType::CPU, RuntimeType::NATIVE,
                                      "generic", module) == Result::SUCCESS);
        Modules::Frame config;
        config.fit = fit;
        REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);
        frame = module->getImpl<Modules::FrameImpl>();
        REQUIRE(frame);
        present();
    }

    void present() {
        auto* presenter = module->getImpl<Scheduler::Context>();
        REQUIRE(presenter);
        REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    }

    void zoomTo(const F32 zoom) {
        module->surface()->pushInputEvent(MouseEvent{
            .type = MouseEventType::Scroll,
            .position = {0.5f, 0.5f},
            .scroll = {0.0f, std::log(zoom) / Modules::kFrameZoomSpeed},
        });
        present();
        REQUIRE((frame->*FrameImplAccess::viewMember()).zoom == Catch::Approx(zoom));
    }

    void pan(const Extent2D<F32>& delta) {
        MouseEvent event{};
        event.type = MouseEventType::Click;
        event.button = MouseButton::Left;
        event.position = {0.5f, 0.5f};
        module->surface()->pushInputEvent(event);
        event.type = MouseEventType::Move;
        event.position = {0.5f + delta.x, 0.5f + delta.y};
        module->surface()->pushInputEvent(event);
        event.type = MouseEventType::Release;
        module->surface()->pushInputEvent(event);
        present();
    }

    void requireCenter(const F32 x, const F32 y) {
        const auto& view = frame->*FrameImplAccess::viewMember();
        REQUIRE(view.center.x == Catch::Approx(x).margin(1e-6f));
        REQUIRE(view.center.y == Catch::Approx(y).margin(1e-6f));
    }

    ~FrameViewFixture() {
        if (module) {
            CHECK(module->destroy() == Result::SUCCESS);
        }
    }
};

void RequireFrameValidationError(const Registry::ModuleRegistration& impl,
                                 const DataType dtype,
                                 const Shape& shape,
                                 const bool broadcast = false,
                                 const Modules::Frame& config = {}) {
    Tensor input;
    if (broadcast) {
        REQUIRE(input.create(impl.device, dtype, Shape(shape.size(), 1)) == Result::SUCCESS);
        REQUIRE(input.broadcastTo(shape) == Result::SUCCESS);
    } else {
        REQUIRE(input.create(impl.device, dtype, shape) == Result::SUCCESS);
    }

    TensorMap inputs;
    inputs["frame"].requested("test", "frame");
    inputs["frame"].tensor = input;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("frame", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->interface()->inputs().empty());
}

}  // namespace

TEST_CASE("Frame presents captured pixels with their captured auto range", "[modules][frame]") {
    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::F32, {2, 2}) == Result::SUCCESS);
    TensorMap inputs;
    inputs["frame"].requested("test", "frame");
    inputs["frame"].tensor = input;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("frame", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", Modules::Frame{}, inputs) == Result::SUCCESS);
    auto* frame = module->getImpl<Modules::FrameImpl>();
    auto* presenter = module->getImpl<Scheduler::Context>();
    REQUIRE(frame);
    REQUIRE(presenter);

    Runtime runtime("test", DeviceType::CPU, RuntimeType::NATIVE);
    REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
    std::unordered_set<std::string> skipped;
    std::unordered_set<std::string> stalled;
    std::unordered_set<std::string> failed;
    const auto compute = [&](const std::array<F32, 4>& values) {
        std::copy(values.begin(), values.end(), input.data<F32>());
        REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
        REQUIRE(failed.empty());
    };
    const auto range = [&] {
        return (frame->*FrameImplAccess::displayRangeMember())();
    };

    compute({0.25f, 0.5f, 0.75f, 1.0f});
    REQUIRE(presenter->presentCapture() == Result::SUCCESS);
    compute({-4.0f, 0.0f, 4.0f, 8.0f});
    REQUIRE(presenter->presentSubmit() == Result::SUCCESS);
    REQUIRE(range() == std::pair<F32, F32>{0.25f, 1.0f});

    REQUIRE(presenter->presentCapture() == Result::SUCCESS);
    REQUIRE(presenter->presentSubmit() == Result::SUCCESS);
    REQUIRE(range() == std::pair<F32, F32>{-4.0f, 8.0f});

    REQUIRE(runtime.destroy() == Result::SUCCESS);
    REQUIRE(module->destroy() == Result::SUCCESS);
}

TEST_CASE("Frame skips pixel staging when the frame sequence is unchanged", "[modules][frame][sequence]") {
    const auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        for (const bool direct : {true, false}) {
            DYNAMIC_SECTION("Device: " << impl.device
                            << " Runtime: " << impl.runtime
                            << " Provider: " << impl.provider
                            << " Direct producer: " << direct) {
                Tensor input;
                REQUIRE(input.create(impl.device, DataType::F32, {2, 2}) == Result::SUCCESS);
                U64 sequence = 1;
                REQUIRE(input.setAttribute("frameProducer", std::string("decoder")) == Result::SUCCESS);
                REQUIRE(input.setDerivedAttribute("frameSequence", [&sequence]() -> std::any {
                    return sequence;
                }) == Result::SUCCESS);

                TensorMap inputs;
                inputs["frame"].produced(direct ? "decoder" : "filter", "frame", input);

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("frame", impl.device, impl.runtime,
                                              impl.provider, module) == Result::SUCCESS);
                REQUIRE(module->create("test", Modules::Frame{}, inputs) == Result::SUCCESS);
                auto* frame = module->getImpl<Modules::FrameImpl>();
                auto* presenter = module->getImpl<Scheduler::Context>();
                REQUIRE(frame);
                REQUIRE(presenter);

                Runtime runtime("test", impl.device, impl.runtime);
                REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
                std::unordered_set<std::string> skipped;
                std::unordered_set<std::string> stalled;
                std::unordered_set<std::string> failed;
                const auto compute = [&](const std::vector<F32>& values) {
                    std::copy(values.begin(), values.end(), input.data<F32>());
                    REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
                    REQUIRE(failed.empty());
                    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
                };
                const auto range = [&] {
                    return (frame->*FrameImplAccess::displayRangeMember())();
                };
                const auto& layer = (frame->*FrameImplAccess::layersMember()).front();
                const auto& entries = frame->*FrameImplAccess::entriesMember();

                const std::vector<F32> first = {0.25f, 0.5f, 0.75f, 1.0f};
                const std::vector<F32> second = {-4.0f, 0.0f, 4.0f, 8.0f};

                compute(first);
                REQUIRE(layer.pendingPixels == first);
                REQUIRE(range() == std::pair<F32, F32>{0.25f, 1.0f});

                compute(second);
                REQUIRE(layer.pendingPixels == (direct ? first : second));
                REQUIRE(range() == (direct ? std::pair<F32, F32>{0.25f, 1.0f}
                                           : std::pair<F32, F32>{-4.0f, 8.0f}));

                sequence = 2;
                compute(second);
                REQUIRE(layer.pendingPixels == second);
                REQUIRE(range() == std::pair<F32, F32>{-4.0f, 8.0f});

                REQUIRE(input.setAttribute("frameProducer", std::string("camera")) == Result::SUCCESS);
                compute(first);
                REQUIRE(layer.pendingPixels == first);
                REQUIRE(input.setAttribute("frameProducer", std::string("decoder")) == Result::SUCCESS);
                compute(second);
                REQUIRE(layer.pendingPixels == second);
                REQUIRE(input.removeAttribute("frameProducer") == Result::SUCCESS);
                compute(first);
                REQUIRE(layer.pendingPixels == first);
                REQUIRE(input.setAttribute("frameProducer", std::string("decoder")) == Result::SUCCESS);
                compute(second);
                REQUIRE(layer.pendingPixels == second);

                const Parser::Map box{{"x", 0.0}, {"y", 0.0}, {"width", 1.0}, {"height", 1.0}};
                REQUIRE(input.setAttribute("boxes", Parser::Sequence{box}) == Result::SUCCESS);
                compute(second);
                REQUIRE(entries.size() == 1);
                REQUIRE(input.removeAttribute("boxes") == Result::SUCCESS);
                compute(second);
                REQUIRE(entries.empty());

                Parser::Map edit;
                edit["autoRange"] = false;
                REQUIRE(module->reconfigure(edit) == Result::SUCCESS);
                sequence = 3;
                compute(first);
                REQUIRE(range() == std::pair<F32, F32>{0.0f, 1.0f});

                edit["autoRange"] = true;
                REQUIRE(module->reconfigure(edit) == Result::SUCCESS);
                compute(first);
                REQUIRE(range() == std::pair<F32, F32>{0.25f, 1.0f});

                REQUIRE(runtime.destroy() == Result::SUCCESS);
                REQUIRE(module->destroy() == Result::SUCCESS);
            }
        }
    }
}

#ifdef JETSTREAM_RENDER_VULKAN_AVAILABLE
TEST_CASE("Frame redraws its retained surface only on input and new data",
          "[modules][frame][present][retained]") {
    Tensor input(DeviceType::CPU, DataType::F32, {4, 4});
    TensorMap inputs;
    inputs["frame"].tensor = input;
    auto window = std::make_shared<SurfaceTestWindow>();
    REQUIRE(window->create() == Result::SUCCESS);
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("frame", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", Modules::Frame{}, inputs, window) == Result::SUCCESS);
    auto* presenter = module->getImpl<Scheduler::Context>();
    REQUIRE(presenter);
    REQUIRE(presenter->presentInitialize() == Result::SUCCESS);
    Runtime runtime("test", DeviceType::CPU, RuntimeType::NATIVE);
    REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);

    auto* frame = module->getImpl<Modules::FrameImpl>();
    REQUIRE(frame);
    auto& surface = *(frame->*FrameImplAccess::renderSurfaceMember());

    std::unordered_set<std::string> skipped, stalled, failed;
    F32 level = 0.1f;
    const auto compute = [&] {
        std::fill_n(input.data<F32>(), input.size(), level);
        level += 0.1f;
        REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
    };

    compute();
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    SurfaceProbe::consumeInvalidation(surface);
    REQUIRE_FALSE(PresentRedraws(*presenter, surface));

    compute();
    REQUIRE(PresentRedraws(*presenter, surface));
    REQUIRE_FALSE(PresentRedraws(*presenter, surface));

    module->surface()->pushSurfaceEvent({.type = SurfaceEventType::Resize, .size = {640, 480}});
    REQUIRE(PresentRedraws(*presenter, surface));
    REQUIRE_FALSE(PresentRedraws(*presenter, surface));

    module->surface()->pushInputEvent(MouseEvent{
        .type = MouseEventType::Scroll, .position = {0.5f, 0.5f}, .scroll = {0.0f, 1.0f},
    });
    REQUIRE(PresentRedraws(*presenter, surface));
    REQUIRE_FALSE(PresentRedraws(*presenter, surface));

    const auto& layers = frame->*FrameImplAccess::layersMember();
    REQUIRE(layers.size() == 1);
    REQUIRE(layers.front().uniforms.channels == 1);
    std::shared_ptr<Render::Program> contourProgram;
    for (const auto& program : surface.getConfig().programs) {
        if (program == layers.front().program) {
            continue;
        }
        const auto& buffers = program->getConfig().buffers;
        if (buffers.size() == 2 && buffers[1].first == layers.front().buffer) {
            contourProgram = program;
        }
    }
    REQUIRE(contourProgram);
    CHECK_FALSE(contourProgram->enabled());
    REQUIRE(input.setAttribute("contours", Parser::Map{{"levels", std::vector<F32>{0.5f}}}) == Result::SUCCESS);
    compute();
    CHECK_FALSE(contourProgram->enabled());
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    CHECK(contourProgram->enabled());
    // A collapsed plot must clear its annotations and recover on the next resize.
    for (const U64 height : {80, 64, 480}) {
        CAPTURE(height);
        module->surface()->pushSurfaceEvent({.type = SurfaceEventType::Resize, .size = {320, height}});
        REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
        CHECK(contourProgram->enabled() == (height > 80));
    }
    REQUIRE(input.setAttribute("contours", Parser::Map{}) == Result::SUCCESS);
    compute();
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    CHECK_FALSE(contourProgram->enabled());
    REQUIRE(input.setAttribute("contours", Parser::Map{{"levels", std::vector<F32>{0.5f}}}) == Result::SUCCESS);
    compute();
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    CHECK(contourProgram->enabled());
    REQUIRE(input.removeAttribute("contours") == Result::SUCCESS);
    compute();
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    CHECK_FALSE(contourProgram->enabled());

    std::vector<std::shared_ptr<Render::Program>> candidates;
    for (const auto& program : surface.getConfig().programs) {
        if (!program->enabled()) {
            candidates.push_back(program);
        }
    }
    const Parser::Sequence markers{
        Parser::Map{{"x", 1.0}, {"y", 1.0}, {"symbol", std::string("arrow")}},
        Parser::Map{{"x", 2.0}, {"y", 2.0}, {"symbol", std::string("crosshair")}},
    };
    REQUIRE(input.setAttribute("markers", markers) == Result::SUCCESS);
    compute();
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    std::erase_if(candidates, [](const auto& program) { return !program->enabled(); });
    REQUIRE(candidates.size() == 1);
    const auto& markerProgram = candidates.front();
    const auto& draws = markerProgram->getConfig().draws;
    REQUIRE(draws.size() == 1);
    CHECK(draws.front()->getConfig().numberOfInstances == markers.size());
    REQUIRE(input.removeAttribute("markers") == Result::SUCCESS);
    compute();
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    CHECK_FALSE(markerProgram->enabled());
    CHECK(draws.front()->getConfig().numberOfInstances == 0);

    REQUIRE(runtime.destroy() == Result::SUCCESS);
    REQUIRE(module->destroy() == Result::SUCCESS);
    REQUIRE(window->destroy() == Result::SUCCESS);
}

TEST_CASE("Frame uploads the captured pixels of every layer layout",
          "[modules][frame][present][upload]") {
    const auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        for (const bool overlay : {false, true}) {
            for (const U64 overlayCount : {0, 1}) {
                DYNAMIC_SECTION("Device: " << impl.device
                                << " Runtime: " << impl.runtime
                                << " Provider: " << impl.provider
                                << " Overlay: " << overlay
                                << " Overlay count: " << overlayCount) {
                    TensorMap inputs;
                    inputs["frame"].tensor = Tensor(impl.device, DataType::F32, {4, 4});
                    if (overlayCount > 0) {
                        inputs["overlay1"].tensor = Tensor(impl.device, DataType::F32, {4, 4, 4});
                    }
                    Modules::Frame config;
                    config.overlay = overlay;
                    config.overlayCount = overlayCount;
                    auto window = std::make_shared<SurfaceTestWindow>();
                    REQUIRE(window->create() == Result::SUCCESS);
                    std::shared_ptr<Module> module;
                    REQUIRE(Registry::BuildModule("frame", impl.device, impl.runtime,
                                                  impl.provider, module) == Result::SUCCESS);
                    REQUIRE(module->create("test", config, inputs, window) == Result::SUCCESS);
                    auto* presenter = module->getImpl<Scheduler::Context>();
                    REQUIRE(presenter);
                    REQUIRE(presenter->presentInitialize() == Result::SUCCESS);
                    auto* frame = module->getImpl<Modules::FrameImpl>();
                    REQUIRE(frame);
                    Runtime runtime("test", impl.device, impl.runtime);
                    REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);

                    std::unordered_set<std::string> skipped, stalled, failed;
                    const auto compute = [&](const F32 level) {
                        for (auto& [port, link] : inputs) {
                            std::fill_n(link.tensor.data<F32>(), link.tensor.size(), level);
                        }
                        REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
                        REQUIRE(failed.empty());
                    };
                    const auto& layers = frame->*FrameImplAccess::layersMember();
                    REQUIRE(layers.size() == overlayCount + 1);
                    const auto requireUploads = [&](const F32 level) {
                        for (const auto& layer : layers) {
                            Render::Transfer::Batch batch;
                            batch.collect(layer.buffer);
                            REQUIRE(batch.buffers().size() == 1);
                            const auto& upload = batch.buffers().front().upload;
                            const std::vector<F32> expected(layer.input.size(), level);
                            const auto* bytes = reinterpret_cast<const U8*>(expected.data());
                            REQUIRE(upload.start == 0);
                            REQUIRE(upload.data == std::vector<U8>(bytes, bytes + expected.size() * sizeof(F32)));
                            batch.commit();
                        }
                    };

                    module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Move,
                                                                 .position = {0.5f, 0.5f}});
                    compute(0.25f);
                    REQUIRE(presenter->presentCapture() == Result::SUCCESS);
                    compute(0.75f);
                    REQUIRE(presenter->presentSubmit() == Result::SUCCESS);
                    requireUploads(0.25f);
                    const auto& text = frame->*FrameImplAccess::textMember();
                    REQUIRE(static_cast<bool>(text) == overlay);
                    if (text) {
                        REQUIRE(text->get("readout").fill.ends_with("  0.25"));
                    }

                    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
                    requireUploads(0.75f);
                    if (text) {
                        REQUIRE(text->get("readout").fill.ends_with("  0.75"));
                    }

                    REQUIRE(module->reconfigure({{"overlay", !overlay}}) == Result::RECREATE);
                    REQUIRE(runtime.destroy() == Result::SUCCESS);
                    REQUIRE(module->destroy() == Result::SUCCESS);
                    REQUIRE(window->destroy() == Result::SUCCESS);
                }
            }
        }
    }
}

TEST_CASE("Frame header shows only the zoom while attached and hides the readout",
          "[modules][frame][present][attached]") {
    Tensor input(DeviceType::CPU, DataType::F32, {4, 4});
    TensorMap inputs;
    inputs["frame"].tensor = input;
    auto window = std::make_shared<SurfaceTestWindow>();
    REQUIRE(window->create() == Result::SUCCESS);
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("frame", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", Modules::Frame{}, inputs, window) == Result::SUCCESS);
    auto* presenter = module->getImpl<Scheduler::Context>();
    REQUIRE(presenter);
    REQUIRE(presenter->presentInitialize() == Result::SUCCESS);
    Runtime runtime("test", DeviceType::CPU, RuntimeType::NATIVE);
    REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);

    auto* frame = module->getImpl<Modules::FrameImpl>();
    REQUIRE(frame);
    const auto& text = *(frame->*FrameImplAccess::textMember());

    std::unordered_set<std::string> skipped, stalled, failed;
    std::fill_n(input.data<F32>(), input.size(), 0.5f);
    REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
    module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Move, .position = {0.5f, 0.5f}});
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    const std::string frameLabel = text.get("header").fill;
    REQUIRE(frameLabel.starts_with("4 x 4"));
    REQUIRE(text.get("readout").fill.starts_with("X "));

    module->surface()->pushSurfaceEvent({.type = SurfaceEventType::Resize,
                                         .size = {512, 512},
                                         .placement = SurfacePlacementType::Attached});
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    REQUIRE(text.get("header").fill == " ");
    REQUIRE(text.get("readout").fill == " ");

    module->surface()->pushInputEvent(MouseEvent{
        .type = MouseEventType::Scroll,
        .position = {0.5f, 0.5f},
        .scroll = {0.0f, std::log(2.0f) / Modules::kFrameZoomSpeed},
    });
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    REQUIRE(text.get("header").fill == "ZOOM 2.0x");
    REQUIRE(text.get("readout").fill == " ");

    module->surface()->pushSurfaceEvent({.type = SurfaceEventType::Resize,
                                         .size = {512, 512},
                                         .placement = SurfacePlacementType::Detached});
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    REQUIRE(text.get("header").fill == frameLabel + "   ZOOM 2.0x");
    REQUIRE(text.get("readout").fill.starts_with("X "));

    REQUIRE(runtime.destroy() == Result::SUCCESS);
    REQUIRE(module->destroy() == Result::SUCCESS);
    REQUIRE(window->destroy() == Result::SUCCESS);
}

TEST_CASE("Frame hides axes and readout when disabled, also when reused", "[modules][frame][overlay]") {
    Tensor input(DeviceType::CPU, DataType::F32, {16, 32, 3});
    TensorMap inputs;
    inputs["frame"].tensor = input;
    auto window = std::make_shared<SurfaceTestWindow>();
    REQUIRE(window->create() == Result::SUCCESS);
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("frame", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", Modules::Frame{}, inputs, window) == Result::SUCCESS);
    auto* presenter = module->getImpl<Scheduler::Context>();
    REQUIRE(presenter);
    REQUIRE(presenter->presentInitialize() == Result::SUCCESS);
    auto* frame = module->getImpl<Modules::FrameImpl>();
    REQUIRE(frame);
    REQUIRE(frame->*FrameImplAccess::axisMember());
    REQUIRE(frame->*FrameImplAccess::textMember());
    REQUIRE(module->destroy() == Result::SUCCESS);

    Modules::Frame config;
    config.overlay = false;
    REQUIRE(module->create("test", config, inputs, window) == Result::SUCCESS);
    REQUIRE(presenter->presentInitialize() == Result::SUCCESS);
    Runtime runtime("test", DeviceType::CPU, RuntimeType::NATIVE);
    REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
    std::unordered_set<std::string> skipped, stalled, failed;
    std::fill_n(input.data<F32>(), input.size(), 0.5f);
    REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
    module->surface()->pushInputEvent(MouseEvent{.type = MouseEventType::Move, .position = {0.5f, 0.5f}});
    REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
    REQUIRE_FALSE(frame->*FrameImplAccess::axisMember());
    REQUIRE_FALSE(frame->*FrameImplAccess::textMember());

    Parser::Map edit;
    edit["overlay"] = true;
    REQUIRE(module->reconfigure(edit) == Result::RECREATE);
    REQUIRE(runtime.destroy() == Result::SUCCESS);
    REQUIRE(module->destroy() == Result::SUCCESS);
    REQUIRE(window->destroy() == Result::SUCCESS);
}

TEST_CASE_METHOD(FrameViewFixture, "Frame premultiplies only smoothed overlays when interpolation changes",
                 "[modules][frame][layers][present]") {
    TensorMap inputs;
    inputs["frame"].tensor = Tensor(DeviceType::CPU, DataType::F32, {2, 2, 4});
    inputs["overlay1"].tensor = Tensor(DeviceType::CPU, DataType::F32, {2, 2, 4});
    Modules::Frame config;
    config.overlayCount = 1;
    auto window = std::make_shared<SurfaceTestWindow>();
    REQUIRE(window->create() == Result::SUCCESS);
    REQUIRE(Registry::BuildModule("frame", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs, window) == Result::SUCCESS);
    auto* presenter = module->getImpl<Scheduler::Context>();
    REQUIRE(presenter);
    REQUIRE(presenter->presentInitialize() == Result::SUCCESS);
    frame = module->getImpl<Modules::FrameImpl>();
    REQUIRE(frame);
    const auto& layers = frame->*FrameImplAccess::layersMember();
    REQUIRE(layers.size() == 2);

    for (const std::string mode : {"bilinear", "bicubic", "nearest"}) {
        CAPTURE(mode);
        REQUIRE(module->reconfigure({{"interpolation", mode}}) == Result::SUCCESS);
        present();
        REQUIRE(layers[0].uploaded.premultiplyForFilter == 0);
        REQUIRE(layers[1].uploaded.premultiplyForFilter == (mode == "nearest" ? 0 : 1));
    }
    REQUIRE(module->destroy() == Result::SUCCESS);
    module.reset();
    REQUIRE(window->destroy() == Result::SUCCESS);
}

TEST_CASE_METHOD(FrameViewFixture, "Frame keeps RGBA overlays aligned and independent of base colors through zoom and pan",
                 "[modules][frame][layers][present]") {
    TensorMap inputs;
    inputs["frame"].tensor = Tensor(DeviceType::CPU, DataType::F32, {16, 32});
    inputs["overlay1"].tensor = Tensor(DeviceType::CPU, DataType::F32, {16, 32, 4});
    inputs["overlay2"].tensor = Tensor(DeviceType::CPU, DataType::F32, {16, 32, 4});
    for (auto& [port, link] : inputs) {
        std::fill_n(link.tensor.data<F32>(), link.tensor.size(), port == "frame" ? 4.0f : 0.25f);
    }
    inputs["frame"].tensor.data<F32>()[0] = -4.0f;
    Modules::Frame config;
    config.overlayCount = 2;
    config.colormap = "viridis";
    config.overlay = false;
    auto window = std::make_shared<SurfaceTestWindow>();
    REQUIRE(window->create() == Result::SUCCESS);
    REQUIRE(Registry::BuildModule("frame", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, inputs, window) == Result::SUCCESS);
    auto* presenter = module->getImpl<Scheduler::Context>();
    REQUIRE(presenter);
    REQUIRE(presenter->presentInitialize() == Result::SUCCESS);
    frame = module->getImpl<Modules::FrameImpl>();
    REQUIRE(frame);
    Runtime runtime("test", DeviceType::CPU, RuntimeType::NATIVE);
    REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
    std::unordered_set<std::string> skipped, stalled, failed;
    REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
    module->surface()->pushSurfaceEvent({.type = SurfaceEventType::Resize, .size = {640, 480}});
    present();
    zoomTo(4.0f);
    pan({0.1f, -0.1f});

    const auto& layers = frame->*FrameImplAccess::layersMember();
    REQUIRE(layers.size() == 3);
    const auto& programs = (frame->*FrameImplAccess::renderSurfaceMember())->getConfig().programs;
    REQUIRE(programs.size() >= layers.size());
    const auto& base = layers.front().uniforms;
    REQUIRE(base.zoom == Catch::Approx(4.0f));
    REQUIRE(base.centerX != 0.5f);
    REQUIRE(base.centerY != 0.5f);
    for (U64 i = 0; i < layers.size(); ++i) {
        CAPTURE(i);
        REQUIRE(programs[i] == layers[i].program);
        REQUIRE(programs[i]->getConfig().enableAlphaBlending);
        const auto& uniforms = layers[i].uniforms;
        REQUIRE(uniforms.channels == (i == 0 ? 1 : 4));
        REQUIRE(uniforms.useLut == (i == 0 ? 1 : 0));
        REQUIRE(uniforms.rangeMin == (i == 0 ? -4.0f : 0.0f));
        REQUIRE(uniforms.rangeScale == (i == 0 ? 0.125f : 1.0f));
        if (i > 0) {
            REQUIRE(layers[i].pixels[3] == 0.25f);
        }
        REQUIRE(uniforms.zoom == base.zoom);
        REQUIRE(uniforms.centerX == base.centerX);
        REQUIRE(uniforms.centerY == base.centerY);
        REQUIRE(uniforms.fitScaleX == base.fitScaleX);
        REQUIRE(uniforms.fitScaleY == base.fitScaleY);
    }

    Parser::Map edit;
    edit["overlayCount"] = U64{1};
    REQUIRE(module->reconfigure(edit) == Result::RECREATE);
    REQUIRE(runtime.destroy() == Result::SUCCESS);
    REQUIRE(module->destroy() == Result::SUCCESS);
    CHECK(layers.empty());
    module.reset();
    REQUIRE(window->destroy() == Result::SUCCESS);
}

#endif

TEST_CASE("Frame module accepts valid F32 frames", "[modules][frame]") {
    auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("frame", impl.device, impl.runtime, impl.provider);

            Tensor scalar;
            REQUIRE(scalar.create(DeviceType::CPU, DataType::F32, {16, 32}) ==
                    Result::SUCCESS);
            ctx.setInput("frame", scalar);
            REQUIRE(ctx.run() == Result::SUCCESS);

            Modules::Frame config;
            config.colormap = "turbo";
            ctx.setConfig(config);
            REQUIRE(ctx.run() == Result::SUCCESS);

            config.fit = "cover";
            config.interpolation = "bilinear";
            config.autoRange = false;
            ctx.setConfig(config);
            REQUIRE(ctx.run() == Result::SUCCESS);

            config.interpolation = "bicubic";
            ctx.setConfig(config);
            REQUIRE(ctx.run() == Result::SUCCESS);

            Tensor rgb;
            REQUIRE(rgb.create(DeviceType::CPU, DataType::F32, {16, 32, 3}) ==
                    Result::SUCCESS);
            ctx.setInput("frame", rgb);
            REQUIRE(ctx.run() == Result::SUCCESS);

            Tensor scalarChannel;
            REQUIRE(scalarChannel.create(DeviceType::CPU, DataType::F32, {16, 32, 1}) ==
                    Result::SUCCESS);
            ctx.setInput("frame", scalarChannel);
            REQUIRE(ctx.run() == Result::SUCCESS);

            Tensor rgba;
            REQUIRE(rgba.create(DeviceType::CPU, DataType::F32, {16, 32, 4}) ==
                    Result::SUCCESS);
            ctx.setInput("frame", rgba);
            REQUIRE(ctx.run() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Frame module rejects invalid inputs", "[modules][frame][validation]") {
    auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            SECTION("dtype must be F32") {
                RequireFrameValidationError(impl, DataType::U8, {16, 32});
            }

            SECTION("rank must be two or three") {
                RequireFrameValidationError(impl, DataType::F32, {32});
                RequireFrameValidationError(impl, DataType::F32, {2, 2, 2, 2});
            }

            SECTION("channels must be one, three, or four") {
                RequireFrameValidationError(impl, DataType::F32, {16, 32, 2});
            }

            SECTION("fit must be contain, cover, or stretch") {
                Modules::Frame config;
                config.fit = "tile";
                RequireFrameValidationError(impl, DataType::F32, {16, 32}, false, config);
            }

            SECTION("colormap must be known") {
                Modules::Frame config;
                config.colormap = "rainbow";
                RequireFrameValidationError(impl, DataType::F32, {16, 32}, false, config);
            }

        }
    }
}

TEST_CASE("Frame rejects excessive overlay counts", "[modules][frame][validation][layers]") {
    const auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::Frame config;
            config.overlayCount = 16;
            RequireFrameValidationError(impl, DataType::F32, {4, 8}, false, config);
        }
    }
}

TEST_CASE("Frame requires matching F32 RGBA overlays", "[modules][frame][validation][layers]") {
    const auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::Frame config;
            config.overlayCount = 1;
            TensorMap inputs;
            REQUIRE(inputs["frame"].tensor.create(impl.device, DataType::F32, {4, 8}) == Result::SUCCESS);

            SECTION("Missing input") {
                REQUIRE(inputs.size() == 1);
            }
            SECTION("Mismatched extent") {
                REQUIRE(inputs["overlay1"].tensor.create(impl.device, DataType::F32, {8, 4, 4}) == Result::SUCCESS);
            }
            SECTION("Invalid data type") {
                REQUIRE(inputs["overlay1"].tensor.create(impl.device, DataType::F64, {4, 8, 4}) == Result::SUCCESS);
            }
            SECTION("Scalar overlay") {
                REQUIRE(inputs["overlay1"].tensor.create(impl.device, DataType::F32, {4, 8}) == Result::SUCCESS);
            }
            SECTION("RGB overlay without alpha") {
                REQUIRE(inputs["overlay1"].tensor.create(impl.device, DataType::F32, {4, 8, 3}) == Result::SUCCESS);
            }
            SECTION("Invalid channel count") {
                REQUIRE(inputs["overlay1"].tensor.create(impl.device, DataType::F32, {4, 8, 2}) == Result::SUCCESS);
            }
            SECTION("Discontiguous RGBA overlay") {
                auto& tensor = inputs["overlay1"].tensor;
                REQUIRE(tensor.create(impl.device, DataType::F32, {1, 8, 4}) == Result::SUCCESS);
                REQUIRE(tensor.broadcastTo({4, 8, 4}) == Result::SUCCESS);
                REQUIRE_FALSE(tensor.contiguous());
            }

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("frame", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", config, inputs) == Result::ERROR);
            REQUIRE(module->state() == Module::State::ERRORED);
        }
    }
}

TEST_CASE("Frame releases all layers and resets overlay ports on reuse",
          "[modules][frame][state][layers]") {
    const auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());
    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::Frame config;
            config.overlayCount = 15;
            TensorMap inputs;
            REQUIRE(inputs["frame"].tensor.create(impl.device, DataType::F32, {2, 2}) == Result::SUCCESS);
            for (U64 i = 1; i <= config.overlayCount; ++i) {
                auto& overlay = inputs["overlay" + std::to_string(i)].tensor;
                REQUIRE(overlay.create(impl.device, DataType::F32, {2, 2, 4}) == Result::SUCCESS);
            }
            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("frame", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);
            const auto* frame = module->getImpl<Modules::FrameImpl>();
            REQUIRE(frame);
            const auto& layers = frame->*FrameImplAccess::layersMember();
            REQUIRE(layers.size() == 16);
            REQUIRE(module->reconfigure({{"overlayCount", U64{0}}}, true) == Result::SUCCESS);
            REQUIRE(layers.size() == 16);
            REQUIRE(module->destroy() == Result::SUCCESS);
            CHECK(layers.empty());

            inputs["overlay1"].tensor = Tensor(impl.device, DataType::F32, {1, 1, 4});
            REQUIRE(module->create("test", Parser::Map{}, inputs) == Result::ERROR);
            REQUIRE(layers.empty());
            REQUIRE(module->destroy() == Result::SUCCESS);

            TensorMap single;
            single["frame"].tensor = inputs.at("frame").tensor;
            REQUIRE(module->create("test", Parser::Map{}, single) == Result::SUCCESS);
            REQUIRE(module->interface()->inputs().size() == 1);
            REQUIRE(layers.size() == 1);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE("Frame module rejects unsupported rendering size",
          "[modules][frame][validation][size]") {
    const auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const U64 maxElementCount = std::min({
                static_cast<U64>(std::numeric_limits<I32>::max()),
                static_cast<U64>(std::numeric_limits<std::size_t>::max()) / sizeof(F32),
                static_cast<U64>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(F32),
            });
            const Shape shape = {
                1,
                maxElementCount + 1,
            };
            RequireFrameValidationError(impl, DataType::F32, shape, true);
        }
    }
}

TEST_CASE("Frame module supports repeated configurations",
           "[modules][frame][state]") {
    auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("frame", impl.device, impl.runtime, impl.provider);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::F32, {8, 8}) ==
                    Result::SUCCESS);
            ctx.setInput("frame", input);

            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);

            Modules::Frame config;
            config.colormap = "turbo";
            REQUIRE(ctx.reconfigure(config) == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }
}

TEST_CASE_METHOD(FrameViewFixture, "Frame Cover panning reaches both image edges",
                 "[modules][frame][interaction]") {
    struct Bounds {
        F32 zoom;
        F32 croppedMin;
        F32 croppedMax;
        F32 fullMin;
        F32 fullMax;
    };
    // A 2:1 image in a square plot crops half of one axis. At each zoom,
    // these centers align the original image edges with the viewport edges.
    const Bounds bounds[] = {
        {1.0f, 0.0f, 1.0f, 0.5f, 0.5f},
        {2.0f, -0.25f, 1.25f, 0.25f, 0.75f},
        {64.0f, -0.4921875f, 1.4921875f, 0.0078125f, 0.9921875f},
    };

    for (const bool wide : {true, false}) {
        for (const auto& bound : bounds) {
            DYNAMIC_SECTION((wide ? "Wide" : "Tall") << " image at " << bound.zoom << "x") {
                create(wide ? Extent2D<U64>{32, 16} : Extent2D<U64>{16, 32}, "cover");
                zoomTo(bound.zoom);
                pan({200.0f, 200.0f});
                requireCenter(wide ? bound.croppedMin : bound.fullMin,
                              wide ? bound.fullMin : bound.croppedMin);
                pan({-200.0f, -200.0f});
                requireCenter(wide ? bound.croppedMax : bound.fullMax,
                              wide ? bound.fullMax : bound.croppedMax);
            }
        }
    }
}

TEST_CASE_METHOD(FrameViewFixture, "Frame Contain and Stretch keep panning within the image",
                 "[modules][frame][interaction]") {
    for (const std::string fit : {"contain", "stretch"}) {
        for (const bool wide : {true, false}) {
            DYNAMIC_SECTION(fit << " with a " << (wide ? "wide" : "tall") << " image") {
                create(wide ? Extent2D<U64>{32, 16} : Extent2D<U64>{16, 32}, fit);
                pan({100.0f, 100.0f});
                requireCenter(0.5f, 0.5f);
                pan({-100.0f, -100.0f});
                requireCenter(0.5f, 0.5f);

                zoomTo(2.0f);
                const bool centeredX = fit == "contain" && !wide;
                const bool centeredY = fit == "contain" && wide;
                pan({100.0f, 100.0f});
                requireCenter(centeredX ? 0.5f : 0.25f, centeredY ? 0.5f : 0.25f);
                pan({-100.0f, -100.0f});
                requireCenter(centeredX ? 0.5f : 0.75f, centeredY ? 0.5f : 0.75f);
            }
        }
    }
}

TEST_CASE_METHOD(FrameViewFixture, "Frame refreshes pan bounds before input after geometry changes",
                 "[modules][frame][interaction]") {
    create({32, 16}, "cover");
    zoomTo(2.0f);
    pan({-100.0f, -100.0f});
    requireCenter(1.25f, 0.75f);

    SECTION("resize reclamps an idle view and updates the next drag") {
        module->surface()->pushSurfaceEvent({
            .type = SurfaceEventType::Resize,
            .size = {1024, 512},
        });
        present();
        requireCenter(0.75f, 0.75f);

        module->surface()->pushSurfaceEvent({
            .type = SurfaceEventType::Resize,
            .size = {512, 1024},
        });
        pan({-100.0f, -100.0f});
        requireCenter(2.25f, 0.75f);
    }

    SECTION("fit changes reclamp an idle view and update the next drag") {
        REQUIRE(module->reconfigure({{"fit", std::string("stretch")}}) == Result::SUCCESS);
        present();
        requireCenter(0.75f, 0.75f);

        REQUIRE(module->reconfigure({{"fit", std::string("contain")}}) == Result::SUCCESS);
        present();
        requireCenter(0.75f, 0.5f);

        REQUIRE(module->reconfigure({{"fit", std::string("cover")}}) == Result::SUCCESS);
        pan({100.0f, 100.0f});
        requireCenter(-0.25f, 0.25f);
    }
}

TEST_CASE_METHOD(FrameViewFixture, "Frame zoom selections use the release position and finish cleanly",
                 "[modules][frame][interaction]") {
    create({16, 16}, "stretch");
    zoomTo(2.0f);
    auto& view = frame->*FrameImplAccess::viewMember();
    MouseEvent event{};
    event.type = MouseEventType::Click;
    event.button = MouseButton::Right;
    event.position = {0.25f, 0.25f};
    module->surface()->pushInputEvent(event);
    present();
    REQUIRE(view.selecting);

    F32 expectedZoom = 4.0f;
    F32 expectedCenterX = 0.5f;
    SECTION("release inside without a preceding move") {
        event.position = {0.75f, 0.75f};
    }
    SECTION("release outside clamps the box to the plot") {
        event.position = {1.25f, 0.75f};
        expectedZoom = 8.0f / 3.0f;
        expectedCenterX = 0.5625f;
    }
    SECTION("right click resets the view") {
        expectedZoom = 1.0f;
    }
    event.type = MouseEventType::Release;
    module->surface()->pushInputEvent(event);
    present();
    REQUIRE_FALSE(view.selecting);
    REQUIRE(view.zoom == Catch::Approx(expectedZoom));
    requireCenter(expectedCenterX, 0.5f);

    event.type = MouseEventType::Move;
    event.position = {0.8f, 0.1f};
    module->surface()->pushInputEvent(event);
    present();
    REQUIRE_FALSE(view.selecting);
    REQUIRE(view.zoom == Catch::Approx(expectedZoom));
    requireCenter(expectedCenterX, 0.5f);
}

TEST_CASE_METHOD(FrameViewFixture, "Frame selections exclude letterbox space in either drag direction",
                 "[modules][frame][interaction]") {
    for (const bool wide : {true, false}) {
        for (const bool reverse : {false, true}) {
            DYNAMIC_SECTION((wide ? "Wide" : "Tall") << " image, reverse drag: " << reverse) {
                create(wide ? Extent2D<U64>{64, 16} : Extent2D<U64>{16, 64}, "contain");
                Extent2D<F32> start = wide ? Extent2D<F32>{0.4f, 0.1f} : Extent2D<F32>{0.1f, 0.4f};
                Extent2D<F32> end = wide ? Extent2D<F32>{0.6f, 0.9f} : Extent2D<F32>{0.9f, 0.6f};
                if (reverse) {
                    std::swap(start, end);
                }
                MouseEvent event{};
                event.type = MouseEventType::Click;
                event.button = MouseButton::Right;
                event.position = start;
                module->surface()->pushInputEvent(event);
                event.type = MouseEventType::Move;
                event.position = end;
                module->surface()->pushInputEvent(event);
                present();
                event.type = MouseEventType::Release;
                module->surface()->pushInputEvent(event);
                present();

                // The image occupies only a quarter of the plot on its short
                // axis. Empty space must not enlarge the selected region.
                const auto& view = frame->*FrameImplAccess::viewMember();
                REQUIRE_FALSE(view.selecting);
                REQUIRE(view.zoom == Catch::Approx(4.0f));
                requireCenter(0.5f, 0.5f);
            }
        }
    }
}

TEST_CASE_METHOD(FrameViewFixture, "Frame selection bounds follow the zoomed and panned image",
                 "[modules][frame][interaction]") {
    for (const bool wide : {true, false}) {
        DYNAMIC_SECTION((wide ? "Wide" : "Tall") << " image") {
            create(wide ? Extent2D<U64>{64, 16} : Extent2D<U64>{16, 64}, "contain");
            zoomTo(2.0f);
            pan({-100.0f, -100.0f});

            MouseEvent event{};
            event.type = MouseEventType::Click;
            event.button = MouseButton::Right;
            event.position = wide ? Extent2D<F32>{0.4f, 0.5f} : Extent2D<F32>{0.5f, 0.4f};
            module->surface()->pushInputEvent(event);
            event.type = MouseEventType::Release;
            event.position = wide ? Extent2D<F32>{0.6f, 1.2f} : Extent2D<F32>{1.2f, 0.6f};
            module->surface()->pushInputEvent(event);
            present();

            const auto& view = frame->*FrameImplAccess::viewMember();
            REQUIRE_FALSE(view.selecting);
            REQUIRE(view.zoom == Catch::Approx(8.0f));
            requireCenter(wide ? 0.75f : 0.5625f, wide ? 0.5625f : 0.75f);
        }
    }
}

TEST_CASE("Frame publishes boxes from the input attribute with the captured frame",
          "[modules][frame][boxes]") {
    Tensor input;
    REQUIRE(input.create(DeviceType::CPU, DataType::F32, {8, 16}) == Result::SUCCESS);
    TensorMap inputs;
    inputs["frame"].requested("test", "frame");
    inputs["frame"].tensor = input;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("frame", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", Modules::Frame{}, inputs) == Result::SUCCESS);
    auto* frame = module->getImpl<Modules::FrameImpl>();
    auto* presenter = module->getImpl<Scheduler::Context>();
    REQUIRE(frame);
    REQUIRE(presenter);
    const auto& boxes = frame->*FrameImplAccess::entriesMember();

    Runtime runtime("test", DeviceType::CPU, RuntimeType::NATIVE);
    REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
    std::unordered_set<std::string> skipped, stalled, failed;
    const auto compute = [&] {
        REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
        REQUIRE(failed.empty());
    };
    const std::string key("boxes");

    Parser::Map entry{{"x", 2.0}, {"y", 3.0}, {"width", 4.0}, {"height", 2.0}};
    entry["label"] = std::string("carrier");
    REQUIRE(input.setAttribute(key, Parser::Sequence{entry}) == Result::SUCCESS);
    compute();
    REQUIRE(boxes.empty());
    REQUIRE(presenter->presentCapture() == Result::SUCCESS);
    REQUIRE(boxes.size() == 1);
    REQUIRE(boxes[0].x == 2.0f);
    REQUIRE(boxes[0].label == "carrier");

    REQUIRE(input.setAttribute(key, Parser::Sequence{}) == Result::SUCCESS);
    compute();
    REQUIRE(presenter->presentCapture() == Result::SUCCESS);
    REQUIRE(boxes.empty());

    REQUIRE(input.setAttribute(key, Parser::Sequence{entry, entry}) == Result::SUCCESS);
    compute();
    REQUIRE(presenter->presentCapture() == Result::SUCCESS);
    REQUIRE(boxes.size() == 2);

    REQUIRE(input.removeAttribute(key) == Result::SUCCESS);
    compute();
    REQUIRE(presenter->presentCapture() == Result::SUCCESS);
    REQUIRE(boxes.empty());

    REQUIRE(runtime.destroy() == Result::SUCCESS);
    REQUIRE(module->destroy() == Result::SUCCESS);
}

TEST_CASE("Frame captures the base range and boxes from transparent overlays in port order", "[modules][frame][layers][boxes]") {
    const auto implementations = Registry::ListAvailableModules("frame");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::Frame config;
            config.overlayCount = 2;
            TensorMap inputs;
            auto& base = inputs["frame"].tensor;
            auto& first = inputs["overlay1"].tensor;
            auto& second = inputs["overlay2"].tensor;
            REQUIRE(base.create(impl.device, DataType::F32, {2, 2}) == Result::SUCCESS);
            REQUIRE(first.create(impl.device, DataType::F32, {2, 2, 4}) == Result::SUCCESS);
            REQUIRE(second.create(impl.device, DataType::F32, {2, 2, 4}) == Result::SUCCESS);
            const std::array<F32, 4> values = {-5.0f, 15.0f, std::numeric_limits<F32>::infinity(),
                                               std::numeric_limits<F32>::quiet_NaN()};
            std::copy(values.begin(), values.end(), base.data<F32>());
            std::fill_n(first.data<F32>(), first.size(), 0.0f);
            std::fill_n(second.data<F32>(), second.size(), 0.0f);

            Parser::Map box{{"x", 0.0}, {"y", 0.0}, {"width", 1.0}, {"height", 1.0}};
            box["label"] = std::string("field");
            REQUIRE(first.setAttribute("boxes", Parser::Sequence{box, false}) == Result::SUCCESS);
            box["label"] = std::string("annotation");
            box["color"] = std::string("#00FF00");
            REQUIRE(second.setAttribute("boxes", box) == Result::SUCCESS);

            std::shared_ptr<Module> module;
            REQUIRE(Registry::BuildModule("frame", impl.device, impl.runtime, impl.provider, module) ==
                    Result::SUCCESS);
            REQUIRE(module->create("test", config, inputs) == Result::SUCCESS);
            auto* frame = module->getImpl<Modules::FrameImpl>();
            auto* presenter = module->getImpl<Scheduler::Context>();
            REQUIRE(frame);
            REQUIRE(presenter);
            Runtime runtime("test", impl.device, impl.runtime);
            REQUIRE(runtime.create({{"test", module}}) == Result::SUCCESS);
            std::unordered_set<std::string> skipped, stalled, failed;
            REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
            REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
            const auto range = [&] {
                return (frame->*FrameImplAccess::displayRangeMember())();
            };
            REQUIRE(range() == std::pair<F32, F32>{-5.0f, 15.0f});

            const auto& boxes = frame->*FrameImplAccess::entriesMember();
            REQUIRE(boxes.size() == 2);
            REQUIRE(boxes[0].label == "field");
            REQUIRE(boxes[1].label == "annotation");
            REQUIRE(boxes[1].color == ColorRGBA<F32>{0.0f, 1.0f, 0.0f, 1.0f});

            REQUIRE(base.setAttribute("boxes", Parser::Sequence(Value::MaxAnnotationBoxes, box)) == Result::SUCCESS);
            std::fill_n(base.data<F32>(), base.size(), 7.0f);
            REQUIRE(runtime.compute({}, skipped, stalled, failed) == Result::SUCCESS);
            REQUIRE(boxes.size() == 2);
            REQUIRE(range() == std::pair<F32, F32>{-5.0f, 15.0f});
            REQUIRE(PresentFrame(*presenter) == Result::SUCCESS);
            REQUIRE(boxes.size() == Value::MaxAnnotationBoxes);
            REQUIRE(range() == std::pair<F32, F32>{7.0f, 8.0f});

            Parser::Map edit;
            edit["autoRange"] = false;
            REQUIRE(module->reconfigure(edit) == Result::SUCCESS);
            REQUIRE(range() == std::pair<F32, F32>{0.0f, 1.0f});
            REQUIRE(runtime.destroy() == Result::SUCCESS);
            REQUIRE(module->destroy() == Result::SUCCESS);
        }
    }
}

TEST_CASE_METHOD(FrameViewFixture, "Frame box placement inverts the zoomed and panned view",
                 "[modules][frame][boxes][interaction]") {
    for (const auto* fit : {"contain", "cover", "stretch"}) {
        DYNAMIC_SECTION("Fit " << fit) {
            create({64, 16}, fit);
            zoomTo(3.0f);
            pan({0.1f, -0.05f});

            for (const auto& image : {Extent2D<F32>{0.0f, 0.0f}, Extent2D<F32>{0.3f, 0.7f},
                                      Extent2D<F32>{1.0f, 1.0f}}) {
                DYNAMIC_SECTION("Image " << image.x << ", " << image.y) {
                    const auto plot = (frame->*FrameImplAccess::imageToPlotMember())(image);
                    const auto back = (frame->*FrameImplAccess::plotToImageMember())(plot);
                    REQUIRE(back.x == Catch::Approx(image.x).margin(1e-5f));
                    REQUIRE(back.y == Catch::Approx(image.y).margin(1e-5f));
                }
            }
        }
    }
}
