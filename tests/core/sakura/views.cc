#include <catch2/catch_test_macros.hpp>

#include "fonts.hh"
#include "harness.hh"
#include "jetstream/render/tools/icons_lucide.hh"
#include "jetstream/viewport/adapters/generic.hh"
#include "component_harness.hh"
#include "environment.hh"

#include "compositor/default/actions/gallery.hh"
#include "compositor/default/actions/settings.hh"
#include "compositor/default/actions/terminal.hh"
#include "compositor/default/actions/workbench.hh"
#include "compositor/default/presenters/agent/chat.hh"
#include "compositor/default/presenters/file_picker.hh"
#include "compositor/default/presenters/start_tab/base.hh"
#include "compositor/default/presenters/titlebar.hh"
#include "compositor/default/presenters/workbench.hh"
#include "compositor/default/presenters/modal/container.hh"
#include "compositor/default/presenters/plugin_details.hh"
#include "compositor/default/views/components/callout.hh"
#include "compositor/default/views/components/hint_overlay.hh"
#include "compositor/default/views/components/render_stats.hh"
#include "compositor/default/views/components/tooltip.hh"
#include "compositor/default/views/docs.hh"
#include "compositor/default/views/file_picker.hh"
#include "compositor/default/views/flowgraph/editor/picker.hh"
#include "compositor/default/views/start_tab/base.hh"
#include "compositor/default/views/titlebar.hh"
#include "compositor/default/views/workbench.hh"
#include "render/sakura/detail/chat_transcript.hh"
#include "render/sakura/runtime.hh"
#include "scene.hh"

#include <algorithm>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace Jetstream;
using namespace SakuraTest;

namespace {


constexpr Jetstream::Rect kWide = {0.0f, 0.0f, 1600.0f, 1200.0f};

std::vector<Sakura::Button*> Buttons(Sakura::Component& root) {
    std::vector<Sakura::Button*> buttons;
    for (auto* button : Find<Sakura::Button>(root)) {
        if (!dynamic_cast<Sakura::NavigationItem*>(button)) {
            buttons.push_back(button);
        }
    }
    return buttons;
}

std::vector<Sakura::Button*> IconButtons(Sakura::Component& root, const char* icon) {
    std::vector<Sakura::Button*> buttons;
    for (auto* button : Buttons(root)) {
        if (ShownText(*button, icon)) {
            buttons.push_back(button);
        }
    }
    return buttons;
}

std::vector<Sakura::Component*> Actions(Sakura::Component& root) {
    std::vector<Sakura::Component*> actions;
    for (auto* component : Find<Sakura::Component>(root)) {
        auto* button = dynamic_cast<Sakura::Button*>(component);
        if ((button && !dynamic_cast<Sakura::NavigationItem*>(button)) || dynamic_cast<Sakura::PillButton*>(component)) {
            actions.push_back(component);
        }
    }
    return actions;
}

Extent2D<F32> Center(const Sakura::Component& component) {
    const Jetstream::Rect frame = Peek::Frame(component);
    return {frame.x + frame.width * 0.5f, frame.y + frame.height * 0.5f};
}

template<typename HostType>
bool Press(HostType& host, const Sakura::Component& target) {
    const auto point = Center(target);
    return host.click(point.x, point.y);
}

template<typename HostType>
bool DoublePress(HostType& host, const Sakura::Component& target) {
    const auto point = Center(target);
    const bool pressed = host.send(Mouse(MouseEventType::Click, point.x, point.y, MouseButton::Left, 2));
    host.send(Mouse(MouseEventType::Release, point.x, point.y));
    return pressed;
}

std::vector<Jetstream::Rect> PopupFrames(LayerHost& host) {
    std::vector<Jetstream::Rect> frames;
    for (auto* child : Peek::Children(host.popups)) {
        if (child && child->visible()) {
            frames.push_back(Peek::Frame(*child));
        }
    }
    return frames;
}

struct Stage {
    LayerSlot slot;
    LayerHost host;

    Stage(Sakura::Component& content, Jetstream::Rect rect) {
        slot.hold(content, rect);
        host.setLayers({&slot});
    }

    void place(const Sakura::Context& ctx, Jetstream::Rect bounds = kWide) {
        host.place(ctx, bounds);
    }
};

struct Mailbox {
    TestSupport::SettingsSandbox sandbox{"sakura-views"};
    DefaultCompositorState state;
    DefaultCompositorCallbacks callbacks;
    Home::Gallery gallery;
    std::vector<Mail> mails;

    Mailbox() {
        sandbox.require();
        callbacks.enqueueMail = [this](Mail&& mail) {
            mails.push_back(std::move(mail));
        };
        refreshRegistry();
    }

    void refreshRegistry() {
        state.registry.stale = true;
        GalleryActions(state, gallery).refreshRegistry();
    }

    PresenterContext context() const {
        return {state, callbacks};
    }

    template<typename T>
    const T* last() const {
        for (auto it = mails.rbegin(); it != mails.rend(); ++it) {
            if (const auto* mail = it->getIf<T>()) {
                return mail;
            }
        }
        return nullptr;
    }

    template<typename T>
    U64 count() const {
        U64 total = 0;
        for (const auto& mail : mails) {
            total += mail.is<T>() ? 1 : 0;
        }
        return total;
    }
};

template<typename Update>
bool Settles(Frames& frames, Update update) {
    if (!frames.settle(update)) {
        return false;
    }
    for (U64 frame = 0; frame < 3; ++frame) {
        if (!frames.run(update).clean()) {
            return false;
        }
    }
    return true;
}

Sakura::Text* MenuLabel(LayerHost& host, const std::string& label) {
    return ShownText(host.popups, label);
}

bool ClickMenu(LayerHost& host, const std::string& label) {
    auto* entry = MenuLabel(host, label);
    if (!entry) {
        return false;
    }
    const auto point = Center(*entry);
    host.click(point.x, point.y);
    return true;
}

struct TitleRig {
    Scene scene{{0.0f, 0.0f, 1200.0f, 800.0f}};
    WorkspaceShellView shell;
    Probe a;
    Probe b;
    LayerSlot slot;
    Sakura::ModalLayer prompt;
    LayerHost host;
    TitlebarView::Config config;
    std::vector<TitlebarView::Action> actions;
    std::vector<std::pair<TitlebarView::TabAction, std::string>> tabActions;
    std::vector<U8> presses;

    TitleRig() {
        config = {
            .onAction = [this](TitlebarView::Action action) {
                actions.push_back(action);
            },
            .onTabAction = [this](TitlebarView::TabAction action, const std::string& flowgraph) {
                tabActions.emplace_back(action, flowgraph);
            },
            .onBarPress = [this](U8 clicks) {
                presses.push_back(clicks);
            },
        };
        update();
        slot.hold(shell.component(), bounds());
        host.setLayers({&slot, &prompt});
        place();
    }

    static Jetstream::Rect bounds() {
        return {0.0f, 0.0f, 1200.0f, 800.0f};
    }

    void update() {
        shell.updateTitlebar(config);
        shell.updatePanes({
            .panes = {
                {.id = "a", .title = "Alpha", .group = "main", .icon = ICON_LC_WORKFLOW, .content = &a},
                {.id = "b", .title = "Beta", .group = "main", .icon = ICON_LC_WORKFLOW, .content = &b},
            },
        });
    }

    void place() {
        host.place(scene.ctx, bounds());
    }

    Jetstream::Rect popup() {
        Jetstream::Rect first = {};
        for (const auto& frame : PopupFrames(host)) {
            if (first.width <= 0.0f || frame.x < first.x) {
                first = frame;
            }
        }
        return first;
    }

    void open(Sakura::Component& button) {
        Press(host, button);
        place();
    }

    void choose(Sakura::Component& button, const std::string& label) {
        open(button);
        REQUIRE(ClickMenu(host, label));
        place();
        if (!PopupFrames(host).empty()) {
            host.click(600.0f, 700.0f);
            place();
        }
    }

    Extent2D<F32> pill(U64 index) {
        const Jetstream::Rect leading = Peek::Frame(shell.bar().leading());
        return {leading.right() + 6.0f + 2.0f + 244.0f * static_cast<F32>(index) + 4.0f, 19.0f};
    }
};

Sakura::Component* Indicator(TitlebarView& bar, const char* icon) {
    for (auto* child : Peek::Children(bar.end())) {
        for (auto* part : Peek::Children(*child)) {
            if (auto* text = dynamic_cast<Sakura::Text*>(part); text && text->config().str == icon) {
                return child->visible() ? child : nullptr;
            }
        }
    }
    return nullptr;
}

Sakura::Component& Help(TitlebarView& bar) {
    auto* help = Indicator(bar, ICON_LC_CIRCLE_QUESTION_MARK);
    REQUIRE(help != nullptr);
    return *help;
}

std::vector<FlowgraphBlockPicker::BlockOption> Catalog() {
    return {
        {.type = "fft", .title = "FFT", .summary = "Fast Fourier transform", .category = "DSP",
         .devices = {{.device = DeviceType::CPU}, {.device = DeviceType::Metal}}},
        {.type = "filter", .title = "Filter", .summary = "FIR taps", .category = "DSP",
         .devices = {{.device = DeviceType::CPU}}},
        {.type = "file-reader", .title = "File Reader", .summary = "Reads samples from disk", .category = "IO",
         .devices = {{.device = DeviceType::CPU}}},
        {.type = "custom", .title = "Custom", .summary = "Fits spectral data", .category = "Extra",
         .devices = {{.device = DeviceType::CPU}}},
    };
}

struct PickerRig {
    struct Created {
        std::string type;
        Extent2D<F32> position;
        DeviceType device;
        RuntimeType runtime = RuntimeType::NONE;
        ProviderType provider;
    };

    static constexpr Jetstream::Rect kBounds = {0.0f, 0.0f, 1200.0f, 900.0f};

    Scene scene{kBounds};
    FlowgraphBlockPicker picker;
    Sakura::Overlay overlay;
    LayerSlot slot;
    LayerHost host;
    std::vector<Created> created;

    PickerRig() {
        slot.hold(overlay, kBounds);
        host.setLayers({&slot});
    }

    FlowgraphBlockPicker::Config config() {
        return {
            .onCreateBlock = [this](const std::string& type, Extent2D<F32> position, DeviceType device,
                                    RuntimeType runtime, ProviderType provider) {
                created.push_back({type, position, device, runtime, provider});
            },
        };
    }

    void refresh() {
        picker.update(config());
        overlay.update({.items = {{.child = &picker.component()}}});
        host.place(scene.ctx, kBounds);
    }

    Jetstream::Rect catalog() {
        const auto found = Find<Sakura::SearchCatalog>(host.popups);
        return found.empty() ? Jetstream::Rect{} : Peek::Frame(*found.front());
    }

    std::optional<Extent2D<F32>> row(const std::string& title) {
        std::optional<Jetstream::Rect> best;
        for (auto* label : Find<Sakura::Label>(host.popups)) {
            for (const auto& instance : label->config().instances) {
                if (instance.visible && instance.str == title && (!best || instance.rect.x < best->x)) {
                    best = instance.rect;
                }
            }
        }
        if (!best) {
            return std::nullopt;
        }
        return Extent2D<F32>{best->x + best->width * 0.5f, best->y + best->height * 0.5f};
    }

    std::vector<Sakura::Button*> actions() {
        return Buttons(host.popups);
    }

    void click(F32 x, F32 y, U8 clicks = 1) {
        host.send(Mouse(MouseEventType::Click, x, y, MouseButton::Left, clicks));
        host.send(Mouse(MouseEventType::Release, x, y));
    }

    void open(std::vector<FlowgraphBlockPicker::BlockOption> catalog = Catalog(),
              Extent2D<F32> position = {40.0f, 80.0f}) {
        refresh();
        picker.open(std::move(catalog), position);
        refresh();
    }

    void pick(const std::string& title, U8 clicks = 1) {
        const auto point = row(title);
        REQUIRE(point.has_value());
        click(point->x, point->y, clicks);
    }
};

struct KeyedPickerRig {
    MonoFontWindow window;
    FlowgraphBlockPicker picker;
    Sakura::Overlay overlay;
    LayerSlot slot;
    LayerHost host;
    Frames frames;
    std::vector<PickerRig::Created> created;
    bool handled = false;

    KeyedPickerRig() : frames(host, PickerRig::kBounds, MakeContext({1200.0f, 900.0f})) {
        frames.ctx.render = &window;
        slot.hold(overlay, PickerRig::kBounds);
        host.setLayers({&slot});
    }

    void update() {
        picker.update({
            .onCreateBlock = [this](const std::string& type, Extent2D<F32> position, DeviceType device,
                                    RuntimeType runtime, ProviderType provider) {
                created.push_back({type, position, device, runtime, provider});
            },
        });
        overlay.update({.items = {{.child = &picker.component()}}});
    }

    void open(Extent2D<F32> position = {7.0f, 9.0f}) {
        picker.open(Catalog(), position);
        frame();
        frame();
    }

    FrameStats frame() {
        FrameStats stats;
        window.frame([&] {
            stats = frames.run([&] {
                update();
            });
        });
        return stats;
    }

    FrameStats press(KeyCode key) {
        handled = Tap(host, key);
        return frame();
    }

    void type(const char* text) {
        Type(host, text);
        frame();
        frame();
    }

    bool settles() {
        bool settled = false;
        window.frame([&] {
            settled = Settles(frames, [&] {
                update();
            });
        });
        return settled;
    }
};

std::vector<FlowgraphBlockPicker::BlockOption> RoutedCatalog() {
    return {{
        .type = "fft",
        .title = "FFT",
        .summary = "Fast Fourier transform",
        .category = "DSP",
        .devices = {
            {.device = DeviceType::CPU, .runtime = RuntimeType::NATIVE, .provider = "generic"},
            {.device = DeviceType::Metal, .runtime = RuntimeType::MLIR, .provider = "iree"},
        },
        .device = DeviceType::Metal,
        .runtime = RuntimeType::PYTHON,
        .provider = "torch",
    }};
}

class ChromeWindow final : public SakuraTest::FakeWindow {
 public:
    ChromeWindow() {
        viewport.chrome = Render::TitlebarChrome{.integrated = true, .leadingInset = 78.0f, .height = 52.0f};
    }
};

bool Checked(LayerHost& host, const std::string& label) {
    auto* entry = MenuLabel(host, label);
    REQUIRE(entry != nullptr);
    const Jetstream::Rect row = Peek::Frame(*entry);
    const auto point = Center(*entry);
    for (const auto& menu : PopupFrames(host)) {
        if (!menu.contains(point.x, point.y)) {
            continue;
        }
        for (auto* line : Find<Sakura::Polyline>(host.popups)) {
            for (const auto& instance : line->config().instances) {
                if (instance.filled || instance.points.size() != 3) {
                    continue;
                }
                const auto& tip = instance.points[1];
                if (menu.contains(tip.x, tip.y) && tip.x > row.x && std::abs(tip.y - point.y) <= row.height * 0.5f) {
                    return true;
                }
            }
        }
    }
    return false;
}

std::string Flag(bool value) {
    return value ? "true" : "false";
}

template<typename HostType>
bool PressLabel(HostType& host, Sakura::Component& root, const std::string& label) {
    auto* text = ShownText(root, label);
    return text && Press(host, *text);
}

template<typename HostType>
bool Step(HostType& host, const Sakura::PillStepper& stepper, bool up) {
    const Jetstream::Rect frame = Peek::Frame(stepper);
    return host.click(up ? frame.right() - 17.0f : frame.x + 17.0f, frame.y + frame.height * 0.5f);
}

template<typename HostType>
void Choose(HostType& host, const Sakura::Context& ctx, Jetstream::Rect bounds, Sakura::Combo& combo, U64 option) {
    const Jetstream::Rect frame = Peek::Frame(combo);
    Press(host, combo);
    host.place(ctx, bounds);
    host.click(frame.x + frame.width * 0.5f, frame.bottom() + 8.0f + 23.0f * static_cast<F32>(option) + 11.5f);
    host.place(ctx, bounds);
}

struct ModalRig {
    Scene scene{kWide};
    Sakura::ModalLayer modal;
    LayerHost host;

    ModalRig() : host({&modal}) {}

    void show(Sakura::ModalLayer::Config config) {
        modal.update(std::move(config));
        place();
    }

    void place() {
        host.place(scene.ctx, kWide);
    }

    Sakura::Button& close() {
        return *Find<Sakura::Button>(modal).back();
    }
};

struct SettingsRig : ModalRig {
    SettingsView view;
    SettingsView::Config config;
    std::vector<std::string> calls;

    SettingsRig() {
        const auto log = [this](std::string entry) {
            calls.push_back(std::move(entry));
        };
        config.general = {
            .themes = {"Dark", "Light"},
            .currentThemeKey = "Dark",
            .renderer = "Metal",
            .backgroundParticles = true,
            .touchpadScrollSpeed = 1.0f,
            .onThemeChange = [log](const std::string& value) { log("theme:" + value); },
            .onInterfaceScaleChange = [log](F32 value) { log("scale:" + std::to_string(value)); },
            .onBackgroundParticlesChange = [log](bool value) { log("particles:" + Flag(value)); },
            .onShowTipsChange = [log](bool value) { log("tips:" + Flag(value)); },
            .onTouchpadScrollSpeedChange = [log](F32 value) { log("scroll:" + std::to_string(value)); },
        };
        config.remote = {
            .broker = {.address = "127.0.0.1", .port = 8686},
            .onCodecChange = [log](Instance::Remote::CodecType value) {
                log("codec:" + std::to_string(static_cast<U32>(value)));
            },
            .onFramerateChange = [log](U32 value) { log("fps:" + std::to_string(value)); },
            .onEncoderChange = [log](Instance::Remote::EncoderType) { log("encoder"); },
            .onMatchViewerChange = [log](bool value) { log("match:" + Flag(value)); },
            .onAudioChange = [log](bool value) { log("audio:" + Flag(value)); },
            .onTokenChange = [log](const std::string& value) { log("token:" + value); },
            .onAutoApproveChange = [log](bool value) { log("approve:" + Flag(value)); },
        };
        config.runtime = {
            .pythonCandidates = {{.label = "Homebrew", .path = "/opt/homebrew/bin/python3"}},
            .onPythonPathChange = [log](const std::string& value) { log("python:" + value); },
            .onDependencyPolicyChange = [log](const std::string& value) { log("policy:" + value); },
            .onOpenPythonEnvironmentCache = [log] { log("cache"); },
            .onBrowsePythonPath = [log](const std::string& current, std::function<void(std::string)> onSelect) {
                log("browse:" + current);
                onSelect("/custom/python");
            },
        };
        config.registry = {
            .domains = {{.domain = "core", .blocks = {"FFT", "Filter"}}, {.domain = "dsp", .blocks = {"Window"}}},
            .plugins = {
                {
                    .id = "alpha",
                    .name = "Alpha",
                    .version = "1.0",
                    .status = {.label = "Loaded", .tone = StatusBadge::Tone::Success},
                    .path = "/plugins/alpha",
                },
                {
                    .id = "beta",
                    .name = "Beta",
                    .status = {.label = "Loaded for this run", .tone = StatusBadge::Tone::Success},
                    .path = "/plugins/beta.cep",
                    .temporary = true,
                },
            },
            .onNavigate = [log](RegistryPage page, const std::string& plugin) {
                log("nav:" + std::to_string(static_cast<int>(page)) + ":" + plugin);
            },
            .onBrowse = [log](const std::string& current, std::function<void(std::string)> onSelect) {
                log("browse-plugin:" + current);
                onSelect("/plugins/gamma.cep");
            },
            .onRegister = [log](const std::string& path) { log("register:" + path); },
            .onRemovePlugin = [log](const std::string& id) { log("remove:" + id); },
            .onReloadPlugin = [log](const std::string& id) { log("reload:" + id); },
            .onUpdatePlugin = [log](const std::string& id) { log("update:" + id); },
            .onUpdatePolicyChange = [log](const std::string& value) { log("updates:" + value); },
            .onBrowsePlugins = [log]() { log("browse-plugins"); },
        };
        config.developer = {
            .timingEnabled = true,
            .logLevel = 2,
            .onTimingEnabledChange = [log](bool value) { log("timing:" + Flag(value)); },
            .onRenderStatsEnabledChange = [log](bool value) { log("render:" + Flag(value)); },
            .onLogLevelChange = [log](int value) { log("log:" + std::to_string(value)); },
        };
        config.about = {
            .updateSupported = true,
            .updateUpToDate = true,
            .infoTables = {{.title = "Display", .rows = {{"Viewport", "GLFW"}, {"Scale", "2.0"}}}},
            .onCheckForUpdates = [log] { log("check"); },
            .onDownloadUpdate = [log] { log("download"); },
            .onApplyUpdate = [log] { log("apply"); },
            .onSendFeedback = [log] { log("feedback"); },
        };
        config.legal = {.onViewFullLicenses = [log] { log("licenses"); }};
        config.maps = {
            .cacheAvailable = true,
            .cacheBytes = 2500000,
            .onHighResolutionChange = [log](bool value) { log("hires:" + Flag(value)); },
            .onClearCache = [log] { log("clear"); },
            .onRenderingChange = [log](const Render::Components::MapRenderingOptions& value) {
                log("rendering:" + Flag(value.roads) + Flag(value.buildings) + Flag(value.buildingOutlines));
            },
        };
        config.onSectionChange = [log](SettingsSection section) {
            log("section:" + std::to_string(static_cast<I32>(section)));
        };
    }

    void show(SettingsSection section, Extent2D<F32> size = {1200.0f, 900.0f}) {
        config.section = section;
        view.update(config);
        ModalRig::show({.content = &view.component(), .size = size});
    }

    std::vector<Sakura::Combo*> combos() {
        return Find<Sakura::Combo>(view.component());
    }

    void choose(U64 combo, U64 option) {
        Choose(host, scene.ctx, kWide, *combos().at(combo), option);
    }
};

FilePickerView::Config PickerState(Mailbox& mailbox, FilePickerMode mode, std::string directory) {
    auto& picker = mailbox.state.filePicker;
    picker.active = true;
    picker.generation = 7;
    picker.mode = mode;
    picker.root = "/srv/flows";
    picker.directory = std::move(directory);
    picker.extensions = {"yml"};
    picker.entries = {
        {.name = "sub", .path = picker.directory + "/sub", .directory = true},
        {.name = "a.yml", .path = picker.directory + "/a.yml"},
    };
    return FilePickerPresenter(mailbox.context()).build();
}

struct KeyedModalRig {
    MonoFontWindow window;
    Sakura::ModalLayer modal;
    LayerHost host;
    Frames frames;
    std::function<void()> update = [] {};

    KeyedModalRig() : host({&modal}), frames(host, kWide, MakeContext({kWide.width, kWide.height})) {
        frames.ctx.palette = DistinctPalette();
        frames.ctx.render = &window;
    }

    FrameStats frame() {
        FrameStats stats;
        window.frame([&] {
            stats = frames.run(update);
        });
        return stats;
    }

    bool settles() {
        bool settled = false;
        window.frame([&] {
            settled = Settles(frames, update);
        });
        return settled;
    }

    FrameStats move(Extent2D<F32> point) {
        host.send(Mouse(MouseEventType::Move, point.x, point.y));
        return frame();
    }

    FrameStats click(Extent2D<F32> point, U8 clicks = 1) {
        host.send(Mouse(MouseEventType::Click, point.x, point.y, MouseButton::Left, clicks));
        host.send(Mouse(MouseEventType::Release, point.x, point.y));
        ClickFocus(host, point);
        return frame();
    }

    FrameStats press(KeyCode key) {
        Tap(host, key);
        return frame();
    }

    FrameStats type(const char* text) {
        Type(host, text);
        return frame();
    }
};

template<typename HostType, typename Step>
void CheckHover(HostType& host, Step step, const Sakura::Component& target, Extent2D<F32> away) {
    const auto inside = Center(target);
    host.send(Mouse(MouseEventType::Move, inside.x, inside.y));
    CHECK(RepaintOnly(step()));
    CHECK(step().clean());
    host.send(Mouse(MouseEventType::Move, inside.x + 1.0f, inside.y + 1.0f));
    CHECK(step().clean());
    host.send(Mouse(MouseEventType::Move, away.x, away.y));
    CHECK(RepaintOnly(step()));
    CHECK(step().clean());
}

}  // namespace

TEST_CASE("Title row places the wordmark after the inset, the pills after it, and the plus after the last pill",
          "[core][sakura][views]") {
    TitleRig rig;
    const auto wordmark = Peek::Frame(rig.shell.bar().leading());
    CHECK(wordmark.x == 6.0f);
    CHECK(wordmark.y == 6.0f);
    CHECK(wordmark.height == 28.0f);
    CHECK(wordmark.width > 40.0f);
    const auto markTexts = Find<Sakura::Text>(rig.shell.bar().leading());
    REQUIRE(markTexts.size() == 1);
    CHECK(markTexts.front()->config().emboss == TitlebarView::WordmarkEmboss);
    const F32 plusX = wordmark.right() + 6.0f + 2.0f * 240.0f + 4.0f + 4.0f + 6.0f;
    CHECK(Peek::Frame(rig.shell.bar().trailing()) == Jetstream::Rect{plusX, 6.0f, 28.0f, 28.0f});
    CHECK(rig.b.laidFrame == Jetstream::Rect{0.0f, 32.0f, 1200.0f, 768.0f});

    rig.config.leadingInset = 81.0f;
    rig.config.height = 52.0f;
    rig.update();
    rig.place();
    CHECK(Peek::Frame(rig.shell.bar().leading()).x == 87.0f);
    CHECK(Peek::Frame(rig.shell.bar().leading()).y == 13.0f);
    CHECK(Peek::Frame(rig.shell.bar().trailing()) == Jetstream::Rect{plusX + 81.0f, 13.0f, 28.0f, 28.0f});
    CHECK(rig.b.laidFrame == Jetstream::Rect{0.0f, 46.0f, 1200.0f, 754.0f});

    rig.config.height = 32.0f;
    rig.update();
    rig.place();
    CHECK(rig.shell.bar().height() == 32.0f);
    CHECK(rig.b.laidFrame.y == 26.0f);

    rig.config.height = 0.0f;
    rig.update();
    rig.place();
    CHECK(rig.shell.bar().height() == TitlebarView::MinimumHeight);
    CHECK(rig.b.laidFrame.y == 32.0f);
}

TEST_CASE("Titlebar trailing inset preserves padding and native window controls",
          "[core][sakura][views]") {
    TitleRig rig;
    CHECK(rig.shell.bar().trailingInset() == TitlebarView::TrailingInset);

    rig.config.trailingInset = 138.0f;
    rig.update();
    CHECK(rig.shell.bar().trailingInset() == 138.0f);

    rig.config.trailingInset = 0.0f;
    rig.update();
    CHECK(rig.shell.bar().trailingInset() == TitlebarView::TrailingInset);
}

TEST_CASE("Clicking a pill activates its flowgraph and empty title row space reports presses",
          "[core][sakura][views]") {
    TitleRig rig;
    const auto first = rig.pill(0);
    rig.host.click(first.x, first.y);
    rig.place();
    CHECK(rig.a.layouts == 1);
    CHECK(rig.presses.empty());

    rig.host.send(Mouse(MouseEventType::Click, 900.0f, 19.0f, MouseButton::Left, 1));
    rig.host.send(Mouse(MouseEventType::Release, 900.0f, 19.0f));
    rig.host.send(Mouse(MouseEventType::Click, 900.0f, 19.0f, MouseButton::Left, 2));
    rig.host.send(Mouse(MouseEventType::Release, 900.0f, 19.0f));
    CHECK(rig.presses == std::vector<U8>{1, 2});
    CHECK(rig.actions.empty());
}

TEST_CASE("Wordmark menu entries emit their actions and the update entry follows the update state",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    TitleRig rig;
    auto& wordmark = rig.shell.bar().leading();

    for (const char* label :
         {"About CyberEther", "What's New", "Check for Updates", "Settings", "Send Feedback", "Quit CyberEther"}) {
        CAPTURE(label);
        rig.choose(wordmark, label);
    }
    CHECK(rig.actions == std::vector<Action>{Action::About, Action::WhatsNew, Action::CheckForUpdates,
                                             Action::Settings, Action::SendFeedback, Action::Quit});

    rig.actions.clear();
    rig.config.updateAvailable = true;
    rig.update();
    rig.choose(wordmark, "Update Available");
    rig.config.updateAvailable = false;
    rig.config.updateReady = true;
    rig.update();
    rig.choose(wordmark, "Update Ready");
    CHECK(rig.actions == std::vector<Action>{Action::OpenUpdateModal, Action::OpenUpdateModal});
}

TEST_CASE("Wordmark help submenu opens each link", "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    TitleRig rig;
    auto& wordmark = rig.shell.bar().leading();
    for (const char* label : {"Getting Started", "Documentation", "Repository", "Report Issue", "Luigi's Twitter"}) {
        CAPTURE(label);
        rig.open(wordmark);
        const auto menu = rig.popup();
        REQUIRE(ClickMenu(rig.host, "Help"));
        rig.place();
        Jetstream::Rect submenu = {};
        for (const auto& frame : PopupFrames(rig.host)) {
            if (frame.x > submenu.x) {
                submenu = frame;
            }
        }
        REQUIRE(submenu.x > menu.x);
        REQUIRE(ClickMenu(rig.host, label));
        rig.place();
        CHECK(PopupFrames(rig.host).empty());
    }
    CHECK(rig.actions == std::vector<Action>{Action::GettingStarted, Action::Documentation, Action::OpenRepository,
                                             Action::ReportIssue, Action::OpenTwitter});
}

TEST_CASE("Wordmark developer submenu toggles timing, opens tools, and picks a log level",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    TitleRig rig;
    std::vector<I32> levels;
    rig.config.onLogLevel = [&](I32 level) {
        levels.push_back(level);
    };
    rig.update();
    auto& wordmark = rig.shell.bar().leading();
    const auto rightmost = [&] {
        Jetstream::Rect found = {};
        for (const auto& frame : PopupFrames(rig.host)) {
            if (frame.x > found.x) {
                found = frame;
            }
        }
        return found;
    };
    const auto developer = [&] {
        rig.open(wordmark);
        const auto menu = rig.popup();
        REQUIRE(ClickMenu(rig.host, "Developer"));
        rig.place();
        const auto submenu = rightmost();
        REQUIRE(submenu.x > menu.x);
        return submenu;
    };
    for (const char* label : {"Show Timing", "Show Render Stats", "Show Benchmarks", "Reload Plugins",
                              "Open In Settings"}) {
        CAPTURE(label);
        developer();
        REQUIRE(ClickMenu(rig.host, label));
        rig.place();
        CHECK(PopupFrames(rig.host).empty());
    }
    CHECK(rig.actions == std::vector<Action>{Action::ToggleTiming, Action::ToggleRenderStats, Action::ShowBenchmarks,
                                             Action::ReloadPlugins, Action::OpenDeveloperSettings});

    const auto submenu = developer();
    CHECK(MenuLabel(rig.host, Sakura::Shortcuts::Label(Sakura::Shortcuts::Modifier::PrimaryAlt, "T")) != nullptr);
    CHECK(MenuLabel(rig.host, Sakura::Shortcuts::Label(Sakura::Shortcuts::Modifier::PrimaryAlt, "R")) != nullptr);
    REQUIRE(ClickMenu(rig.host, "Log Level"));
    rig.place();
    const auto logLevels = rightmost();
    REQUIRE(logLevels.x > submenu.x);
    REQUIRE(ClickMenu(rig.host, "Debug"));
    rig.place();
    CHECK(levels == std::vector<I32>{3});
}

TEST_CASE("Plus button opens a new tab without a menu", "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    TitleRig rig;
    rig.open(rig.shell.bar().trailing());
    CHECK(PopupFrames(rig.host).empty());
    CHECK(rig.actions == std::vector<Action>{Action::NewTab});
}

TEST_CASE("Start tab shows the welcome screen in a fixed tile and activates on request",
          "[core][sakura][views]") {
    TitleRig rig;
    StartTabView start;
    U64 closes = 0;
    U64 opened = 0;
    const auto show = [&](std::optional<std::string> activate) {
        start.update({
            .welcome = {.onNewFlowgraph = [&]() {
                ++opened;
            }},
            .onClose = [&]() {
                ++closes;
            },
        });
        rig.shell.updatePanes({
            .panes = {
                {.id = "a", .title = "Alpha", .group = "main", .content = &rig.a},
                {.id = "b", .title = "Beta", .group = "main", .content = &rig.b},
                start.pane(),
            },
            .activate = std::move(activate),
        });
        rig.place();
    };

    const auto pane = start.pane();
    CHECK(pane.id == StartTabView::PaneId);
    CHECK(pane.title == "New Tab");
    REQUIRE(pane.content);
    CHECK(dynamic_cast<SidebarTiles*>(pane.content) != nullptr);

    show(std::nullopt);
    CHECK_FALSE(rig.a.visible());
    CHECK_FALSE(rig.b.visible());
    CHECK(pane.content->visible());

    bool welcome = false;
    std::vector<Sakura::Component*> pending = {pane.content};
    while (!pending.empty()) {
        auto* component = pending.back();
        pending.pop_back();
        if (auto* text = dynamic_cast<Sakura::Text*>(component)) {
            welcome = welcome || text->config().str == "CyberEther";
        }
        for (auto* child : Peek::Children(*component)) {
            pending.push_back(child);
        }
    }
    CHECK(welcome);

    rig.host.click(rig.pill(0).x, rig.pill(0).y);
    show(std::nullopt);
    CHECK(rig.a.visible());
    CHECK_FALSE(pane.content->visible());

    show(std::string(StartTabView::PaneId));
    CHECK_FALSE(rig.a.visible());
    CHECK(pane.content->visible());

    rig.host.click(rig.pill(2).x, rig.pill(2).y, MouseButton::Right);
    rig.place();
    CHECK(PopupFrames(rig.host).empty());
    CHECK(closes == 0);
    CHECK(opened == 0);
}

TEST_CASE("Right clicking a pill opens the tab menu at the cursor acting on that flowgraph",
          "[core][sakura][views]") {
    using TabAction = TitlebarView::TabAction;
    TitleRig rig;
    const auto second = rig.pill(1);
    const auto pick = [&](const char* label) {
        CAPTURE(label);
        rig.host.click(second.x, second.y, MouseButton::Right);
        rig.place();
        REQUIRE_FALSE(PopupFrames(rig.host).empty());
        const auto menu = rig.popup();
        CHECK(menu.x == second.x);
        CHECK(menu.y == second.y);
        REQUIRE(ClickMenu(rig.host, label));
        rig.place();
        CHECK(PopupFrames(rig.host).empty());
    };
    for (const char* label : {"Save", "Save As", "Rename", "Info", "Close"}) {
        pick(label);
    }
    CHECK(rig.tabActions == std::vector<std::pair<TabAction, std::string>>{
        {TabAction::Save, "b"}, {TabAction::SaveAs, "b"}, {TabAction::Rename, "b"}, {TabAction::Info, "b"},
        {TabAction::Close, "b"}});
    CHECK(rig.presses.empty());

    rig.host.click(second.x, second.y, MouseButton::Right);
    rig.place();
    REQUIRE_FALSE(PopupFrames(rig.host).empty());
    rig.host.click(600.0f, 600.0f);
    rig.place();
    CHECK(PopupFrames(rig.host).empty());
    CHECK(rig.tabActions.size() == 5);
}

TEST_CASE("Titlebar presenter actions enqueue the matching mail", "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    Mailbox mailbox;
    mailbox.state.update.supported = true;
    auto config = TitlebarPresenter(mailbox.context()).build();
    CHECK(config.leadingInset == 0.0f);
    CHECK(config.height == 0.0f);

    config.onAction(Action::About);
    REQUIRE(mailbox.last<MailOpenModal>() != nullptr);
    CHECK(mailbox.last<MailOpenModal>()->content == ModalContent::About);
    config.onAction(Action::WhatsNew);
    REQUIRE(mailbox.last<MailOpenOnboarding>() != nullptr);
    config.onAction(Action::Settings);
    REQUIRE(mailbox.last<MailOpenSettings>() != nullptr);
    CHECK(mailbox.last<MailOpenSettings>()->section == SettingsSection::General);
    config.onAction(Action::CheckForUpdates);
    CHECK(mailbox.last<MailOpenSettings>()->section == SettingsSection::About);
    CHECK(mailbox.count<MailCheckForUpdates>() == 1);
    config.onAction(Action::RemoteStreaming);
    CHECK(mailbox.count<MailOpenStartTab>() == 1);
    config.onAction(Action::SendFeedback);
    CHECK(mailbox.last<MailOpenModal>()->content == ModalContent::Feedback);
    config.onAction(Action::Documentation);
    REQUIRE(mailbox.last<MailOpenDocs>() != nullptr);
    CHECK(mailbox.last<MailOpenDocs>()->page.empty());
    config.onAction(Action::GettingStarted);
    CHECK(mailbox.last<MailOpenDocs>()->page == "quick-start");
    config.onAction(Action::OpenFlowgraph);
    config.onAction(Action::Quit);
    CHECK(mailbox.count<MailOpenFlowgraph>() == 1);
    CHECK(mailbox.count<MailQuit>() == 1);

    config.onAction(Action::SaveFlowgraph);
    config.onAction(Action::CloseFlowgraph);
    CHECK(mailbox.count<MailNotify>() == 2);
    CHECK(mailbox.count<MailSaveFlowgraph>() == 0);

    mailbox.state.flowgraph.items["a"] = std::make_shared<Flowgraph>();
    mailbox.state.interface.focusedFlowgraph = "a";
    config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::SaveFlowgraph);
    REQUIRE(mailbox.last<MailSaveFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailSaveFlowgraph>()->flowgraph == "a");
    config.onAction(Action::ShowFlowgraphInfo);
    CHECK(mailbox.last<MailOpenModal>()->content == ModalContent::FlowgraphInfo);
    CHECK(mailbox.last<MailOpenModal>()->flowgraph == std::optional<std::string>("a"));

    config.onBarPress(1);
    config.onBarPress(2);
}

TEST_CASE("Titlebar presenter close action targets the start tab while it is the focused pane",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    Mailbox mailbox;
    mailbox.state.flowgraph.items["a"] = std::make_shared<Flowgraph>();
    mailbox.state.interface.focusedFlowgraph = "a";
    mailbox.state.interface.startTab = true;
    mailbox.state.interface.focusedTab = WorkspaceTab::Start;
    auto config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::CloseFlowgraph);
    CHECK(mailbox.count<MailCloseStartTab>() == 1);
    CHECK(mailbox.count<MailCloseFlowgraph>() == 0);

    mailbox.state.interface.focusedTab.reset();
    config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::CloseFlowgraph);
    REQUIRE(mailbox.last<MailCloseFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailCloseFlowgraph>()->flowgraph == "a");
}

TEST_CASE("Titlebar close action closes the focused terminal tab and a start tab beside it can close",
          "[core][sakura][views][terminal]") {
    using Action = TitlebarView::Action;
    Mailbox mailbox;
    mailbox.state.flowgraph.items["a"] = std::make_shared<Flowgraph>();
    mailbox.state.interface.focusedFlowgraph = "a";
    mailbox.state.terminal.tabs[4] = TileMeta{.pane = "terminal:1"};
    mailbox.state.terminal.focused = 4;
    TitlebarPresenter(mailbox.context()).build().onAction(Action::CloseFlowgraph);
    REQUIRE(mailbox.last<MailCloseTerminalTab>() != nullptr);
    CHECK(mailbox.last<MailCloseTerminalTab>()->tab == 4);
    CHECK(mailbox.count<MailCloseFlowgraph>() == 0);

    mailbox.state.terminal.focused.reset();
    TitlebarPresenter(mailbox.context()).build().onAction(Action::CloseFlowgraph);
    REQUIRE(mailbox.last<MailCloseFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailCloseFlowgraph>()->flowgraph == "a");

    mailbox.state.flowgraph.items.clear();
    mailbox.state.interface.startTab = true;
    auto start = StartTabPresenter(mailbox.context()).build();
    REQUIRE(start.has_value());
    CHECK(start->closable);
    mailbox.state.terminal.tabs.clear();
    start = StartTabPresenter(mailbox.context()).build();
    REQUIRE(start.has_value());
    CHECK_FALSE(start->closable);
}

TEST_CASE("Titlebar presenter save and info shortcuts skip the flowgraph hidden behind a focused tab",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    Mailbox mailbox;
    mailbox.state.flowgraph.items["a"] = std::make_shared<Flowgraph>();
    mailbox.state.interface.focusedFlowgraph = "a";

    const auto check = [&](bool startTab, bool settingsTab) {
        mailbox.mails.clear();
        mailbox.state.interface.startTab = startTab;
        mailbox.state.interface.settingsTab = settingsTab;
        mailbox.state.interface.focusedTab.reset();
        if (startTab) {
            mailbox.state.interface.focusedTab = WorkspaceTab::Start;
        }
        if (settingsTab) {
            mailbox.state.interface.focusedTab = WorkspaceTab::Settings;
        }
        auto config = TitlebarPresenter(mailbox.context()).build();
        config.onAction(Action::SaveFlowgraph);
        config.onAction(Action::ShowFlowgraphInfo);
        CHECK(mailbox.count<MailSaveFlowgraph>() == 0);
        CHECK(mailbox.count<MailOpenModal>() == 0);
        CHECK(mailbox.count<MailNotify>() == 2);
        config.onAction(Action::CloseFlowgraph);
        CHECK(mailbox.count<MailCloseFlowgraph>() == 0);
        CHECK(mailbox.count<MailCloseStartTab>() == (startTab ? 1 : 0));
        CHECK(mailbox.count<MailCloseSettings>() == (settingsTab ? 1 : 0));
    };
    check(true, false);
    check(false, true);

    mailbox.mails.clear();
    mailbox.state.interface.focusedTab.reset();
    auto config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::SaveFlowgraph);
    config.onAction(Action::ShowFlowgraphInfo);
    REQUIRE(mailbox.last<MailSaveFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailSaveFlowgraph>()->flowgraph == "a");
    REQUIRE(mailbox.last<MailOpenModal>() != nullptr);
    CHECK(mailbox.last<MailOpenModal>()->flowgraph == std::optional<std::string>("a"));
}

TEST_CASE("Titlebar presenter reports the assistant working only while its chat is hidden",
          "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.agent.settings.enabled = true;
    auto config = TitlebarPresenter(mailbox.context()).build();
    CHECK_FALSE(config.agentUnread);
    CHECK_FALSE(config.agentWorking);

    mailbox.state.agent.ui.unread = true;
    CHECK(TitlebarPresenter(mailbox.context()).build().agentUnread);
    mailbox.state.agent.ui.unread = false;

    mailbox.state.agent.chat.conversation.streaming = true;
    mailbox.state.agent.ui.visible = false;
    CHECK(TitlebarPresenter(mailbox.context()).build().agentWorking);
    mailbox.state.agent.ui.visible = true;
    CHECK_FALSE(TitlebarPresenter(mailbox.context()).build().agentWorking);
    mailbox.state.agent.chat.conversation.streaming = false;
    mailbox.state.agent.ui.visible = false;
    CHECK_FALSE(TitlebarPresenter(mailbox.context()).build().agentWorking);
}

TEST_CASE("Titlebar swaps the assistant button for a pill while working or unread",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    TitleRig rig;
    const auto refresh = [&] {
        rig.update();
        rig.place();
    };
    const auto wand = [&]() -> Sakura::PillButton* {
        for (auto* button : Find<Sakura::PillButton>(rig.shell.bar().end())) {
            for (auto* text : Find<Sakura::Text>(*button)) {
                if (text->config().str == ICON_LC_WAND_SPARKLES) {
                    return button;
                }
            }
        }
        return nullptr;
    };
    const auto pill = [&]() -> Sakura::AssistantPill* {
        const auto pills = Find<Sakura::AssistantPill>(rig.shell.bar().end());
        return pills.size() == 1 ? pills.front() : nullptr;
    };
    const auto labeled = [&](Sakura::Component& root, const std::string& str) {
        for (auto* text : Find<Sakura::Text>(root)) {
            if (text->config().str == str) {
                return true;
            }
        }
        return false;
    };

    rig.config.intelligenceEnabled = true;
    refresh();
    REQUIRE(wand() != nullptr);
    CHECK(pill() == nullptr);
    CHECK(labeled(*wand(), ICON_LC_WAND_SPARKLES));
    for (auto* text : Find<Sakura::Text>(*wand())) {
        CHECK(text->config().colorKey == "text_secondary");
    }

    rig.config.agentUnread = true;
    refresh();
    CHECK(wand() == nullptr);
    REQUIRE(pill() != nullptr);
    CHECK(labeled(*pill(), "New reply"));
    CHECK(labeled(*pill(), ICON_LC_WAND_SPARKLES));
    const auto help = Peek::Frame(Help(rig.shell.bar()));
    CHECK(std::abs(Peek::Frame(*pill()).right() + TitlebarView::IndicatorGap - help.x) <= 0.5f);
    CHECK(Press(rig.host, *pill()));
    CHECK(rig.actions == std::vector<Action>{Action::ToggleAgent});

    rig.config.agentWorking = true;
    refresh();
    REQUIRE(pill() != nullptr);
    CHECK(labeled(*pill(), "Working"));
    CHECK_FALSE(labeled(*pill(), "New reply"));

    rig.config.agentUnread = false;
    refresh();
    REQUIRE(pill() != nullptr);
    CHECK(labeled(*pill(), "Working"));

    rig.config.voice = TitlebarView::VoiceIndicator{.phase = TitlebarView::VoiceIndicator::Phase::Listening};
    refresh();
    CHECK(pill() == nullptr);
    CHECK(wand() == nullptr);
    CHECK(Find<Sakura::Voice>(rig.shell.bar().end()).size() == 1);

    rig.config.voice.reset();
    rig.config.agentWorking = false;
    refresh();
    CHECK(pill() == nullptr);
    CHECK(wand() != nullptr);

    rig.config.intelligenceEnabled = false;
    rig.config.agentUnread = true;
    refresh();
    CHECK(pill() == nullptr);
    CHECK(wand() == nullptr);
}

TEST_CASE("Titlebar presenter tab actions target the chosen flowgraph",
          "[core][sakura][views]") {
    using TabAction = TitlebarView::TabAction;
    Mailbox mailbox;
    mailbox.state.interface.focusedFlowgraph = "a";
    auto config = TitlebarPresenter(mailbox.context()).build();

    config.onTabAction(TabAction::Save, "b");
    REQUIRE(mailbox.last<MailSaveFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailSaveFlowgraph>()->flowgraph == "b");
    CHECK_FALSE(mailbox.last<MailSaveFlowgraph>()->pick);
    config.onTabAction(TabAction::SaveAs, "b");
    REQUIRE(mailbox.last<MailSaveFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailSaveFlowgraph>()->flowgraph == "b");
    CHECK(mailbox.last<MailSaveFlowgraph>()->pick);
    config.onTabAction(TabAction::Rename, "b");
    CHECK(mailbox.last<MailOpenModal>()->content == ModalContent::FlowgraphInfo);
    CHECK(mailbox.last<MailOpenModal>()->flowgraph == std::optional<std::string>("b"));
    config.onTabAction(TabAction::Close, "b");
    REQUIRE(mailbox.last<MailCloseFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailCloseFlowgraph>()->flowgraph == "b");
}

TEST_CASE("Titlebar presenter open terminal action opens a terminal in the active flowgraph folder",
          "[core][sakura][views][terminal]") {
    using Action = TitlebarView::Action;
    Mailbox mailbox;
    auto config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::OpenTerminal);
    if (!TerminalSession::Supported()) {
        CHECK(mailbox.mails.empty());
        SKIP("The integrated terminal is not available in this build.");
    }
    REQUIRE(mailbox.count<MailOpenTerminal>() == 1);
    CHECK(mailbox.last<MailOpenTerminal>()->flowgraph.empty());
    CHECK_FALSE(mailbox.last<MailOpenTerminal>()->tile);

    mailbox.state.flowgraph.items["a"] = std::make_shared<Flowgraph>();
    mailbox.state.interface.focusedFlowgraph = "a";
    config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::OpenTerminal);
    REQUIRE(mailbox.count<MailOpenTerminal>() == 2);
    CHECK(mailbox.last<MailOpenTerminal>()->flowgraph == "a");
    CHECK(mailbox.last<MailOpenTerminal>()->tile);

    mailbox.state.terminal.items[1] = {.tab = 1};
    mailbox.state.terminal.tabs[1] = TileMeta{.pane = "terminal:1"};
    mailbox.state.terminal.focused = 1;
    config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::OpenTerminal);
    REQUIRE(mailbox.count<MailOpenTerminal>() == 3);
    CHECK(mailbox.last<MailOpenTerminal>()->flowgraph.empty());
    CHECK_FALSE(mailbox.last<MailOpenTerminal>()->tile);
    CHECK(mailbox.mails.size() == 3);
}

TEST_CASE("Titlebar terminal button sits between the assistant and help buttons and opens a terminal",
          "[core][sakura][views][terminal]") {
    using Action = TitlebarView::Action;
    Mailbox mailbox;
    CHECK(TitlebarPresenter(mailbox.context()).build().terminalEnabled == TerminalSession::Supported());

    TitleRig rig;
    CHECK(Indicator(rig.shell.bar(), ICON_LC_SQUARE_TERMINAL) == nullptr);

    rig.config.intelligenceEnabled = true;
    rig.config.terminalEnabled = true;
    rig.update();
    rig.place();
    auto* assistant = Indicator(rig.shell.bar(), ICON_LC_WAND_SPARKLES);
    auto* terminal = Indicator(rig.shell.bar(), ICON_LC_SQUARE_TERMINAL);
    REQUIRE(assistant != nullptr);
    REQUIRE(terminal != nullptr);
    const auto help = Peek::Frame(Help(rig.shell.bar()));
    CHECK(Peek::Frame(*assistant).right() <= Peek::Frame(*terminal).x);
    CHECK(Peek::Frame(*terminal).right() <= help.x);

    CHECK(Press(rig.host, *terminal));
    CHECK(rig.actions == std::vector<Action>{Action::OpenTerminal});
}

TEST_CASE("Terminal tabs in the title row open no tab menu while flowgraph tabs still do",
          "[core][sakura][views][terminal]") {
    TitleRig rig;
    Probe terminal;
    rig.shell.updatePanes({
        .panes = {
            {.id = "a", .title = "Alpha", .group = "main", .icon = ICON_LC_WORKFLOW, .content = &rig.a},
            {.id = "terminals:1", .title = "Terminal", .group = TerminalView::Group, .icon = ICON_LC_SQUARE_TERMINAL,
             .content = &terminal},
        },
    });
    rig.place();

    const auto shell = rig.pill(1);
    rig.host.click(shell.x, shell.y, MouseButton::Right);
    rig.place();
    CHECK(PopupFrames(rig.host).empty());

    const auto flowgraph = rig.pill(0);
    rig.host.click(flowgraph.x, flowgraph.y, MouseButton::Right);
    rig.place();
    CHECK_FALSE(PopupFrames(rig.host).empty());
    REQUIRE(ClickMenu(rig.host, "Save"));
    rig.place();
    CHECK(rig.tabActions == std::vector<std::pair<TitlebarView::TabAction, std::string>>{
        {TitlebarView::TabAction::Save, "a"}});
}

TEST_CASE("A retired terminal view drops its screen and callbacks before its dock lets go of it",
          "[core][sakura][views][terminal]") {
    const auto ctx = MakeContext({800.0f, 600.0f});
    const Jetstream::Rect bounds = {0.0f, 0.0f, 800.0f, 600.0f};
    Sakura::Terminal::Screen screen;
    screen.columns = 40;
    screen.rows = 8;
    screen.lines.resize(8);
    screen.scrollTotal = 8;
    screen.mouseTracking = true;
    std::vector<MouseEventType> pointers;
    TerminalView view;
    view.update({
        .id = "terminal:1",
        .title = "Terminal",
        .terminal = {
            .id = "terminal:1",
            .screen = &screen,
            .revision = 1,
            .onPointer = [&](const MouseEvent& event) { pointers.push_back(event.type); },
        },
    });
    Sakura::Dock dock;
    Host host(dock);
    dock.update({.accepts = TerminalView::Group, .panes = {view.pane()}, .loneHeader = true});
    host.place(ctx, bounds);
    host.send(Mouse(MouseEventType::Click, 400.0f, 400.0f));
    REQUIRE(pointers == std::vector<MouseEventType>{MouseEventType::Click});

    view.retire();
    dock.update({.accepts = TerminalView::Group, .loneHeader = true});
    host.place(ctx, bounds);
    CHECK(pointers == std::vector<MouseEventType>{MouseEventType::Click});
}

TEST_CASE("Titlebar presenter window presses are safe without a native titlebar", "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.system.render = std::make_shared<SakuraTest::FakeWindow>();
    const auto config = TitlebarPresenter(mailbox.context()).build();
    CHECK(config.leadingInset == 0.0f);
    CHECK(config.height == 0.0f);
    CHECK_NOTHROW(config.onBarPress(1));
    CHECK_NOTHROW(config.onBarPress(2));
    CHECK(mailbox.mails.empty());
}

TEST_CASE("Title row settles under identical updates and while a menu is open", "[core][sakura][views]") {
    TitleRig rig;
    Frames frames(rig.host, TitleRig::bounds(), rig.scene.ctx);
    const auto update = [&] {
        rig.update();
    };
    CHECK(Settles(frames, update));

    const auto second = rig.pill(1);
    rig.host.click(second.x, second.y, MouseButton::Right);
    CHECK(Settles(frames, update));
    rig.host.click(600.0f, 600.0f);
    CHECK(Settles(frames, update));

    Press(rig.host, rig.shell.bar().leading());
    CHECK(Settles(frames, update));
}

TEST_CASE("Command shortcuts emit their titlebar actions", "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    std::vector<Action> actions;
    TitlebarView bar;
    bar.update({
        .onAction = [&](Action action) {
            actions.push_back(action);
        },
    });
    Sakura::Shortcuts keys;
    keys.update({.bindings = bar.shortcuts()});
    Host host(keys);

    for (const auto key : {KeyCode::T, KeyCode::O, KeyCode::S, KeyCode::W, KeyCode::I, KeyCode::G, KeyCode::Comma}) {
        CHECK(Tap(host, key, {.control = true}));
    }
    CHECK(actions == std::vector<Action>{Action::NewTab, Action::OpenFlowgraph, Action::SaveFlowgraph,
                                         Action::CloseFlowgraph, Action::ShowFlowgraphInfo, Action::SendFeedback,
                                         Action::Settings});

    actions.clear();
    CHECK(Tap(host, KeyCode::GraveAccent, {.control = true}));
    CHECK_FALSE(Tap(host, KeyCode::GraveAccent, {.super = true}));
    CHECK_FALSE(Tap(host, KeyCode::GraveAccent, {.control = true, .super = true}));
    CHECK(Tap(host, KeyCode::F1));
    CHECK_FALSE(Tap(host, KeyCode::F1, {.control = true}));
    CHECK_FALSE(Tap(host, KeyCode::Slash, {.shift = true, .super = true}));
    CHECK(actions == std::vector<Action>{Action::OpenTerminal, Action::Documentation});

    actions.clear();
    CHECK(Tap(host, KeyCode::T, {.super = true}));
    CHECK(Tap(host, KeyCode::Comma, {.super = true}));
    CHECK(actions == std::vector<Action>{Action::NewTab, Action::Settings});

    actions.clear();
    CHECK(Tap(host, KeyCode::Z, {.control = true}));
    CHECK(Tap(host, KeyCode::Z, {.super = true}));
    CHECK(Tap(host, KeyCode::Z, {.control = true, .shift = true}));
    CHECK(Tap(host, KeyCode::Z, {.shift = true, .super = true}));
    CHECK(Tap(host, KeyCode::Y, {.control = true}));
    CHECK(Tap(host, KeyCode::Y, {.super = true}));
    CHECK_FALSE(Tap(host, KeyCode::Z));
    CHECK_FALSE(Tap(host, KeyCode::Y, {.control = true, .shift = true}));
    CHECK(actions == std::vector<Action>{Action::Undo, Action::Undo, Action::Redo, Action::Redo, Action::Redo,
                                         Action::Redo});

    actions.clear();
    CHECK(Tap(host, KeyCode::Space));
    CHECK_FALSE(Tap(host, KeyCode::Space, {.control = true}));
    CHECK_FALSE(Tap(host, KeyCode::Space, {.shift = true}));
    CHECK(actions == std::vector<Action>{Action::TogglePause});

    actions.clear();
    CHECK(Tap(host, KeyCode::S, {.control = true, .shift = true}));
    CHECK(Tap(host, KeyCode::S, {.shift = true, .super = true}));
    CHECK(actions == std::vector<Action>{Action::SaveFlowgraphAs, Action::SaveFlowgraphAs});

    actions.clear();
    CHECK(Tap(host, KeyCode::T, {.control = true, .alt = true}));
    CHECK(Tap(host, KeyCode::T, {.alt = true, .super = true}));
    CHECK(Tap(host, KeyCode::R, {.control = true, .alt = true}));
    CHECK(Tap(host, KeyCode::R, {.alt = true, .super = true}));
    CHECK_FALSE(Tap(host, KeyCode::R, {.control = true}));
    CHECK_FALSE(Tap(host, KeyCode::R, {.alt = true}));
    CHECK_FALSE(Tap(host, KeyCode::T, {.control = true, .shift = true, .alt = true}));
    CHECK(actions == std::vector<Action>{Action::ToggleTiming, Action::ToggleTiming, Action::ReloadPlugins,
                                         Action::ReloadPlugins});

    actions.clear();
    CHECK_FALSE(Tap(host, KeyCode::N, {.control = true}));
    CHECK_FALSE(Tap(host, KeyCode::T));
    CHECK_FALSE(Tap(host, KeyCode::S, {.alt = true}));
    CHECK_FALSE(Tap(host, KeyCode::J, {.control = true}));
    CHECK_FALSE(Tap(host, KeyCode::L, {.control = true}));
    CHECK(actions.empty());

    bar.update({
        .intelligenceEnabled = true,
        .onAction = [&](Action action) {
            actions.push_back(action);
        },
    });
    keys.update({.bindings = bar.shortcuts()});
    CHECK(Tap(host, KeyCode::J, {.control = true}));
    CHECK(Tap(host, KeyCode::J, {.super = true}));
    CHECK(Tap(host, KeyCode::L, {.control = true}));
    CHECK(Tap(host, KeyCode::L, {.super = true}));
    CHECK_FALSE(Tap(host, KeyCode::L, {.control = true, .shift = true}));
    CHECK(actions == std::vector<Action>{Action::ToggleVoice, Action::ToggleVoice, Action::ToggleAgent,
                                         Action::ToggleAgent});
    CHECK(AssistantComposer::VoiceKey == KeyCode::J);
#if defined(JST_OS_MAC)
    CHECK(std::string(AssistantComposer::VoiceHint) == "Start voice (Cmd+J)");
#else
    CHECK(std::string(AssistantComposer::VoiceHint) == "Start voice (Ctrl+J)");
#endif
}

TEST_CASE("Undo, redo and pause shortcuts go to the active flowgraph and do nothing without one",
          "[core][sakura][views]") {
    Mailbox mailbox;
    const auto press = [&](TitlebarView::Action action) {
        TitlebarPresenter(mailbox.context()).build().onAction(action);
    };

    press(TitlebarView::Action::Undo);
    press(TitlebarView::Action::Redo);
    press(TitlebarView::Action::TogglePause);
    CHECK(mailbox.last<MailUndoFlowgraph>() == nullptr);
    CHECK(mailbox.last<MailRedoFlowgraph>() == nullptr);
    CHECK(mailbox.last<MailSetFlowgraphPaused>() == nullptr);

    mailbox.state.flowgraph.items["graph"] = nullptr;
    mailbox.state.interface.focusedFlowgraph = "graph";
    press(TitlebarView::Action::Undo);
    press(TitlebarView::Action::Redo);
    const auto* undo = mailbox.last<MailUndoFlowgraph>();
    const auto* redo = mailbox.last<MailRedoFlowgraph>();
    REQUIRE(undo != nullptr);
    REQUIRE(redo != nullptr);
    CHECK(undo->flowgraph == "graph");
    CHECK(redo->flowgraph == "graph");

    press(TitlebarView::Action::TogglePause);
    const auto* pause = mailbox.last<MailSetFlowgraphPaused>();
    REQUIRE(pause != nullptr);
    CHECK(pause->flowgraph == "graph");
    CHECK(pause->paused);
}

TEST_CASE("The voice shortcut starts voice when it is off and ends it when it is on", "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.agent.settings.enabled = true;
    const auto toggle = [&] {
        const auto config = TitlebarPresenter(mailbox.context()).build();
        config.onAction(TitlebarView::Action::ToggleVoice);
        const auto* mail = mailbox.last<MailSetAgentVoiceVisible>();
        REQUIRE(mail != nullptr);
        return mail->value;
    };
    CHECK(toggle());
    mailbox.state.agent.ui.voiceVisible = true;
    CHECK_FALSE(toggle());
}

TEST_CASE("Titlebar presenter uses integrated window chrome and routes bar presses to drag and zoom",
          "[core][sakura][views]") {
    Mailbox mailbox;
    const auto window = std::make_shared<ChromeWindow>();
    mailbox.state.system.render = window;
    auto config = TitlebarPresenter(mailbox.context()).build();
    CHECK(config.leadingInset == 78.0f);
    CHECK(config.height == 52.0f);

    config.onBarPress(1);
    CHECK(window->viewport.drags == 1);
    CHECK(window->viewport.zooms == 0);
    config.onBarPress(2);
    config.onBarPress(3);
    CHECK(window->viewport.drags == 1);
    CHECK(window->viewport.zooms == 2);
    CHECK(mailbox.mails.empty());

    window->viewport.chrome->integrated = false;
    config = TitlebarPresenter(mailbox.context()).build();
    CHECK(config.leadingInset == 0.0f);
    CHECK(config.height == 0.0f);
    CHECK_NOTHROW(Sakura::Titlebar::Press(nullptr, 2));
}

TEST_CASE("Titlebar presenter opens the about settings but checks for updates only when a check can start",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    Mailbox mailbox;
    const auto check = [&] {
        mailbox.mails.clear();
        TitlebarPresenter(mailbox.context()).build().onAction(Action::CheckForUpdates);
        REQUIRE(mailbox.last<MailOpenSettings>() != nullptr);
        CHECK(mailbox.last<MailOpenSettings>()->section == SettingsSection::About);
        return mailbox.count<MailCheckForUpdates>();
    };
    CHECK(check() == 0);

    auto& update = mailbox.state.update;
    update.supported = true;
    CHECK(check() == 1);
    for (bool* busy : {&update.checking, &update.available, &update.downloading, &update.ready, &update.applying}) {
        *busy = true;
        CHECK(check() == 0);
        *busy = false;
    }
    CHECK(check() == 1);
}

TEST_CASE("Titlebar presenter negates timing, forwards the log level, opens a tab, and closes the focused flowgraph",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    Mailbox mailbox;
    mailbox.state.debug.timingEnabled = true;
    auto config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::ToggleTiming);
    REQUIRE(mailbox.last<MailSetDebugTimingEnabled>() != nullptr);
    CHECK_FALSE(mailbox.last<MailSetDebugTimingEnabled>()->value);

    mailbox.state.debug.timingEnabled = false;
    config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::ToggleTiming);
    CHECK(mailbox.last<MailSetDebugTimingEnabled>()->value);

    config.onLogLevel(3);
    REQUIRE(mailbox.last<MailSetDebugLogLevel>() != nullptr);
    CHECK(mailbox.last<MailSetDebugLogLevel>()->value == 3);

    config.onAction(Action::NewTab);
    CHECK(mailbox.count<MailOpenStartTab>() == 1);

    config.onAction(Action::CloseFlowgraph);
    CHECK(mailbox.count<MailNotify>() == 1);
    CHECK(mailbox.count<MailCloseFlowgraph>() == 0);

    mailbox.state.flowgraph.items["a"] = std::make_shared<Flowgraph>();
    mailbox.state.interface.focusedFlowgraph = "a";
    config = TitlebarPresenter(mailbox.context()).build();
    config.onAction(Action::CloseFlowgraph);
    REQUIRE(mailbox.last<MailCloseFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailCloseFlowgraph>()->flowgraph == "a");
    CHECK(mailbox.count<MailNotify>() == 1);
}

TEST_CASE("Titlebar presenter tab info opens the flowgraph info of the chosen tab",
          "[core][sakura][views]") {
    using TabAction = TitlebarView::TabAction;
    Mailbox mailbox;
    mailbox.state.interface.focusedFlowgraph = "a";
    auto config = TitlebarPresenter(mailbox.context()).build();

    config.onTabAction(TabAction::Info, "b");
    REQUIRE(mailbox.mails.size() == 1);
    REQUIRE(mailbox.last<MailOpenModal>() != nullptr);
    CHECK(mailbox.last<MailOpenModal>()->content == ModalContent::FlowgraphInfo);
    CHECK(mailbox.last<MailOpenModal>()->flowgraph == std::optional<std::string>("b"));
}

TEST_CASE("Menu checkmarks follow the timing toggle and the log level",
          "[core][sakura][views]") {
    TitleRig rig;
    rig.config.debugTimingEnabled = true;
    rig.config.debugLogLevel = 2;
    rig.update();
    rig.place();
    const auto dismiss = [&] {
        rig.host.click(600.0f, 700.0f);
        rig.place();
        REQUIRE(PopupFrames(rig.host).empty());
    };
    const auto rightmost = [&] {
        Jetstream::Rect found = {};
        for (const auto& frame : PopupFrames(rig.host)) {
            if (frame.x > found.x) {
                found = frame;
            }
        }
        return found;
    };
    const auto developer = [&] {
        rig.open(rig.shell.bar().leading());
        const auto menu = rig.popup();
        REQUIRE(ClickMenu(rig.host, "Developer"));
        rig.place();
        const auto submenu = rightmost();
        REQUIRE(submenu.x > menu.x);
        std::vector<bool> checked;
        for (const char* label : {"Show Timing", "Show Benchmarks", "Reload Plugins", "Open In Settings"}) {
            checked.push_back(Checked(rig.host, label));
        }
        REQUIRE(ClickMenu(rig.host, "Log Level"));
        rig.place();
        const auto levels = rightmost();
        REQUIRE(levels.x > submenu.x);
        for (const char* label : {"Fatal / Error", "Warnings", "Info", "Debug", "Trace"}) {
            checked.push_back(Checked(rig.host, label));
        }
        dismiss();
        return checked;
    };

    CHECK(developer() == std::vector<bool>{true, false, false, false, false, false, true, false, false});

    rig.config.debugTimingEnabled = false;
    rig.config.debugLogLevel = 4;
    rig.update();
    rig.place();
    CHECK(developer() == std::vector<bool>{false, false, false, false, false, false, false, false, true});
}

TEST_CASE("Toggling checked menu state while the menus are closed settles without rebuilding",
          "[core][sakura][views]") {
    TitleRig rig;
    Frames frames(rig.host, TitleRig::bounds(), rig.scene.ctx);
    const auto update = [&] {
        rig.update();
    };
    REQUIRE(Settles(frames, update));
    const std::vector<std::function<void()>> toggles = {
        [&] { rig.config.debugTimingEnabled = !rig.config.debugTimingEnabled; },
        [&] { rig.config.debugLogLevel = (rig.config.debugLogLevel + 1) % 5; },
    };
    for (U64 index = 0; index < toggles.size(); ++index) {
        CAPTURE(index);
        toggles[index]();
        const auto stats = frames.run(update);
        CHECK(Kept(stats));
        CHECK(Settles(frames, update));
    }

    rig.host.send(Mouse(MouseEventType::Move, 900.0f, 19.0f));
    CHECK(frames.run(update).clean());
    rig.host.send(Mouse(MouseEventType::Move, 600.0f, 400.0f));
    CHECK(frames.run(update).clean());
}

TEST_CASE("Start tab holds the welcome screen whenever no flowgraph is open and closes through mail",
          "[core][sakura][views]") {
    Mailbox mailbox;
    const auto context = mailbox.context();
    CHECK(mailbox.state.startTabShown());
    CHECK(mailbox.state.tabsHidden());
    REQUIRE(StartTabPresenter(context).build().has_value());
    auto config = WorkbenchPresenter(context).build();
    REQUIRE(config.startTab.has_value());
    CHECK_FALSE(config.startTab->closable);
    CHECK(config.hideTabs);
    CHECK_FALSE(config.startTab->welcome.pageCard);
    mailbox.state.interface.startTab = true;
    CHECK_FALSE(mailbox.state.tabsHidden());
    const auto tabbed = WorkbenchPresenter(context).build();
    CHECK_FALSE(tabbed.hideTabs);
    REQUIRE(tabbed.startTab.has_value());
    CHECK(tabbed.startTab->welcome.pageCard);
    mailbox.state.interface.startTab = false;
    mailbox.mails.clear();
    config.startTab->welcome.onNewFlowgraph();
    CHECK(mailbox.count<MailNewFlowgraph>() == 1);

    mailbox.state.modal.content = ModalContent::About;
    mailbox.state.interface.settingsTab = true;
    CHECK(StartTabPresenter(context).build().has_value());
    CHECK_FALSE(mailbox.state.tabsHidden());

    mailbox.state.flowgraph.items["graph"] = std::make_shared<Flowgraph>();
    CHECK_FALSE(mailbox.state.startTabShown());
    CHECK_FALSE(StartTabPresenter(context).build().has_value());

    TitlebarPresenter(context).build().onAction(TitlebarView::Action::NewTab);
    CHECK(mailbox.count<MailOpenStartTab>() == 1);
    mailbox.state.interface.startTab = true;
    mailbox.state.interface.startTabRequests = 3;
    const auto start = StartTabPresenter(context).build();
    REQUIRE(start.has_value());
    CHECK(start->closable);
    mailbox.state.graphics.device = DeviceType::CPU;
    CHECK(WorkbenchPresenter(context).build().startTabRequests == 3);
    mailbox.mails.clear();
    start->welcome.onOpenFlowgraph();
    CHECK(mailbox.count<MailOpenFlowgraph>() == 1);
    start->onFocus();
    CHECK(mailbox.count<MailFocusStartTab>() == 1);
    start->onClose();
    CHECK(mailbox.count<MailCloseStartTab>() == 1);
    CHECK(mailbox.mails.size() == 3);
}

TEST_CASE("Workbench shows render stats only while the developer setting is on", "[core][sakura][views]") {
    Mailbox mailbox;
    const auto context = mailbox.context();
    CHECK_FALSE(WorkbenchPresenter(context).build().renderStats);

    mailbox.state.debug.renderStatsEnabled = true;
    const auto config = WorkbenchPresenter(context).build();
    CHECK(config.renderStats);

    SettingsActions actions(mailbox.state, mailbox.callbacks);
    REQUIRE(actions.handle(MailSetDebugRenderStatsEnabled{.value = false}) == Result::SUCCESS);
    CHECK_FALSE(mailbox.state.debug.renderStatsEnabled);
}

TEST_CASE("Render stats show the frame rate, the display rate and two metric tables", "[core][sakura][views]") {
    RenderStatsView view;
    view.update({.stats = {.revision = 5, .active = true, .refreshRate = 120.0f, .presentRate = 118.6f,
                           .intervals = {8.3f, 8.4f, 20.0f}}});
    CHECK(Find<Sakura::Sparkline>(view.component()).size() == 1);
    CHECK(Find<Sakura::Table>(view.component()).size() == 2);
    CHECK(ShownText(view.component(), "119 / 120 FPS") != nullptr);

    view.update({.stats = {.revision = 6}});
    CHECK(ShownText(view.component(), "000 FPS") != nullptr);
}

TEST_CASE("Workbench enables particles only while the background is exposed", "[core][sakura][views]") {
    Mailbox mailbox;
    const auto context = mailbox.context();
    mailbox.state.interface.backgroundParticles = true;
    CHECK(WorkbenchPresenter(context).build().backgroundParticles);

    mailbox.state.interface.startTab = true;
    CHECK_FALSE(WorkbenchPresenter(context).build().backgroundParticles);

    mailbox.state.interface.filePending = true;
    CHECK(WorkbenchPresenter(context).build().backgroundParticles);

    mailbox.state.interface.backgroundParticles = false;
    CHECK_FALSE(WorkbenchPresenter(context).build().backgroundParticles);
}

TEST_CASE("Start tab pill close button calls its close callback and the shell settles as the tab opens and closes",
          "[core][sakura][views]") {
    TitleRig rig;
    StartTabView start;
    U64 closes = 0;
    bool open = false;
    std::optional<std::string> activate;
    const auto update = [&] {
        rig.shell.updateTitlebar(rig.config);
        std::vector<Sakura::Dock::Pane> panes = {
            {.id = "a", .title = "Alpha", .group = "main", .content = &rig.a},
            {.id = "b", .title = "Beta", .group = "main", .content = &rig.b},
        };
        if (open) {
            start.update({
                .welcome = {},
                .onClose = [&]() {
                    ++closes;
                },
            });
            panes.push_back(start.pane());
        }
        rig.shell.updatePanes({.panes = std::move(panes), .activate = std::exchange(activate, std::nullopt)});
    };
    Frames frames(rig.host, TitleRig::bounds(), rig.scene.ctx);
    CHECK(Settles(frames, update));

    open = true;
    activate = StartTabView::PaneId;
    CHECK(Settles(frames, update));
    REQUIRE(start.pane().content != nullptr);
    CHECK(start.pane().content->visible());
    CHECK_FALSE(rig.b.visible());

    const auto pill = rig.pill(2);
    rig.host.click(pill.x + 221.0f, pill.y);
    CHECK(closes == 1);

    open = false;
    CHECK(Settles(frames, update));
    CHECK((rig.a.visible() || rig.b.visible()));
    CHECK(closes == 1);
}

namespace {

std::vector<Sakura::PillTabs*> SectionTabs(Sakura::Component& root) {
    auto tabs = Find<Sakura::PillTabs>(root);
    std::erase_if(tabs, [](auto* pills) {
        const auto labels = Find<Sakura::Text>(*pills);
        return std::none_of(labels.begin(), labels.end(), [](auto* text) {
            return text->config().str == "Flowgraphs";
        });
    });
    return tabs;
}

std::vector<Home::Gallery::Section> GalleryFixture() {
    struct Entry {
        const char* key;
        const char* title;
        const char* category;
        const char* summary;
        const char* accent;
        const char* diagram;
        bool featured;
    };
    const Entry entries[] = {
        {"first-steps", "CyberEther First Steps", "Basics",
         "Build a spectrum analyzer from a lone signal generator and learn the editor on the way.", "#54cc85",
         "tone[Tone] --> add[Add] --> spectrum[Spectrum]\nnoise[Noise] --> add\nadd --> iq[IQ Plot]", true},
        {"flight-tracker", "ADS-B Flight Tracker", "Receivers",
         "Decode the position reports aircraft broadcast at 1090 MHz and plot each one on a globe.", "#ff8b81",
         "sdr[SDR] --> adsb[ADS-B]", true},
        {"python-qpsk", "Python QPSK Generator", "Basics",
         "Write a QPSK signal in a few lines of NumPy and watch its spectrum and constellation.", "#7eb3fe",
         "noise[Noise] --> py[Python] --> iq[IQ Plot]\npy --> spectrum[Spectrum]", true},
        {"simple-fm", "Simple FM Receiver", "Receivers",
         "Tune a radio to a broadcast FM station, demodulate it, and hear it on your speakers.", "#fb934f",
         "sdr[SDR] --> fm[FM] --> audio[Audio]", true},
        {"multi-fm", "Multi-FM Receiver", "Receivers",
         "Cut two broadcast FM stations out of one wide capture and listen to either of them.", "#e6a324",
         "sdr[SDR] --> filter[Filter] --> fm[FM]\nfilter --> spectrum[Spectrum]", true},
        {"overlap-add-fold", "Overlap-Add-Fold", "DSP",
         "Filter, tune, and decimate two FM stations with FFTs, laid out one block at a time.", "#cc95f9",
         "sdr[SDR] --> mul[Multiply] --> fold[Fold]\ntaps[Taps] --> mul", true},
        {"signal-generator", "Signal Generator", "Basics",
         "Sum a noise floor, a fixed tone, and a sweeping chirp and read all three on one spectrum.", "#94c353",
         "tone[Tone] --> add[Add] --> spectrum[Spectrum]\nchirp[Chirp] --> add", false},
        {"spectrum-analyzer", "Spectrum Analyzer", "Basics",
         "Connect a radio, tune to a band, and watch its signals as a live trace and waterfall.", "#12c8d8",
         "sdr[SDR] --> spectrum[Spectrum]", false},
        {"sdr-sweep", "Wideband Sweep", "Receivers",
         "Hop a radio across the whole FM band and stitch the slices into one live spectrum.", "#5fd1b4",
         "sweep[SDR Sweep] --> spectrum[Spectrum]", false},
    };
    GalleryActions::Flowgraphs flowgraphs;
    for (const auto& entry : entries) {
        Home::Gallery::Flowgraph flowgraph;
        flowgraph.key = entry.key;
        flowgraph.title = entry.title;
        flowgraph.summary = entry.summary;
        flowgraph.category = entry.category;
        flowgraph.accent = entry.accent;
        flowgraph.diagram = entry.diagram;
        flowgraph.featured = entry.featured;
        flowgraphs.push_back(std::move(flowgraph));
    }
    return GalleryActions::Remote::Sections(flowgraphs);
}

struct WelcomeRig {
    Scene scene;
    Jetstream::Rect bounds;
    Mailbox mailbox;
    WelcomeView view;
    Sakura::Layer layer;
    LayerHost host;

    explicit WelcomeRig(Jetstream::Rect bounds = kWide) : scene{bounds}, bounds(bounds), host({&layer}) {
        mailbox.state.registry.sections = GalleryFixture();
    }

    WelcomeView::Config build() const {
        return WelcomePresenter(mailbox.context()).build();
    }

    void update(WelcomeView::Config config) {
        view.update(std::move(config));
        layer.update({.content = &view.component()});
    }

    void show(WelcomeView::Config config) {
        update(std::move(config));
        host.place(scene.ctx, bounds);
    }

    void show() {
        show(build());
    }

    void wait(F64 seconds) {
        const F64 end = scene.ctx.time + seconds;
        while (scene.ctx.time < end) {
            scene.ctx.time = std::min(end, scene.ctx.time + 1.0 / 60.0);
            host.place(scene.ctx, bounds);
        }
    }

    Sakura::Component& root() {
        return view.component();
    }
};

}  // namespace

TEST_CASE("Welcome screen splits into a saved flowgraph sidebar and a wider explore page", "[core][sakura][views]") {
    WelcomeRig rig;
    rig.show();

    const Jetstream::Rect panel = Peek::Frame(rig.root());
    CHECK(panel.x == kWide.x);
    CHECK(panel.width == kWide.width);
    CHECK(panel.height == kWide.height);

    const auto cells = Find<FlowgraphCell>(rig.root());
    REQUIRE(cells.size() == 2);
    CHECK(ShownText(rig.root(), "Favorites") != nullptr);
    CHECK(ShownText(rig.root(), "Recents") != nullptr);
    const auto inputs = Find<Sakura::TextInput>(rig.root());
    REQUIRE(inputs.size() == 1);
    const auto search = Peek::Frame(*inputs[0]);
    for (auto* cell : cells) {
        CHECK(Peek::Frame(*cell).right() < search.x);
        CHECK(Peek::Frame(*cell).width > SidebarTiles::SidebarWidth * 0.8f);
        CHECK(Peek::Frame(*cell).width < SidebarTiles::SidebarWidth);
    }
    CHECK(search.width > SidebarTiles::SidebarWidth * 1.5f);

    auto* create = LabeledButton(rig.root(), "New Flowgraph");
    auto* open = LabeledButton(rig.root(), "Open Flowgraph");
    REQUIRE(create != nullptr);
    REQUIRE(open != nullptr);
    CHECK(LabeledButton(rig.root(), "New Terminal") == nullptr);
    CHECK(Peek::Frame(*create).y == Peek::Frame(*open).y);
    CHECK(Peek::Frame(*create).right() < Peek::Frame(*open).x);
    CHECK(Peek::Frame(*open).bottom() < search.y);

    CHECK(Press(rig.host, *create));
    CHECK(Press(rig.host, *open));
    CHECK(rig.mailbox.count<MailNewFlowgraph>() == 1);
    CHECK(rig.mailbox.count<MailOpenFlowgraph>() == 1);
    CHECK(rig.mailbox.mails.size() == 2);
}

TEST_CASE("Welcome hero shows an Open Terminal button only when terminals are available",
          "[core][sakura][views][terminal]") {
    WelcomeRig rig;
    auto config = rig.build();
    CHECK(static_cast<bool>(config.onOpenTerminal) == TerminalSession::Supported());
    if (config.onOpenTerminal) {
        config.onOpenTerminal();
        REQUIRE(rig.mailbox.count<MailOpenTerminal>() == 1);
        CHECK(rig.mailbox.last<MailOpenTerminal>()->flowgraph.empty());
        rig.mailbox.mails.clear();
    }

    U64 opened = 0;
    config.onOpenTerminal = [&] {
        ++opened;
    };
    rig.show(config);
    auto* create = LabeledButton(rig.root(), "New Flowgraph");
    auto* open = LabeledButton(rig.root(), "Open Flowgraph");
    auto* terminal = LabeledButton(rig.root(), "Open Terminal");
    REQUIRE(create != nullptr);
    REQUIRE(open != nullptr);
    REQUIRE(terminal != nullptr);
    CHECK(ShownText(*terminal, ICON_LC_SQUARE_TERMINAL "  Open Terminal") != nullptr);
    CHECK(Peek::Frame(*terminal).y == Peek::Frame(*open).y);
    CHECK(Peek::Frame(*terminal).x > Peek::Frame(*open).right());
    CHECK(Peek::Frame(*terminal).width == Peek::Frame(*create).width);
    const F32 width = Peek::Frame(*create).width;
    CHECK(Press(rig.host, *terminal));
    CHECK(opened == 1);
    CHECK(rig.mailbox.mails.empty());

    config.onOpenTerminal = {};
    rig.show(config);
    CHECK(LabeledButton(rig.root(), "Open Terminal") == nullptr);
    REQUIRE(LabeledButton(rig.root(), "New Flowgraph") != nullptr);
    CHECK(Peek::Frame(*LabeledButton(rig.root(), "New Flowgraph")).width > width);
}

TEST_CASE("Welcome screen shows the remote section only when the build supports streaming",
          "[core][sakura][views]") {
    WelcomeRig rig;
    CHECK_FALSE(RemoteSectionPresenter(rig.mailbox.context()).build().has_value());
    rig.show();
    CHECK(ShownText(rig.root(), "Remote") == nullptr);
    const F32 favorites = Peek::Frame(*ShownText(rig.root(), "Favorites")).y;

    rig.mailbox.state.remote.supported = true;
    rig.show();
    REQUIRE(ShownText(rig.root(), "Remote") != nullptr);
    CHECK(ShownText(rig.root(), "Stream to another device.") != nullptr);
    CHECK(Peek::Frame(*ShownText(rig.root(), "Favorites")).y > favorites);

    rig.mailbox.state.remote.supported = false;
    rig.show();
    CHECK(ShownText(rig.root(), "Remote") == nullptr);
    CHECK(Peek::Frame(*ShownText(rig.root(), "Favorites")).y == favorites);
}

TEST_CASE("Welcome screen scrolls the explore page while the sidebar stays put", "[core][sakura][views]") {
    WelcomeRig rig({0.0f, 0.0f, 1400.0f, 480.0f});
    rig.show();

    CHECK(Peek::Frame(rig.root()).bottom() <= rig.bounds.height);
    const auto cells = Find<FlowgraphCell>(rig.root());
    const auto cards = Find<Sakura::FlowgraphCard>(rig.root());
    REQUIRE_FALSE(cells.empty());
    REQUIRE(cards.size() > 3);
    const F32 cell = Peek::Frame(*cells.front()).y;
    const F32 card = Peek::Frame(*cards.back()).y;
    rig.host.send(Wheel(rig.bounds.width * 0.7f, rig.bounds.height * 0.5f, -3.0f));
    rig.host.place(rig.scene.ctx, rig.bounds);
    CHECK(Peek::Frame(*cards.back()).y < card);
    CHECK(Peek::Frame(*cells.front()).y == cell);
}

TEST_CASE("Welcome presenter reads the gallery from example metadata and lists recent flowgraphs",
          "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.interface.recentFlowgraphs = {
        {.path = "/flows/radio.yml", .title = "Radio", .accessed = 1},
        {.path = "/flows/sweep.yml"},
    };
    mailbox.state.registry.sections = GalleryFixture();
    auto config = WelcomePresenter(mailbox.context()).build();
    REQUIRE(config.recent.size() == 2);
    CHECK(config.recent[0].title == "Radio");
    CHECK(config.recent[1].title == "sweep");

    std::vector<std::string> featured;
    for (const auto& example : config.featured) {
        featured.push_back(example.title);
    }
    CHECK(featured == std::vector<std::string>{"CyberEther First Steps", "Python QPSK Generator",
                                               "ADS-B Flight Tracker", "Simple FM Receiver", "Multi-FM Receiver",
                                               "Overlap-Add-Fold"});
    CHECK(config.featured.front().diagram.find("Tone") != std::string::npos);
    CHECK(config.featured.front().summary.find("spectrum analyzer") != std::string::npos);
    CHECK(config.featured[2].category == "Receivers");
    CHECK(config.categoryNames == std::vector<std::string>{"Basics", "Receivers", "DSP"});
    REQUIRE(config.categories.size() == 3);
    CHECK(config.categories.front().title == "Basics");
    CHECK(config.categories.front().description == "Start here to learn the editor, sources, and plots.");
    U64 examples = 0;
    for (const auto& category : config.categories) {
        for (const auto& example : category.examples) {
            ++examples;
            CHECK_FALSE(example.diagram.empty());
        }
    }
    CHECK(examples > 0);

    config.onOpenRecent(config.recent[1].path);
    REQUIRE(mailbox.last<MailOpenFlowgraphPath>() != nullptr);
    CHECK(mailbox.last<MailOpenFlowgraphPath>()->path == "/flows/sweep.yml");
    config.onOpenExample(config.featured.front().key);
    REQUIRE(mailbox.last<MailOpenFlowgraphExample>() != nullptr);
    CHECK(mailbox.last<MailOpenFlowgraphExample>()->key == config.featured.front().key);
    CHECK_FALSE(config.featured.front().key.empty());
}

TEST_CASE("Welcome presenter gives each plugin with examples its own section after the gallery",
          "[core][sakura][views]") {
    Home::Gallery::Flowgraph plain;
    plain.key = "radio-tools/plain";
    plain.title = "Plain Example";
    plain.summary = "Plain summary.";
    plain.category = "Basics";
    plain.content = "---\nversion: 2\ngraph: []\n";
    auto other = plain;
    other.key = "radio-tools/other";
    other.title = "Other Example";

    Mailbox mailbox;
    mailbox.state.registry.sections = GalleryFixture();
    mailbox.state.registry.sections.push_back({
        .key = "/plugins/radio-tools.cep",
        .title = "Radio Tools",
        .description = "Examples bundled with this plugin.",
        .flowgraphs = {plain, other},
    });
    mailbox.state.registry.sections.push_back({
        .key = "/plugins/empty.cep",
        .title = "Empty",
    });
    for (const auto* path : {"/plugins/dsp.cep", "/plugins/dsp-copy.cep"}) {
        mailbox.state.registry.sections.push_back({
            .key = path,
            .title = "DSP",
            .flowgraphs = {{.key = jst::fmt::format("{}/extra", path), .title = "Plugin DSP"}},
        });
    }
    const auto config = WelcomePresenter(mailbox.context()).build();
    const auto titled = [&](const std::string& title) {
        return std::find_if(config.categories.begin(), config.categories.end(), [&](const auto& category) {
            return category.title == title;
        });
    };
    REQUIRE(titled("DSP") != config.categories.end());
    CHECK(titled("DSP")->examples.back().title == "Overlap-Add-Fold");
    REQUIRE(titled("DSP (Plugin)") != config.categories.end());
    CHECK(titled("DSP (Plugin)")->examples.front().title == "Plugin DSP");
    CHECK(titled("DSP (Plugin)")->examples.front().category == "DSP (Plugin)");
    CHECK(titled("DSP (Plugin 2)") != config.categories.end());
    CHECK(config.featured.size() == 6);
    CHECK(config.categoryNames == std::vector<std::string>{"Basics", "Receivers", "DSP", "Radio Tools", "DSP (Plugin)",
                                                           "DSP (Plugin 2)"});
    const auto& plugin = *std::find_if(config.categories.begin(), config.categories.end(), [](const auto& category) {
        return category.title == "Radio Tools";
    });
    CHECK(plugin.title == "Radio Tools");
    CHECK(plugin.description == "Examples bundled with this plugin.");
    REQUIRE(plugin.examples.size() == 2);
    CHECK(plugin.examples[0].title == "Plain Example");
    CHECK(plugin.examples[0].summary == "Plain summary.");
    CHECK(plugin.examples[0].category == "Radio Tools");
    CHECK(plugin.examples[0].diagram.empty());
}

TEST_CASE("Welcome screen lists favorites above recent and stars toggle without opening",
          "[core][sakura][views]") {
    WelcomeRig rig;
    auto& mailbox = rig.mailbox;
    mailbox.state.agent.settings.enabled = true;
    mailbox.state.interface.recentFlowgraphs = {
        {.path = "/flows/radio.yml", .title = "Radio", .accessed = 1},
        {.path = "/flows/sweep.yml", .title = "Sweep", .accessed = 1},
    };
    mailbox.state.interface.favoriteFlowgraphs = {{.path = "/flows/sweep.yml", .title = "Sweep", .accessed = 1}};
    const auto config = rig.build();
    REQUIRE(config.favorites.size() == 1);
    CHECK(config.favorites[0].favorite);
    REQUIRE(config.recent.size() == 2);
    CHECK_FALSE(config.recent[0].favorite);
    CHECK(config.recent[1].favorite);
    rig.show(config);

    const auto cells = Find<FlowgraphCell>(rig.root());
    REQUIRE(cells.size() == 3);
    CHECK(Peek::Frame(*cells[0]).bottom() < Peek::Frame(*cells[1]).y);
    CHECK(Peek::Frame(*cells[1]).bottom() < Peek::Frame(*cells[2]).y);
    for (auto* cell : cells) {
        CHECK_FALSE(Find<Sakura::Card>(*cell).empty());
        CHECK(Peek::Frame(*cell).height < 90.0f);
        CHECK(Peek::Frame(*cell).width > SidebarTiles::SidebarWidth * 0.8f);
    }
    const auto composers = Find<Sakura::ChatComposer>(rig.root());
    REQUIRE(composers.size() == 1);
    CHECK(Peek::Frame(*composers[0]).x > Peek::Frame(*cells[0]).right());
    auto stars = Find<Sakura::Button>(rig.root());
    std::erase_if(stars, [](auto* button) {
        const auto label = Find<Sakura::Text>(*button);
        return label.empty() || label.front()->config().str != ICON_LC_STAR;
    });
    REQUIRE(stars.size() == 3);
    CHECK(Press(rig.host, *stars[1]));
    REQUIRE(mailbox.last<MailToggleFavoriteFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailToggleFavoriteFlowgraph>()->path == "/flows/radio.yml");
    CHECK(mailbox.count<MailOpenFlowgraphPath>() == 0);
    const auto cell = Peek::Frame(*cells[1]);
    rig.host.send(Mouse(MouseEventType::Click, cell.x + 20.0f, cell.y + cell.height * 0.5f));
    rig.host.send(Mouse(MouseEventType::Release, cell.x + 20.0f, cell.y + cell.height * 0.5f));
    REQUIRE(mailbox.last<MailOpenFlowgraphPath>() != nullptr);
    CHECK(mailbox.last<MailOpenFlowgraphPath>()->path == "/flows/radio.yml");
}

TEST_CASE("Welcome flowgraph rows are single lines that open a context menu on a right click",
          "[core][sakura][views]") {
    WelcomeRig rig;
    auto& mailbox = rig.mailbox;
    mailbox.state.interface.recentFlowgraphs = {
        {.path = "/flows/radio.yml", .title = "Radio", .accessed = 1},
        {.path = "/flows/sweep.yml", .title = "A sweep flowgraph with a title far too long for one sidebar row",
         .accessed = 1},
    };
    mailbox.state.interface.favoriteFlowgraphs = {{.path = "/flows/sweep.yml", .title = "Sweep", .accessed = 1}};
    rig.show();

    const auto cells = Find<FlowgraphCell>(rig.root());
    REQUIRE(cells.size() == 3);
    CHECK(Peek::Frame(*cells[1]).height == Peek::Frame(*cells[0]).height);
    CHECK(Peek::Frame(*cells[2]).height == Peek::Frame(*cells[0]).height);
    for (auto* cell : cells) {
        for (auto* text : Find<Sakura::Text>(*cell)) {
            CHECK_FALSE(text->config().wrapped);
        }
    }

    const auto entry = [&](const std::string& str) -> Sakura::Text* {
        for (auto* text : Find<Sakura::Text>(rig.host.popups)) {
            if (text->config().str == str) {
                return text;
            }
        }
        return nullptr;
    };
    const auto open = [&](FlowgraphCell& cell) {
        rig.show();
        const auto frame = Peek::Frame(cell);
        CHECK(rig.host.send(Mouse(MouseEventType::Click, frame.x + 40.0f, frame.y + frame.height * 0.5f,
                                  MouseButton::Right)));
        rig.host.send(Mouse(MouseEventType::Release, frame.x + 40.0f, frame.y + frame.height * 0.5f,
                            MouseButton::Right));
        rig.show();
    };
    const auto choose = [&](const std::string& str) {
        auto* text = entry(str);
        REQUIRE(text != nullptr);
        const auto point = Center(*text);
        CHECK(rig.host.click(point.x, point.y));
        rig.show();
        CHECK(entry(str) == nullptr);
    };
    CHECK(entry("Open") == nullptr);
    CHECK(mailbox.mails.empty());

    open(*cells[1]);
    for (const char* str : {"Open", "Show in Folder", "Copy Path", "Add to Favorites", "Remove from Recents"}) {
        CAPTURE(str);
        CHECK(entry(str) != nullptr);
    }
    CHECK(entry("Remove from Favorites") == nullptr);
    CHECK(entry("Remove from Recents")->config().colorKey == "error_red");
    CHECK(mailbox.mails.empty());

    choose("Open");
    REQUIRE(mailbox.last<MailOpenFlowgraphPath>() != nullptr);
    CHECK(mailbox.last<MailOpenFlowgraphPath>()->path == "/flows/radio.yml");

    open(*cells[1]);
    choose("Show in Folder");
    REQUIRE(mailbox.last<MailRevealPath>() != nullptr);
    CHECK(mailbox.last<MailRevealPath>()->path == "/flows/radio.yml");

    open(*cells[1]);
    choose("Copy Path");
    REQUIRE(mailbox.last<MailCopyText>() != nullptr);
    CHECK(mailbox.last<MailCopyText>()->value == "/flows/radio.yml");

    open(*cells[1]);
    choose("Add to Favorites");
    REQUIRE(mailbox.last<MailToggleFavoriteFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailToggleFavoriteFlowgraph>()->path == "/flows/radio.yml");

    open(*cells[2]);
    CHECK(entry("Remove from Favorites") != nullptr);
    choose("Remove from Recents");
    REQUIRE(mailbox.last<MailForgetRecentFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailForgetRecentFlowgraph>()->path == "/flows/sweep.yml");
    CHECK(mailbox.mails.size() == 5);

    open(*cells[0]);
    CHECK(entry("Open") != nullptr);
    CHECK(entry("Remove from Favorites") != nullptr);
    CHECK(entry("Add to Favorites") == nullptr);
    CHECK(entry("Remove from Recents") == nullptr);
    choose("Copy Path");
    CHECK(mailbox.last<MailCopyText>()->value == "/flows/sweep.yml");
    CHECK(mailbox.count<MailOpenFlowgraphPath>() == 1);
}

TEST_CASE("Welcome presenter routes row menu actions to their mails", "[core][sakura][views]") {
    Mailbox mailbox;
    const auto config = WelcomePresenter(mailbox.context()).build();
    REQUIRE(config.onForgetRecent);
    REQUIRE(config.onRevealRecent);
    REQUIRE(config.onCopyRecentPath);

    config.onForgetRecent("/flows/radio.yml");
    REQUIRE(mailbox.last<MailForgetRecentFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailForgetRecentFlowgraph>()->path == "/flows/radio.yml");
    config.onRevealRecent("/flows/sweep.yml");
    REQUIRE(mailbox.last<MailRevealPath>() != nullptr);
    CHECK(mailbox.last<MailRevealPath>()->path == "/flows/sweep.yml");
    config.onCopyRecentPath("/flows/fm.yml");
    REQUIRE(mailbox.last<MailCopyText>() != nullptr);
    CHECK(mailbox.last<MailCopyText>()->label == "Path");
    CHECK(mailbox.last<MailCopyText>()->value == "/flows/fm.yml");
    CHECK(mailbox.mails.size() == 3);
}

TEST_CASE("Welcome screen switches between all and flowgraphs with the section tabs",
          "[core][sakura][views]") {
    WelcomeRig rig;
    auto& mailbox = rig.mailbox;
    auto config = rig.build();
    CHECK(config.section == WelcomeSection::All);
    rig.show(config);
    CHECK(ShownText(rig.root(), "Featured") != nullptr);

    auto tabs = SectionTabs(rig.root());
    REQUIRE(tabs.size() == 1);
    const auto cells = Find<FlowgraphCell>(rig.root());
    REQUIRE_FALSE(cells.empty());
    auto* wordmark = ShownText(rig.root(), "CyberEther");
    REQUIRE(wordmark != nullptr);
    CHECK(Peek::Frame(*tabs[0]).y > Peek::Frame(*wordmark).bottom());
    CHECK(Peek::Frame(*tabs[0]).x > Peek::Frame(*cells.front()).right());
    CHECK_FALSE(Find<Sakura::FlowgraphCard>(rig.root()).empty());
    CHECK(ShownText(*tabs[0], "All") != nullptr);
    auto* flowgraphsLabel = ShownText(*tabs[0], "Flowgraphs");
    REQUIRE(flowgraphsLabel != nullptr);
    const auto flowgraphs = Center(*flowgraphsLabel);
    rig.host.send(Mouse(MouseEventType::Click, flowgraphs.x, flowgraphs.y));
    rig.host.send(Mouse(MouseEventType::Release, flowgraphs.x, flowgraphs.y));
    REQUIRE(mailbox.last<MailSetWelcomeSection>() != nullptr);
    CHECK(mailbox.last<MailSetWelcomeSection>()->section == WelcomeSection::Flowgraphs);

    mailbox.state.interface.welcomeSection = mailbox.last<MailSetWelcomeSection>()->section;
    rig.show();
    CHECK(ShownText(rig.root(), "Featured") != nullptr);
    CHECK_FALSE(Find<Sakura::FlowgraphCard>(rig.root()).empty());

    auto* allLabel = ShownText(*SectionTabs(rig.root()).front(), "All");
    REQUIRE(allLabel != nullptr);
    const auto all = Center(*allLabel);
    rig.host.send(Mouse(MouseEventType::Click, all.x, all.y));
    rig.host.send(Mouse(MouseEventType::Release, all.x, all.y));
    CHECK(mailbox.last<MailSetWelcomeSection>()->section == WelcomeSection::All);
    mailbox.state.interface.welcomeSection = WelcomeSection::All;
    rig.show();
    CHECK(ShownText(rig.root(), "Featured") != nullptr);
}

TEST_CASE("Registry presenter reads plugins from the cached registry", "[core][sakura][views]") {
    Mailbox mailbox;
    auto& registry = mailbox.state.registry;
    CHECK_FALSE(registry.stale);
    registry.plugins = {
        {.id = "radiotools", .title = "Radio Tools", .version = "1.2.0", .status = Plugin::Status::Loaded,
         .blocks = {"fft"}},
        {.id = "ghost", .status = Plugin::Status::Incompatible},
        {.id = "late", .version = "2.0.0", .status = Plugin::Status::Restart},
        {.id = "broken", .status = Plugin::Status::Failed},
        {.id = "dev", .title = "Dev", .path = "/cache/dev", .source = "/plugins/dev.cep", .temporary = true,
         .status = Plugin::Status::Loaded},
        {.id = "next", .version = "1.0.0", .pending = "1.1.0", .status = Plugin::Status::Loaded},
    };
    mailbox.state.settings.section = SettingsSection::Registry;

    const auto settings = RegistrySettingsPresenter(mailbox.context()).build();
    REQUIRE(settings.plugins.size() == 6);
    CHECK(settings.plugins[0].id == "radiotools");
    CHECK(settings.plugins[0].name == "Radio Tools");
    CHECK(settings.plugins[0].version == "1.2.0");
    CHECK(settings.plugins[0].status.label == "Loaded");
    CHECK(settings.plugins[0].status.tone == StatusBadge::Tone::Success);
    CHECK(settings.plugins[1].name == "ghost");
    CHECK(settings.plugins[1].status.label == "Replacement file needed");
    CHECK(settings.plugins[1].status.tone == StatusBadge::Tone::Warning);
    CHECK(settings.plugins[2].status.label == "Ready on restart");
    CHECK(settings.plugins[2].status.tone == StatusBadge::Tone::Neutral);
    CHECK(settings.plugins[3].status.label == "Failed to load");
    CHECK(settings.plugins[3].status.tone == StatusBadge::Tone::Error);
    CHECK(settings.plugins[4].status.label == "Loaded for this run");
    CHECK(settings.plugins[4].path == "/plugins/dev.cep");
    CHECK(settings.plugins[4].temporary);
    CHECK(settings.plugins[5].status.label == "Version 1.1.0 ready on restart");
    CHECK(RegistryPluginView::VersionLabel(settings.plugins[1]) == "Unknown version");
    CHECK(RegistryPluginView::VersionLabel(settings.plugins[0]) == "Version 1.2.0");
    CHECK(RegistryPluginView::SummaryLabel(settings.plugins[0]) == "Version 1.2.0");
    CHECK(RegistryPluginView::SummaryLabel(settings.plugins[4]) == "Unknown version (Loaded for this run)");
    CHECK_FALSE(settings.domains.empty());
}

TEST_CASE("Start tab lists gallery plugins and opens their page", "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.registry.plugins = {
        {.id = "alpha", .version = "1.0.0", .gallery = true, .status = Plugin::Status::Loaded},
        {.id = "beta", .version = "1.0.0", .gallery = true, .status = Plugin::Status::Waiting},
        {.id = "gamma", .version = "1.0.0", .status = Plugin::Status::Loaded},
    };
    mailbox.state.plugins.catalog.entries = {
        {.id = "alpha", .title = "Alpha", .summary = "First.", .version = "1.0.0", .url = "https://files/alpha.cep",
         .diagram = "rx[Receiver] --> fft[FFT]", .blocks = {"alpha_receiver", "alpha_fft"}},
        {.id = "beta", .title = "Beta", .version = "1.0.0", .url = "https://files/beta.cep"},
        {.id = "gamma", .title = "Gamma", .version = "1.0.0", .url = "https://files/gamma.cep"},
        {.id = "delta", .title = "Delta"},
    };

    auto welcome = WelcomePresenter(mailbox.context()).build();
    REQUIRE(welcome.plugins.size() == 4);
    CHECK(welcome.plugins[0].category == "Installed");
    CHECK(welcome.plugins[1].category == "Update Available");
    CHECK(welcome.plugins[2].category == "v1.0.0");
    CHECK(welcome.plugins[3].category == "Not Supported");
    CHECK(welcome.plugins[0].diagram == "rx[Receiver] --> fft[FFT]");
    CHECK(welcome.plugins[0].blocks == std::vector<std::string>{"Receiver", "Fft"});
    CHECK(welcome.plugins[3].diagram.empty());
    CHECK(welcome.plugins[3].blocks.empty());

    mailbox.state.interface.welcomeCategory = "Basics";
    mailbox.state.interface.welcomeSection = WelcomeSection::Plugins;
    welcome = WelcomePresenter(mailbox.context()).build();
    CHECK(welcome.plugins.size() == 4);
    mailbox.state.interface.welcomeCategory.clear();

    mailbox.state.interface.welcomeQuery = "gam";
    welcome = WelcomePresenter(mailbox.context()).build();
    REQUIRE(welcome.plugins.size() == 1);
    CHECK(welcome.plugins[0].id == "gamma");

    mailbox.state.agent.settings.enabled = true;
    mailbox.state.agent.ui.visible = true;
    mailbox.state.plugins.details = "gamma";
    TitlebarPresenter(mailbox.context()).build().onAction(TitlebarView::Action::ToggleAgent);
    REQUIRE(mailbox.last<MailSetAgentChatVisible>() != nullptr);
    CHECK(mailbox.last<MailSetAgentChatVisible>()->value);

    welcome.onOpenPlugin("gamma");
    REQUIRE(mailbox.last<MailOpenPluginDetails>() != nullptr);
    CHECK(mailbox.last<MailOpenPluginDetails>()->id == "gamma");

    const auto settings = RegistrySettingsPresenter(mailbox.context()).build();
    REQUIRE(settings.plugins.size() == 3);
    CHECK(settings.plugins[1].status.label == "Waiting for a compatible build");
    settings.onBrowsePlugins();
    REQUIRE(mailbox.last<MailSetWelcomeSection>() != nullptr);
    CHECK(mailbox.last<MailSetWelcomeSection>()->section == WelcomeSection::Plugins);
    CHECK(mailbox.last<MailOpenStartTab>() != nullptr);
}

TEST_CASE("Plugin details panel shows gallery details and installs from the gallery", "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.plugins.details = "alpha";

    auto details = PluginDetailsPresenter(mailbox.context()).build();
    CHECK(details.title == "alpha");
    CHECK(details.installDisabled);

    CHECK(details.summary == "This plugin is no longer in the CyberEther gallery.");

    mailbox.state.plugins.catalog.loading = true;
    details = PluginDetailsPresenter(mailbox.context()).build();
    CHECK(details.summary == "Loading plugin details from the CyberEther gallery.");
    mailbox.state.plugins.catalog.loading = false;

    mailbox.state.plugins.catalog.entries = {{
        .id = "alpha",
        .title = "Alpha",
        .summary = "First.",
        .description = "# Alpha\n\nLonger text.",
        .author = "Tester",
        .license = "MIT",
        .version = "1.0.0",
        .url = "https://files/alpha.cep",
        .blocks = {"alpha_gain", "alpha_fm_demod"},
    }};
    details = PluginDetailsPresenter(mailbox.context()).build();
    CHECK(details.title == "Alpha");
    CHECK(details.summary == "First.");
    CHECK(details.description == "# Alpha\n\nLonger text.");
    REQUIRE(details.details.size() == 5);
    CHECK(details.details[0].value == "Tester");
    CHECK(details.details[2].label == "Blocks");
    CHECK(details.details[2].value == "Gain, Fm Demod");
    CHECK(details.installLabel == "Install");
    CHECK_FALSE(details.installDisabled);

    details.onInstall();
    REQUIRE(mailbox.last<MailInstallGalleryPlugins>() != nullptr);
    CHECK(mailbox.last<MailInstallGalleryPlugins>()->ids == std::vector<std::string>{"alpha"});
    details.onCopyLink();
    REQUIRE(mailbox.last<MailCopyText>() != nullptr);
    CHECK(mailbox.last<MailCopyText>()->value == "https://cyberether.org/gallery/plugins/alpha");
    details.onOpenUrl("file:///Applications/Calculator.app");
    CHECK(mailbox.last<MailOpenUrl>() == nullptr);
    details.onOpenUrl("https://cyberether.org/docs/plugins");
    REQUIRE(mailbox.last<MailOpenUrl>() != nullptr);
    details.onHowToInstall();
    REQUIRE(mailbox.last<MailOpenDocs>() != nullptr);
    CHECK(mailbox.last<MailOpenDocs>()->page == "installing-plugins");
    details.onClose();
    CHECK(mailbox.last<MailClosePluginDetails>() != nullptr);

    mailbox.state.registry.plugins = {{.id = "alpha", .version = "1.0.0", .gallery = true,
                                       .status = Plugin::Status::Loaded}};
    details = PluginDetailsPresenter(mailbox.context()).build();
    CHECK(details.installLabel == "Installed");
    CHECK(details.installDisabled);

    PluginDetailsView view;
    view.update(details);
    CHECK(&view.component() != nullptr);

    CHECK(PluginLabels::Block("other", "alpha_gain") == "Alpha Gain");
}

TEST_CASE("Missing plugins prompt installs the listed plugins and reopens the flowgraph", "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.plugins.missing = {"alpha", "beta"};

    const auto config = MissingPluginsModalPresenter(mailbox.context()).build();
    CHECK(config.title == "Plugins Needed");
    CHECK(config.description.find("alpha, beta") != std::string::npos);
    CHECK(config.action == "Install Plugins");
    CHECK_FALSE(config.busy);

    config.onAction();
    REQUIRE(mailbox.last<MailInstallGalleryPlugins>() != nullptr);
    CHECK(mailbox.last<MailInstallGalleryPlugins>()->ids == std::vector<std::string>{"alpha", "beta"});
    CHECK(mailbox.last<MailInstallGalleryPlugins>()->reopen);

    config.onCancel();
    CHECK(mailbox.last<MailCloseModal>() != nullptr);

    PluginPromptView view;
    view.update(config);
    CHECK(&view.component() != nullptr);
}

TEST_CASE("Plugin update prompt lists new versions and updates them", "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.registry.plugins = {{.id = "alpha", .version = "1.0.0", .gallery = true}};
    mailbox.state.plugins.updates.entries = {
        {.id = "alpha", .title = "Alpha", .version = "2.0.0", .url = "https://files.example/alpha.cep"},
    };

    auto config = PluginUpdatesModalPresenter(mailbox.context()).build();
    CHECK(config.title == "Plugin Update Available");
    CHECK(config.description.find("this plugin") != std::string::npos);
    CHECK(config.columns == std::vector<std::string>{"Plugin", "Installed", "New"});
    CHECK(config.rows == std::vector<std::vector<std::string>>{{"Alpha", "1.0.0", "2.0.0"}});
    CHECK(config.cancel == "Not Now");
    CHECK(config.action == "Update Plugin");
    CHECK_FALSE(config.busy);

    config.onAction();
    REQUIRE(mailbox.last<MailUpdateGalleryPlugins>() != nullptr);
    CHECK(mailbox.last<MailUpdateGalleryPlugins>()->ids == std::vector<std::string>{"alpha"});

    mailbox.state.registry.plugins.push_back({.id = "beta", .version = "2.5.0", .gallery = true});
    mailbox.state.registry.plugins.push_back({.id = "gamma", .version = "3.0.0"});
    auto& entries = mailbox.state.plugins.updates.entries;
    entries.push_back({.id = "beta", .version = "3.0.0", .url = "https://files.example/beta.cep"});
    entries.push_back({.id = "gamma", .version = "4.0.0", .url = "https://files.example/gamma.cep"});
    entries.push_back({.id = "delta", .version = "1.0.0", .url = "https://files.example/delta.cep"});
    mailbox.state.plugins.update.loading = true;
    config = PluginUpdatesModalPresenter(mailbox.context()).build();
    CHECK(config.title == "Plugin Updates Available");
    CHECK(config.description.find("these plugins") != std::string::npos);
    CHECK(config.rows.size() == 2);
    CHECK(config.rows[1] == std::vector<std::string>{"beta", "2.5.0", "3.0.0"});
    CHECK(config.action == "Updating...");
    CHECK(config.busy);

    PluginPromptView view;
    view.update(config);
    CHECK(Find<Sakura::Table>(view.component()).size() == 1);
}

TEST_CASE("Registry presenter titles plugin examples from their gallery section", "[core][sakura][views]") {
    Mailbox mailbox;
    auto& registry = mailbox.state.registry;
    Home::Gallery::Flowgraph example;
    example.key = "demo/example";
    example.title = "Plugin Demo";
    example.summary = "From the plugin.";
    registry.sections = GalleryFixture();
    registry.sections.push_back({.key = "demo", .title = "Demo", .flowgraphs = {example}});
    registry.plugins = {{
        .id = "demo",
        .version = "1.0.0",
        .status = Plugin::Status::Loaded,
        .examples = {"demo/example", "demo/missing"},
    }};
    mailbox.state.settings.section = SettingsSection::Registry;

    const auto settings = RegistrySettingsPresenter(mailbox.context()).build();
    REQUIRE(settings.plugins.size() == 1);
    REQUIRE(settings.plugins[0].examples.size() == 2);
    CHECK(settings.plugins[0].examples[0].title == "Plugin Demo");
    CHECK(settings.plugins[0].examples[0].summary == "From the plugin.");
    CHECK(settings.plugins[0].examples[1].title == "demo/missing");
}

TEST_CASE("Registry shows plugin updates and the update policy", "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.registry.plugins = {
        {.id = "alpha", .version = "1.0.0", .gallery = true, .status = Plugin::Status::Loaded},
        {.id = "beta", .version = "1.0.0", .pending = "2.0.0", .gallery = true, .status = Plugin::Status::Loaded},
        {.id = "gamma", .version = "3.0.0", .status = Plugin::Status::Loaded},
    };
    mailbox.state.plugins.updates.entries = {
        {.id = "alpha", .version = "2.0.0", .url = "https://files.example/alpha.cep"},
        {.id = "beta", .version = "2.0.0", .url = "https://files.example/beta.cep"},
        {.id = "gamma", .version = "2.0.0", .url = "https://files.example/gamma.cep"},
    };
    mailbox.state.plugins.updatePolicy = "manual";

    auto settings = RegistrySettingsPresenter(mailbox.context()).build();
    CHECK(settings.updatePolicy == "manual");
    REQUIRE(settings.plugins.size() == 3);
    CHECK(settings.plugins[0].update == "2.0.0");
    CHECK_FALSE(settings.plugins[0].updating);
    CHECK(settings.plugins[1].update.empty());
    CHECK(settings.plugins[2].update.empty());
    CHECK(RegistryPluginView::SummaryLabel(settings.plugins[0]) == "Version 1.0.0 (Version 2.0.0 available)");
    CHECK(RegistryPluginView::SummaryLabel(settings.plugins[1]) == "Version 1.0.0 (Version 2.0.0 ready on restart)");
    auto waiting = settings.plugins[0];
    waiting.status = {.label = "Waiting for a compatible build"};
    waiting.update = waiting.version;
    CHECK(RegistryPluginView::SummaryLabel(waiting) ==
          "Version 1.0.0 (Waiting for a compatible build, New build available)");

    settings.onUpdatePlugin("alpha");
    REQUIRE(mailbox.last<MailUpdateGalleryPlugins>() != nullptr);
    CHECK(mailbox.last<MailUpdateGalleryPlugins>()->ids == std::vector<std::string>{"alpha"});

    settings.onUpdatePolicyChange("auto");
    REQUIRE(mailbox.last<MailSetPluginUpdatePolicy>() != nullptr);
    CHECK(mailbox.last<MailSetPluginUpdatePolicy>()->value == "auto");

    mailbox.state.plugins.update.ids = {"alpha"};
    settings = RegistrySettingsPresenter(mailbox.context()).build();
    CHECK(settings.plugins[0].updating);
    CHECK(RegistryPluginView::UpdateLabel(settings.plugins[0]) == "Updating...");

    RegistrySettingsView view;
    view.update(settings);
}

TEST_CASE("Welcome screen pins settings and a theme toggle to the bottom of the sidebar",
          "[core][sakura][views]") {
    const Jetstream::Rect shortWindow = {0.0f, 0.0f, 1400.0f, 420.0f};
    WelcomeRig rig(shortWindow);
    auto& mailbox = rig.mailbox;
    mailbox.state.interface.recentFlowgraphs = {
        {.path = "/a.yml", .title = "A"}, {.path = "/b.yml", .title = "B"}, {.path = "/c.yml", .title = "C"},
        {.path = "/d.yml", .title = "D"}, {.path = "/e.yml", .title = "E"},
    };
    rig.show();

    auto* settings = Owner(rig.root(), "Settings");
    auto* theme = Owner(rig.root(), ICON_LC_SUN);
    REQUIRE(settings != nullptr);
    REQUIRE(theme != nullptr);
    const auto user = Peek::Frame(*settings);
    CHECK(user.bottom() <= shortWindow.bottom());
    CHECK(user.y > shortWindow.height * 0.7f);
    CHECK(user.right() < Peek::Frame(*SectionTabs(rig.root()).front()).x);
    CHECK(Peek::Frame(*settings).y == Peek::Frame(*theme).y);
    CHECK(Peek::Frame(*settings).right() < Peek::Frame(*theme).x);
    CHECK(Press(rig.host, *settings));
    REQUIRE(mailbox.last<MailOpenSettings>() != nullptr);
    CHECK(mailbox.last<MailOpenSettings>()->section == SettingsSection::General);
    CHECK(Press(rig.host, *theme));
    REQUIRE(mailbox.last<MailApplyTheme>() != nullptr);
    CHECK(mailbox.last<MailApplyTheme>()->themeKey == "Light");

    mailbox.state.sakura.themeKey = "Light";
    const auto light = rig.build();
    CHECK_FALSE(light.darkMode);
    light.onToggleTheme();
    CHECK(mailbox.last<MailApplyTheme>()->themeKey == "Dark");

    const F32 before = user.y;
    const auto cells = Find<FlowgraphCell>(rig.root());
    REQUIRE_FALSE(cells.empty());
    const F32 first = Peek::Frame(*cells[0]).y;
    rig.host.send(Wheel(Center(*cells[0]).x, Center(*cells[0]).y, -3.0f));
    rig.host.place(rig.scene.ctx, shortWindow);
    CHECK(Peek::Frame(*cells[0]).y < first);
    CHECK(Peek::Frame(*settings).y == before);
}

TEST_CASE("Welcome leaves room below the last flowgraph cards for the footer", "[core][sakura][views]") {
    WelcomeRig rig({0.0f, 0.0f, 1400.0f, 480.0f});
    rig.show();
    const auto cards = Find<Sakura::FlowgraphCard>(rig.root());
    REQUIRE_FALSE(cards.empty());
    for (U64 step = 0; step < 200; ++step) {
        rig.host.send(Wheel(rig.bounds.width * 0.7f, rig.bounds.height * 0.5f, -3.0f));
        rig.host.place(rig.scene.ctx, rig.bounds);
    }
    F32 bottom = 0.0f;
    for (auto* card : cards) {
        bottom = std::max(bottom, Peek::Frame(*card).bottom());
    }
    CHECK(bottom <= rig.bounds.height - WelcomeView::FooterTop - WelcomeView::FooterBottom);
}

TEST_CASE("Welcome explore page keeps equal side margins inside its tile", "[core][sakura][views]") {
    for (const bool card : {false, true}) {
        CAPTURE(card);
        WelcomeRig rig({0.0f, 0.0f, 1500.0f, 900.0f});
        auto config = rig.build();
        config.pageCard = card;
        rig.show(config);
        Sakura::ScrollArea* page = nullptr;
        Sakura::ScrollArea* sidebar = nullptr;
        for (auto* area : Find<Sakura::ScrollArea>(rig.root())) {
            if (!page || Peek::Frame(*area).width > Peek::Frame(*page).width) {
                sidebar = page;
                page = area;
            } else {
                sidebar = area;
            }
        }
        REQUIRE(page != nullptr);
        REQUIRE(sidebar != nullptr);
        const auto inputs = Find<Sakura::TextInput>(rig.root());
        REQUIRE(inputs.size() == 1);
        const auto cards = Find<Sakura::FlowgraphCard>(rig.root());
        REQUIRE_FALSE(cards.empty());
        F32 left = kInfinite;
        F32 right = 0.0f;
        for (auto* item : cards) {
            left = std::min(left, Peek::Frame(*item).x);
            right = std::max(right, Peek::Frame(*item).right());
        }
        const Jetstream::Rect area = Peek::Frame(*page);
        CAPTURE(area.x, area.right(), left, right);
        CHECK(std::abs((left - area.x) - (area.right() - right)) <= 1.0f);
        if (!card) {
            CHECK(area.x == Peek::Frame(*sidebar).right());
            CHECK(area.right() == rig.bounds.right());
        }
    }
}

TEST_CASE("Welcome shows a gallery progress card until the first fetch of the session finishes",
          "[core][sakura][views]") {
    WelcomeRig rig;
    auto& gallery = rig.mailbox.state.registry.fetch;
    const auto shown = [&](const std::string& label) {
        return ShownText(rig.root(), label) != nullptr;
    };
    const std::string loading = "Loading flowgraphs...";
    const std::string updating = "Updating flowgraphs...";

    CHECK(rig.build().progress.empty());
    rig.show();
    CHECK_FALSE(shown(loading));

    gallery.loading = true;
    CHECK(rig.build().progress == loading);
    rig.show();
    rig.wait(0.5);
    CHECK(shown(loading));
    CHECK(Find<Sakura::Spinner>(rig.root()).size() == 1);
    CHECK_FALSE(Find<Sakura::FlowgraphCard>(rig.root()).empty());

    rig.mailbox.state.interface.welcomeQuery = "zzzz-nothing";
    rig.show();
    CHECK(shown(loading));
    CHECK(ShownText(rig.root(), "Nothing matches your search.") == nullptr);
    rig.mailbox.state.interface.welcomeQuery.clear();

    rig.mailbox.state.registry.sections = GalleryFixture();
    gallery.cached = true;
    CHECK(rig.build().progress == updating);
    rig.show();
    CHECK(shown(updating));
    CHECK_FALSE(shown(loading));

    gallery.loading = false;
    gallery.attempted = true;
    CHECK(rig.build().progress.empty());
    CHECK(rig.build().progressResult == "Gallery updated successfully!");
    rig.show();
    CHECK_FALSE(shown(updating));
    CHECK(shown("Gallery updated successfully!"));
    CHECK(Find<Sakura::Spinner>(rig.root()).empty());
    const auto icons = Find<Sakura::Text>(rig.root());
    CHECK(std::any_of(icons.begin(), icons.end(), [](auto* text) {
        return text->config().str == ICON_LC_CHECK && text->config().colorKey == "action_btn_text";
    }));
    rig.wait(WelcomeView::ProgressLinger * 0.5);
    CHECK(shown("Gallery updated successfully!"));
    rig.wait(WelcomeView::ProgressLinger);
    CHECK_FALSE(shown("Gallery updated successfully!"));

    gallery.failed = true;
    CHECK(rig.build().progressResult == "Using cached flowgraphs");
    gallery.failed = false;
    gallery.cached = false;
    CHECK(rig.build().progressResult == "Gallery loaded.");
    gallery.failed = true;
    CHECK(rig.build().progressResult == "Gallery unavailable");
}

TEST_CASE("Welcome gallery progress ends with a warning when the first fetch fails", "[core][sakura][views]") {
    WelcomeRig rig;
    auto& gallery = rig.mailbox.state.registry.fetch;
    const std::string failure = "Gallery unavailable";
    gallery.loading = true;
    rig.show();
    rig.wait(0.5);
    CHECK(ShownText(rig.root(), "Loading flowgraphs...") != nullptr);

    gallery.loading = false;
    gallery.attempted = true;
    gallery.failed = true;
    rig.show();
    CHECK(ShownText(rig.root(), failure) != nullptr);
    const auto icons = Find<Sakura::Text>(rig.root());
    CHECK(std::any_of(icons.begin(), icons.end(), [](auto* text) {
        return text->config().str == ICON_LC_CIRCLE_ALERT && text->config().colorKey == "action_btn_text";
    }));
    rig.wait(WelcomeView::ProgressLinger * 0.5);
    CHECK(ShownText(rig.root(), failure) != nullptr);
    rig.wait(WelcomeView::ProgressLinger);
    CHECK(ShownText(rig.root(), failure) == nullptr);
}

TEST_CASE("Welcome category sections lead with their tinted category icon and a category flowgraphs title",
          "[core][sakura][views]") {
    WelcomeRig rig;
    rig.show();
    auto* title = ShownText(rig.root(), "Basics Flowgraphs");
    REQUIRE(title != nullptr);
    CHECK(ShownText(rig.root(), "Start here to learn the editor, sources, and plots.") != nullptr);
    const auto texts = Find<Sakura::Text>(rig.root());
    const auto icon = std::find_if(texts.begin(), texts.end(), [&](auto* text) {
        const auto frame = Peek::Frame(*text);
        return text->config().str == ICON_LC_GRADUATION_CAP && frame.right() <= Peek::Frame(*title).x &&
               frame.y < Peek::Frame(*title).bottom() && frame.bottom() > Peek::Frame(*title).y;
    });
    REQUIRE(icon != texts.end());
    CHECK((*icon)->config().colorKey == "gallery_green");
}

TEST_CASE("Welcome keeps the featured card on both sections", "[core][sakura][views]") {
    WelcomeRig rig;
    auto& ui = rig.mailbox.state.interface;
    auto config = rig.build();
    REQUIRE_FALSE(config.featured.empty());

    ui.welcomeSection = WelcomeSection::Flowgraphs;
    config = rig.build();
    CHECK_FALSE(config.featured.empty());
    CHECK_FALSE(config.categories.empty());
    rig.show(config);
    CHECK(ShownText(rig.root(), "Featured") != nullptr);
}

TEST_CASE("Welcome flowgraph filters narrow the catalog by search text and category", "[core][sakura][views]") {
    WelcomeRig rig;
    auto& mailbox = rig.mailbox;
    auto config = rig.build();
    REQUIRE_FALSE(config.featured.empty());
    REQUIRE(config.categoryNames.size() >= 2);
    const auto allCategories = config.categoryNames;

    config.onQueryChange("radio");
    REQUIRE(mailbox.last<MailSetWelcomeQuery>() != nullptr);
    CHECK(mailbox.last<MailSetWelcomeQuery>()->query == "radio");

    mailbox.state.interface.welcomeQuery = "  FM ";
    config = rig.build();
    CHECK(config.featured.empty());
    CHECK(config.categoryNames == allCategories);
    REQUIRE_FALSE(config.categories.empty());
    for (const auto& category : config.categories) {
        for (const auto& example : category.examples) {
            const auto text = example.title + example.summary + example.category;
            CHECK((text.find("FM") != std::string::npos || text.find("fm") != std::string::npos));
        }
    }

    mailbox.state.interface.welcomeQuery.clear();
    mailbox.state.interface.welcomeCategory = allCategories[1];
    config = rig.build();
    CHECK(config.featured.empty());
    REQUIRE(config.categories.size() == 1);
    CHECK(config.categories[0].title == allCategories[1]);

    rig.show(config);
    const auto inputs = Find<Sakura::TextInput>(rig.root());
    REQUIRE(inputs.size() == 1);
    const auto hints = Find<Sakura::Label>(*inputs[0]);
    const auto hint = std::find_if(hints.begin(), hints.end(), [](auto* label) {
        const auto& instances = label->config().instances;
        return !instances.empty() && instances.front().str == "Search flowgraphs...";
    });
    REQUIRE(hint != hints.end());
    CHECK((*hint)->config().fontName == Sakura::Typography::DisplaySemiboldFont);
    auto* cell = ShownText(rig.root(), allCategories[0]);
    REQUIRE(cell != nullptr);
    CHECK(Peek::Frame(*cell).y > Peek::Frame(*inputs[0]).bottom());
    CHECK(cell->config().font == Sakura::Text::Font::Display);
    const auto first = Center(*cell);
    mailbox.mails.clear();
    rig.host.send(Mouse(MouseEventType::Click, first.x, first.y));
    rig.host.send(Mouse(MouseEventType::Release, first.x, first.y));
    REQUIRE(mailbox.last<MailSetWelcomeCategory>() != nullptr);
    CHECK(mailbox.last<MailSetWelcomeCategory>()->category.empty());

    mailbox.state.interface.welcomeCategory.clear();
    mailbox.state.interface.welcomeQuery = "zzzz-nothing";
    config = rig.build();
    CHECK(config.categories.empty());
    rig.show(config);
    CHECK(ShownText(rig.root(), "Nothing matches your search.") != nullptr);
}

TEST_CASE("Welcome front page previews six examples per category and pages a selected category",
          "[core][sakura][views]") {
    WelcomeRig rig({0.0f, 0.0f, 1400.0f, 6000.0f});
    GalleryActions::Flowgraphs flowgraphs;
    const auto add = [&](const std::string& category, U64 count) {
        for (U64 index = 0; index < count; ++index) {
            Home::Gallery::Flowgraph entry;
            entry.key = jst::fmt::format("{}-{}", category, index);
            entry.title = jst::fmt::format("{} {}", category, index);
            entry.category = category;
            flowgraphs.push_back(entry);
        }
    };
    add("Receivers", 26);
    add("Basics", 3);
    rig.mailbox.state.registry.sections = GalleryActions::Remote::Sections(flowgraphs);
    const auto pagerButton = [&](const std::string& label) -> Sakura::Button* {
        for (auto* pager : Find<Pagination>(rig.root())) {
            for (auto* button : Find<Sakura::Button>(*pager)) {
                const auto texts = Find<Sakura::Text>(*button);
                if (!texts.empty() && texts.front()->config().str == label) {
                    return button;
                }
            }
        }
        return nullptr;
    };

    auto config = rig.build();
    REQUIRE(config.categories.size() == 2);
    CHECK(config.categories[0].examples.size() == WelcomePresenter::PreviewLimit);
    CHECK(config.categories[0].total == 26);
    CHECK(config.categories[1].examples.size() == 3);
    CHECK(config.pages == 0);
    rig.show(config);
    CHECK(Find<Pagination>(rig.root()).empty());
    CHECK(Find<Sakura::FlowgraphCard>(rig.root()).size() == WelcomePresenter::PreviewLimit + 3);
    auto* viewAll = LabeledButton(rig.root(), "View All");
    REQUIRE(viewAll != nullptr);
    CHECK(Press(rig.host, *viewAll));
    REQUIRE(rig.mailbox.last<MailSetWelcomeCategory>() != nullptr);
    CHECK(rig.mailbox.last<MailSetWelcomeCategory>()->category == "Receivers");

    rig.mailbox.state.interface.welcomeCategory = "Receivers";
    config = rig.build();
    REQUIRE(config.categories.size() == 1);
    CHECK(config.pages == 3);
    CHECK(config.page == 0);
    CHECK(config.categories[0].examples.size() == WelcomePresenter::PageSize);
    rig.show(config);
    CHECK(LabeledButton(rig.root(), "View All") == nullptr);
    REQUIRE(Find<Pagination>(rig.root()).size() == 1);
    REQUIRE(pagerButton("1") != nullptr);
    REQUIRE(pagerButton("3") != nullptr);
    CHECK(Press(rig.host, *pagerButton("2")));
    REQUIRE(rig.mailbox.last<MailSetWelcomePage>() != nullptr);
    CHECK(rig.mailbox.last<MailSetWelcomePage>()->page == 1);

    rig.mailbox.state.interface.welcomePage = 2;
    config = rig.build();
    CHECK(config.page == 2);
    REQUIRE(config.categories[0].examples.size() == 2);
    CHECK(config.categories[0].examples.front().title == "Receivers 24");

    rig.mailbox.state.interface.welcomePage = 9;
    CHECK(rig.build().page == 2);
}

TEST_CASE("Pagination windows long page lists around the current page", "[core][sakura][views]") {
    using Slots = std::vector<std::optional<U64>>;
    CHECK(Pagination::Slots(0, 0).empty());
    CHECK(Pagination::Slots(1, 3) == Slots{0, 1, 2});
    CHECK(Pagination::Slots(0, 7) == Slots{0, 1, 2, 3, 4, 5, 6});
    CHECK(Pagination::Slots(0, 10) == Slots{0, 1, 2, 3, std::nullopt, 9});
    CHECK(Pagination::Slots(5, 10) == Slots{0, std::nullopt, 4, 5, 6, std::nullopt, 9});
    CHECK(Pagination::Slots(9, 10) == Slots{0, std::nullopt, 6, 7, 8, 9});
}

TEST_CASE("Welcome filter card insets the search icon and the category grid lines up with it", "[core][sakura][views]") {
    WelcomeRig rig;
    rig.show();

    auto* icon = ShownText(rig.root(), ICON_LC_SEARCH);
    REQUIRE(icon != nullptr);
    Sakura::Div* card = nullptr;
    for (auto* div : Find<Sakura::Div>(rig.root())) {
        if (!Find<Sakura::TextInput>(*div).empty() && Find<Sakura::PillTabs>(*div).size() == 1 &&
            (!card || Peek::Frame(*div).height < Peek::Frame(*card).height)) {
            card = div;
        }
    }
    REQUIRE(card != nullptr);
    CHECK(Peek::Frame(*icon).x - Peek::Frame(*card).x == WelcomeView::SearchInset);
    const auto grids = Find<Sakura::Grid>(rig.root());
    const auto grid = std::find_if(grids.begin(), grids.end(), [&](auto* item) {
        return Peek::Frame(*item).y > Peek::Frame(*card).bottom() && ShownText(*item, "Basics") != nullptr;
    });
    REQUIRE(grid != grids.end());
    CHECK(Peek::Frame(**grid).x == Peek::Frame(*card).x);
    CHECK(Peek::Frame(**grid).right() == Peek::Frame(*card).right());
}

TEST_CASE("Welcome page opens with a centered wordmark and a wave above the filter card", "[core][sakura][views]") {
    WelcomeRig rig;
    rig.mailbox.state.agent.settings.enabled = true;
    rig.show();

    auto* wordmark = ShownText(rig.root(), "CyberEther");
    REQUIRE(wordmark != nullptr);
    CHECK(wordmark->config().colorKey == "cyber_blue");
    CHECK(wordmark->config().emboss == WelcomeView::WordmarkEmboss);
    const auto markLabels = Find<Sakura::Label>(*wordmark);
    const auto background = rig.scene.ctx.color("background");
    const F32 backdrop = 0.299f * background.r + 0.587f * background.g + 0.114f * background.b;
    CHECK(std::any_of(markLabels.begin(), markLabels.end(), [&](auto* label) {
        return label->config().emboss == WelcomeView::WordmarkEmboss &&
               std::abs(label->config().embossBackdrop - backdrop) < 1e-5f;
    }));
    const auto texts = Find<Sakura::Text>(rig.root());
    CHECK(std::all_of(texts.begin(), texts.end(), [&](auto* text) {
        return text->config().str == "CyberEther" || text->config().emboss == 0.0f;
    }));
    const auto composers = Find<Sakura::ChatComposer>(rig.root());
    REQUIRE(composers.size() == 1);
    auto* create = LabeledButton(rig.root(), "New Flowgraph");
    REQUIRE(create != nullptr);
    const auto waves = Find<Sakura::WaveLine>(rig.root());
    REQUIRE(waves.size() == 1);
    const auto inputs = Find<Sakura::TextInput>(rig.root());
    REQUIRE(inputs.size() == 1);
    const auto mark = Peek::Frame(*wordmark);
    const auto composer = Peek::Frame(*composers[0]);
    const auto line = Peek::Frame(*waves[0]);
    CHECK(mark.bottom() <= composer.y);
    CHECK(composer.bottom() <= Peek::Frame(*create).y);
    CHECK(Peek::Frame(*create).bottom() <= line.y);
    CHECK(line.bottom() < Peek::Frame(*inputs[0]).y);
    CHECK(std::abs(Center(*wordmark).x - (line.x + line.width * 0.5f)) <= 1.0f);
    const auto& points = Find<Sakura::Polyline>(*waves[0]).front()->config().instances.front().points;
    REQUIRE_FALSE(points.empty());
    const F32 drawn = points.back().x - points.front().x;
    CHECK(std::abs(drawn - line.width * WelcomeView::WaveSpan) <= 20.0f);
    CHECK(std::abs((points.front().x + points.back().x) * 0.5f - (line.x + line.width * 0.5f)) <= 12.0f);
    CHECK(ShownText(rig.root(), "Explore") == nullptr);
}

TEST_CASE("Welcome screen saved flowgraphs and hero buttons repaint once per hover, example cards ease their hover, "
          "and nothing rebuilds",
          "[core][sakura][views]") {
    WelcomeRig rig;
    rig.scene.ctx.palette = DistinctPalette();
    rig.mailbox.state.interface.recentFlowgraphs = {{.path = "/flows/radio.yml", .title = "Radio", .accessed = 1}};
    Frames frames(rig.host, kWide, rig.scene.ctx);
    const auto update = [&] {
        rig.update(rig.build());
    };
    const auto step = [&] {
        return frames.run(update);
    };
    const Extent2D<F32> away = {5.0f, 5.0f};
    REQUIRE(Settles(frames, update));
    const U64 rebuilds = frames.rebuilds;

    auto cells = Find<FlowgraphCell>(rig.root());
    REQUIRE(cells.size() == 2);
    CheckHover(rig.host, step, *cells[1], away);
    for (const char* label : {"New Flowgraph", "Open Flowgraph"}) {
        CAPTURE(label);
        auto* button = LabeledButton(rig.root(), label);
        REQUIRE(button != nullptr);
        CheckHover(rig.host, step, *button, away);
    }
    auto cards = Find<Sakura::FlowgraphCard>(rig.root());
    REQUIRE_FALSE(cards.empty());
    const auto ease = [&](Extent2D<F32> point) {
        frames.timeStep = 0.0;
        rig.host.send(Mouse(MouseEventType::Move, point.x, point.y));
        CHECK(Kept(frames.run(update)));
        CHECK(frames.run(update).clean());
        CHECK(frames.run(update).clean());
        frames.timeStep = 1.0 / 60.0;
        const U64 repaints = frames.repaints;
        CHECK(frames.settle(update, 40));
        CHECK(frames.rebuilds == rebuilds);
        return frames.repaints - repaints;
    };
    const auto inside = Center(*cards.front());
    CHECK(ease(inside) > 1);
    CHECK(ease(away) > 1);
    CHECK(ease(inside) > 1);
    frames.timeStep = 0.0;
    CHECK(Press(rig.host, *cards.front()));
    CHECK(rig.mailbox.count<MailOpenFlowgraphExample>() == 1);
    CHECK(Settles(frames, update));
    CHECK(frames.rebuilds == rebuilds);
}

TEST_CASE("Welcome category pills switch with a repaint and no rebuild", "[core][sakura][views]") {
    WelcomeRig rig;
    rig.scene.ctx.palette = DistinctPalette();
    Frames frames(rig.host, kWide, rig.scene.ctx);
    const auto update = [&] {
        rig.update(rig.build());
    };
    REQUIRE(Settles(frames, update));
    const U64 rebuilds = frames.rebuilds;
    const auto names = rig.build().categoryNames;
    REQUIRE_FALSE(names.empty());
    rig.mailbox.state.interface.welcomeCategory = names.back();
    auto stats = frames.run(update);
    CHECK(Kept(stats));
    CHECK(stats.repainted);
    CHECK(Settles(frames, update));
    rig.mailbox.state.interface.welcomeCategory.clear();
    stats = frames.run(update);
    CHECK(Kept(stats));
    CHECK(stats.repainted);
    CHECK(Settles(frames, update));
    CHECK(frames.rebuilds == rebuilds);
}

TEST_CASE("Welcome screen settles under identical updates", "[core][sakura][views]") {
    WelcomeRig rig;
    rig.mailbox.state.agent.settings.enabled = true;
    Frames frames(rig.host, kWide, rig.scene.ctx);
    const auto update = [&] {
        rig.update(rig.build());
    };
    CHECK(Settles(frames, update));
}

TEST_CASE("Welcome remote section, gallery progress, and category pager settle under identical updates",
          "[core][sakura][views]") {
    WelcomeRig rig;
    auto& state = rig.mailbox.state;
    GalleryActions::Flowgraphs flowgraphs;
    for (U64 index = 0; index < 2 * WelcomePresenter::PageSize; ++index) {
        Home::Gallery::Flowgraph entry;
        entry.key = jst::fmt::format("receiver-{}", index);
        entry.title = jst::fmt::format("Receiver {}", index);
        entry.category = "Receivers";
        flowgraphs.push_back(entry);
    }
    state.registry.sections = GalleryActions::Remote::Sections(flowgraphs);
    state.remote.supported = true;
    Frames frames(rig.host, kWide, rig.scene.context());
    const auto update = [&] {
        rig.update(rig.build());
    };
    CHECK(Settles(frames, update));
    REQUIRE(ShownText(rig.root(), "Remote") != nullptr);

    state.remote.started = true;
    state.remote.inviteUrl = "https://cyberether.org/remote/abc";
    state.remote.clients = {{.sessionId = "viewer-aaaaaa"}};
    state.remote.waitlist = {"viewer-bbbbbb"};
    CHECK(Settles(frames, update));
    CHECK(IconButtons(rig.root(), ICON_LC_X).size() == 2);

    state.registry.fetch.loading = true;
    CHECK(Settles(frames, update));
    state.registry.fetch.loading = false;
    state.registry.fetch.attempted = true;
    CHECK(Settles(frames, update));

    state.interface.welcomeCategory = "Receivers";
    CHECK(Settles(frames, update));
    REQUIRE(Find<Pagination>(rig.root()).size() == 1);
    state.interface.welcomePage = 1;
    CHECK(Settles(frames, update));
    CHECK(Find<Pagination>(rig.root()).size() == 1);
}

TEST_CASE("Remote sharing shows as a raised pill in the top right of the title row",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    Mailbox mailbox;
    CHECK_FALSE(TitlebarPresenter(mailbox.context()).build().remoteStarted);
    mailbox.state.remote.started = true;
    mailbox.state.remote.clientCount = 3;
    const auto built = TitlebarPresenter(mailbox.context()).build();
    CHECK(built.remoteStarted);

    TitleRig rig;
    CHECK(Indicator(rig.shell.bar(), ICON_LC_SCREEN_SHARE) == nullptr);
    rig.config.remoteStarted = true;
    rig.update();
    rig.place();
    auto* indicator = Indicator(rig.shell.bar(), ICON_LC_SCREEN_SHARE);
    REQUIRE(indicator != nullptr);
    auto& remote = *indicator;
    const auto frame = Peek::Frame(remote);
    const auto help = Peek::Frame(Help(rig.shell.bar()));
    CHECK(std::abs(frame.right() + TitlebarView::IndicatorGap - help.x) <= 0.5f);
    bool label = false;
    for (auto* child : Peek::Children(remote)) {
        if (auto* text = dynamic_cast<Sakura::Text*>(child)) {
            label = label || text->config().str == "Remote Sharing";
        }
    }
    CHECK(label);

    rig.config.updateAvailable = true;
    rig.update();
    rig.place();
    const auto shifted = Peek::Frame(remote);
    auto* pending = Indicator(rig.shell.bar(), ICON_LC_CIRCLE_ARROW_UP);
    REQUIRE(pending != nullptr);
    const auto update = Peek::Frame(*pending);
    CHECK(std::abs(shifted.right() + TitlebarView::IndicatorGap - update.x) <= 0.5f);
    CHECK(std::abs(update.right() + TitlebarView::IndicatorGap - help.x) <= 0.5f);
    CHECK(shifted.y == update.y);

    rig.host.click(shifted.x + shifted.width * 0.5f, shifted.y + shifted.height * 0.5f);
    rig.place();
    CHECK(rig.actions == std::vector<Action>{Action::RemoteStreaming});
    CHECK(rig.presses.empty());
}

TEST_CASE("Hint overlay action buttons call their actions", "[core][sakura][views]") {
    Scene scene{kWide};
    std::vector<std::string> calls;
    HintOverlay hint;
    hint.update({
        .title = "Start",
        .subtitle = "Nothing here yet",
        .steps = {"One", "Two"},
        .actions = {
            {.label = "New", .tone = CardButton::Tone::Primary, .onClick = [&] { calls.push_back("new"); }},
            {.label = "Open", .onClick = [&] { calls.push_back("open"); }},
        },
        .width = 400.0f,
    });
    Stage stage(hint.component(), {100.0f, 100.0f, 400.0f, 520.0f});
    stage.place(scene.ctx);

    CHECK(hint.size() == Extent2D<F32>{400.0f, 0.0f});
    auto buttons = Buttons(hint.component());
    REQUIRE(buttons.size() == 2);
    CHECK(Press(stage.host, *buttons[1]));
    CHECK(Press(stage.host, *buttons[0]));
    CHECK(calls == std::vector<std::string>{"open", "new"});
    CHECK(Peek::Frame(*buttons[1]).y > Peek::Frame(*buttons[0]).bottom());
    const auto shown = [&](const std::string& str) {
        return ShownText(hint.component(), str) != nullptr;
    };
    CHECK(shown("One"));
    CHECK(shown("Two"));
    CHECK(shown("2"));

    hint.update({.title = "Start"});
    stage.place(scene.ctx);
    CHECK(Find<Sakura::Button>(hint.component()).empty());
    CHECK_FALSE(shown("One"));
    CHECK(shown("Start"));
}

TEST_CASE("Callouts wrap long text to the available width for every tone", "[core][sakura][views]") {
    Scene scene{kWide};
    for (const auto tone : {Callout::Tone::Info, Callout::Tone::Success, Callout::Tone::Warning,
                            Callout::Tone::Error}) {
        Callout callout;
        callout.update({.str = "Short", .tone = tone});
        Host host(callout);
        const auto single = host.measureOf(scene.ctx, {300.0f, kInfinite});
        callout.update({.str = std::string(200, 'x') + " " + std::string(200, 'y'), .tone = tone});
        const auto wrapped = host.measureOf(scene.ctx, {300.0f, kInfinite});
        CHECK(single.y > 0.0f);
        CHECK(wrapped.y > single.y);
        CHECK(wrapped.x <= 300.0f);
    }
}

TEST_CASE("Callouts draw their icon apart from the text in the requested font", "[core][sakura][views]") {
    Scene scene{kWide};
    Callout callout;
    callout.update({.str = "Do not expose the broker.", .tone = Callout::Tone::Warning, .font = Sakura::Text::Font::Sans});
    Host host(callout);
    const auto size = host.measureOf(scene.ctx, {600.0f, kInfinite});
    host.place(scene.ctx, {0.0f, 0.0f, 600.0f, size.y});
    auto* icon = ShownText(callout, ICON_LC_TRIANGLE_ALERT);
    auto* text = ShownText(callout, "Do not expose the broker.");
    REQUIRE(icon != nullptr);
    REQUIRE(text != nullptr);
    CHECK(text->config().font == Sakura::Text::Font::Sans);
    CHECK(Peek::Frame(*text).x - Peek::Frame(*icon).right() >= 8.0f);
    CHECK(Peek::Frame(*icon).x >= 12.0f);
}

TEST_CASE("Retained tooltips show their panel only on the frame after being requested and keep it once prepared",
          "[core][sakura][views]") {
    Probe content({100.0f, 20.0f});
    Tooltip tooltip;
    tooltip.update({.id = "tip", .content = &content});

    CHECK_FALSE(tooltip.requested());
    CHECK(tooltip.show() == nullptr);
    CHECK(tooltip.requested());
    Sakura::Component* panel = tooltip.show();
    CHECK(panel != nullptr);
    CHECK(tooltip.requested());
    CHECK(tooltip.show() == panel);
    CHECK(tooltip.requested());
    CHECK_FALSE(tooltip.requested());
    CHECK_FALSE(tooltip.requested());
    CHECK(tooltip.show() == panel);
    CHECK(tooltip.requested());
}

TEST_CASE("The block picker opens centered in its pane with its own search field and docs on its right",
          "[core][sakura][views]") {
    PickerRig rig;
    rig.refresh();
    CHECK_FALSE(rig.picker.isOpen());
    CHECK(rig.catalog().empty());

    rig.open();
    REQUIRE(rig.picker.isOpen());
    const auto frame = rig.catalog();
    REQUIRE_FALSE(frame.empty());
    CHECK(std::abs(frame.x + frame.width * 0.5f - 600.0f) <= 1.0f);
    CHECK(std::abs(frame.y + frame.height * 0.5f - 450.0f) <= 1.0f);
    CHECK(rig.host.popups.interactiveAt({frame.x + 10.0f, frame.y + 10.0f}));
    CHECK_FALSE(rig.host.popups.interactiveAt({5.0f, 5.0f}));

    const auto fields = Find<Sakura::PillField>(rig.host.popups);
    REQUIRE(fields.size() == 1);
    CHECK(Peek::Frame(*fields[0]).x == frame.x);
    CHECK(Peek::Frame(*fields[0]).y == frame.y);
    CHECK(Find<Sakura::TextInput>(*fields[0]).size() == 1);
    CHECK(rig.actions().size() == 2);
}

TEST_CASE("Choosing a backend creates the selected block at the requested position and closes the catalog",
          "[core][sakura][views]") {
    PickerRig rig;
    rig.open();

    rig.pick("Filter");
    rig.refresh();
    auto actions = rig.actions();
    REQUIRE(actions.size() == 1);
    CHECK(Press(rig.host, *actions[0]));
    REQUIRE(rig.created.size() == 1);
    CHECK(rig.created[0].type == "filter");
    CHECK(rig.created[0].device == DeviceType::CPU);
    CHECK(rig.created[0].position == Extent2D<F32>{40.0f, 80.0f});
    CHECK_FALSE(rig.picker.isOpen());
    rig.refresh();
    CHECK(rig.catalog().empty());

    rig.open();
    actions = rig.actions();
    REQUIRE(actions.size() == 2);
    CHECK(Press(rig.host, *actions[1]));
    REQUIRE(rig.created.size() == 2);
    CHECK(rig.created[1].type == "fft");
    CHECK(rig.created[1].device == DeviceType::Metal);
}

TEST_CASE("Double clicking a catalog result creates it with its default backend at the opening position",
          "[core][sakura][views]") {
    PickerRig rig;
    rig.open(Catalog(), {5.0f, 5.0f});
    rig.pick("File Reader", 2);
    REQUIRE(rig.created.size() == 1);
    CHECK(rig.created[0].type == "file-reader");
    CHECK(rig.created[0].device == DeviceType::CPU);
    CHECK(rig.created[0].position == Extent2D<F32>{5.0f, 5.0f});
    CHECK_FALSE(rig.picker.isOpen());
}

TEST_CASE("Clicking outside the catalog dismisses it", "[core][sakura][views]") {
    PickerRig rig;
    rig.open();
    CHECK(rig.host.click(5.0f, 890.0f));
    CHECK_FALSE(rig.picker.isOpen());
    CHECK(rig.created.empty());
}

TEST_CASE("Picking a category chip narrows the catalog to that category", "[core][sakura][views]") {
    PickerRig rig;
    rig.open();
    Sakura::Label* strip = nullptr;
    for (auto* label : Find<Sakura::Label>(rig.host.popups)) {
        if (!label->config().instances.empty() && label->config().instances.front().str == "All") {
            strip = label;
        }
    }
    REQUIRE(strip);
    REQUIRE(strip->config().instances.size() == 4);
    const auto io = strip->config().instances[2].rect;
    CHECK(strip->config().instances[2].str == "IO");
    rig.click(io.x + io.width * 0.5f, io.y + io.height * 0.5f);
    rig.refresh();
    CHECK(rig.picker.isOpen());
    CHECK_FALSE(rig.row("Filter").has_value());
    rig.pick("File Reader", 2);
    REQUIRE(rig.created.size() == 1);
    CHECK(rig.created[0].type == "file-reader");
}

TEST_CASE("Catalog with no blocks shows no actions", "[core][sakura][views]") {
    PickerRig rig;
    rig.open({}, {0.0f, 0.0f});
    CHECK(rig.actions().empty());
    const auto frame = rig.catalog();
    CHECK(rig.host.popups.interactiveAt({frame.x + 10.0f, frame.y + 10.0f}));
}

TEST_CASE("Block picker settles under identical updates and idle hover", "[core][sakura][views]") {
    PickerRig rig;
    rig.open(Catalog(), {0.0f, 0.0f});
    Frames frames(rig.host, PickerRig::kBounds, rig.scene.ctx);
    const auto update = [&] {
        rig.refresh();
    };
    CHECK(Settles(frames, update));
    rig.host.send(Mouse(MouseEventType::Move, 5.0f, 890.0f));
    CHECK(frames.run(update).clean());
    CHECK(rig.picker.isOpen());
}

TEST_CASE("Typing in the block search lists ranked matches and Enter creates the first one",
          "[core][sakura][views]") {
    MonoFontWindow window;
    auto ctx = MakeContext({1200.0f, 900.0f});
    ctx.render = &window;
    std::vector<std::string> created;
    FlowgraphBlockPicker picker;
    const FlowgraphBlockPicker::Config config{
        .onCreateBlock = [&](const std::string& type, Extent2D<F32>, DeviceType, RuntimeType, ProviderType) {
            created.push_back(type);
        },
    };
    Sakura::Overlay overlay;
    LayerSlot slot;
    slot.hold(overlay, PickerRig::kBounds);
    LayerHost host({&slot});
    const auto frame = [&] {
        picker.update(config);
        overlay.update({.items = {{.child = &picker.component()}}});
        window.frame([&] {
            host.place(ctx, PickerRig::kBounds);
        });
    };
    picker.open(Catalog(), {0.0f, 0.0f});
    frame();
    frame();

    Type(host, "fi");
    frame();
    frame();
    CHECK(Tap(host, KeyCode::Enter));
    frame();
    CHECK(created == std::vector<std::string>{"filter"});
    CHECK_FALSE(picker.isOpen());
}

TEST_CASE("Arrow keys wrap through the block results and Enter creates the highlighted one",
          "[core][sakura][views]") {
    KeyedPickerRig rig;
    rig.open();
    CHECK(rig.settles());

    CHECK(RepaintOnly(rig.press(KeyCode::UpArrow)));
    CHECK(rig.settles());
    rig.press(KeyCode::Enter);
    REQUIRE(rig.created.size() == 1);
    CHECK(rig.created[0].type == "custom");
    CHECK(rig.created[0].position == Extent2D<F32>{7.0f, 9.0f});
    CHECK_FALSE(rig.picker.isOpen());
    CHECK(rig.settles());

    rig.open();
    for (U64 step = 0; step < 4; ++step) {
        CAPTURE(step);
        CHECK(RepaintOnly(rig.press(KeyCode::DownArrow)));
        CHECK(rig.settles());
    }
    rig.press(KeyCode::DownArrow);
    rig.press(KeyCode::Enter);
    REQUIRE(rig.created.size() == 2);
    CHECK(rig.created[1].type == "filter");
    CHECK_FALSE(rig.picker.isOpen());
    CHECK(rig.settles());
}

TEST_CASE("Escape closes the block search without creating a block and it reopens cleanly",
          "[core][sakura][views]") {
    KeyedPickerRig rig;
    rig.open();
    REQUIRE(rig.picker.isOpen());
    rig.type("reader");
    rig.press(KeyCode::DownArrow);
    rig.press(KeyCode::Escape);
    CHECK_FALSE(rig.picker.isOpen());
    CHECK(rig.created.empty());
    CHECK(rig.settles());

    const U64 rebuilds = rig.frames.rebuilds;
    rig.open();
    REQUIRE(rig.picker.isOpen());
    CHECK(rig.settles());
    CHECK(rig.frames.rebuilds == rebuilds);
    rig.press(KeyCode::Enter);
    REQUIRE(rig.created.size() == 1);
    CHECK(rig.created[0].type == "fft");
    CHECK_FALSE(rig.picker.isOpen());
    CHECK(rig.settles());
}

TEST_CASE("Escape in the focused search field closes the search before any shortcut sees it",
          "[core][sakura][views]") {
    KeyedPickerRig rig;
    rig.open();
    REQUIRE(rig.picker.isOpen());
    REQUIRE(FocusOwner(rig.host) != nullptr);
    rig.press(KeyCode::Escape);
    CHECK(rig.handled);
    CHECK_FALSE(rig.picker.isOpen());
    CHECK(rig.created.empty());
}

TEST_CASE("Enter with no matching blocks creates nothing and keeps the search open",
          "[core][sakura][views]") {
    KeyedPickerRig rig;
    rig.open();
    rig.type("zzz");
    CHECK(rig.settles());
    rig.press(KeyCode::DownArrow);
    rig.press(KeyCode::Enter);
    CHECK(rig.created.empty());
    CHECK(rig.picker.isOpen());
    CHECK(rig.settles());
}

TEST_CASE("Typing in the search field narrows the results and settles", "[core][sakura][views]") {
    KeyedPickerRig rig;
    rig.open({3.0f, 4.0f});
    CHECK(rig.settles());
    rig.type("reader");
    CHECK(rig.settles());
    rig.press(KeyCode::DownArrow);
    rig.press(KeyCode::Enter);
    REQUIRE(rig.created.size() == 1);
    CHECK(rig.created[0].type == "file-reader");
    CHECK(rig.created[0].position == Extent2D<F32>{3.0f, 4.0f});
    CHECK(rig.settles());
}

TEST_CASE("Block backends forward the device, runtime, and provider of the chosen target",
          "[core][sakura][views]") {
    {
        KeyedPickerRig keyed;
        keyed.picker.open(RoutedCatalog(), {0.0f, 0.0f});
        keyed.frame();
        keyed.frame();
        keyed.press(KeyCode::Enter);
        REQUIRE(keyed.created.size() == 1);
        CHECK(keyed.created[0].device == DeviceType::Metal);
        CHECK(keyed.created[0].runtime == RuntimeType::PYTHON);
        CHECK(keyed.created[0].provider == "torch");
    }

    PickerRig rig;
    const auto open = [&] {
        rig.open(RoutedCatalog(), {1.0f, 2.0f});
    };

    open();
    rig.pick("FFT", 2);
    REQUIRE(rig.created.size() == 1);
    CHECK(rig.created[0].device == DeviceType::Metal);
    CHECK(rig.created[0].runtime == RuntimeType::PYTHON);
    CHECK(rig.created[0].provider == "torch");

    for (U64 badge = 0; badge < 2; ++badge) {
        CAPTURE(badge);
        open();
        const auto actions = rig.actions();
        REQUIRE(actions.size() == 2);
        CHECK(Press(rig.host, *actions[badge]));
    }
    REQUIRE(rig.created.size() == 3);
    CHECK(rig.created[1].device == DeviceType::CPU);
    CHECK(rig.created[1].runtime == RuntimeType::NATIVE);
    CHECK(rig.created[1].provider == "generic");
    CHECK(rig.created[2].device == DeviceType::Metal);
    CHECK(rig.created[2].runtime == RuntimeType::MLIR);
    CHECK(rig.created[2].provider == "iree");
    for (const auto& created : rig.created) {
        CHECK(created.type == "fft");
        CHECK(created.position == Extent2D<F32>{1.0f, 2.0f});
    }

    auto bare = RoutedCatalog();
    bare[0].devices.clear();
    rig.open(bare, {0.0f, 0.0f});
    CHECK(rig.actions().empty());
    rig.pick("FFT", 2);
    REQUIRE(rig.created.size() == 4);
    CHECK(rig.created[3].device == DeviceType::Metal);
    CHECK(rig.created[3].runtime == RuntimeType::PYTHON);
    CHECK(rig.created[3].provider == "torch");
}

TEST_CASE("Modal container shows nothing without content and sizes each modal", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    const auto context = mailbox.context();
    ModalView view;

    view.update(ModalPresenter(context).build());
    auto layer = view.layer();
    CHECK(layer.content == nullptr);
    rig.show(layer);
    CHECK_FALSE(rig.modal.covers({800.0f, 600.0f}));

    mailbox.state.modal.content = ModalContent::FlowgraphInfo;
    view.update(ModalPresenter(context).build());
    CHECK(view.layer().content == nullptr);

    const std::vector<std::pair<ModalContent, F32>> widths = {
        {ModalContent::About, 526.0f},
        {ModalContent::Benchmark, 526.0f},
        {ModalContent::Dependencies, 736.0f},
        {ModalContent::Feedback, 496.0f},
    };
    for (const auto& [content, width] : widths) {
        mailbox.state.modal.content = content;
        view.update(ModalPresenter(context).build());
        layer = view.layer();
        REQUIRE(layer.content != nullptr);
        rig.show(layer);
        CHECK(rig.modal.covers({10.0f, 10.0f}));
        CHECK(Peek::Frame(*layer.content).width == width);
        CHECK(Peek::Frame(*layer.content).x == 800.0f - width * 0.5f);
    }
}

TEST_CASE("Modal container close button closes the modal or returns from the plugin modal to settings",
          "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    const auto context = mailbox.context();
    ModalView view;

    mailbox.state.modal.content = ModalContent::About;
    view.update(ModalPresenter(context).build());
    rig.show(view.layer());
    CHECK(rig.host.click(10.0f, 10.0f));
    CHECK(mailbox.mails.empty());
    CHECK(Press(rig.host, rig.close()));
    CHECK(mailbox.count<MailCloseModal>() == 1);
}

TEST_CASE("About modal shows the product text without buttons", "[core][sakura][views]") {
    ModalRig rig;
    AboutView view;
    view.update({});
    rig.show({.content = &view.component()});

    CHECK(Find<Sakura::Text>(view.component()).size() == 3);
    CHECK(Buttons(view.component()).empty());
}

TEST_CASE("Docs tab lists pages by category in one tile and navigates between them", "[core][sakura][views]") {
    const Docs docs = Docs::Parse({
        {"overview", "---\ntitle: Overview\ndescription: The big picture.\norder: 1\ncategory: Getting Started\n"
                     "---\n\nIntro paragraph.\n\n## First Steps\n\nText.\n\n### Details\n\nMore text."},
        {"quick-start", "---\ntitle: Quick Start\norder: 2\ncategory: Getting Started\n---\n\nRun it."},
        {"platforms", "---\ntitle: Platforms\norder: 3\ncategory: Usage\n---\n\nThree ways."},
    });
    ModalRig rig;
    DocsView view;
    std::vector<std::string> calls;
    DocsView::Config config{
        .docs = &docs,
        .page = "overview",
        .navigation = 1,
        .onNavigate = [&](const std::string& page, const std::string& anchor) {
            calls.push_back("open:" + page + "#" + anchor);
        },
        .onFeedback = [&] { calls.push_back("feedback"); },
    };
    const auto step = [&] {
        view.update(config);
        rig.place();
    };
    view.update(config);
    rig.show({.content = &view.component(), .size = Extent2D<F32>{1200.0f, 900.0f}});
    step();
    REQUIRE(Find<Sakura::Dock>(view.component()).size() == 1);

    const auto headings = [&] {
        const auto markdown = Find<Sakura::TextMarkdown>(view.component());
        REQUIRE(markdown.size() == 1);
        std::vector<std::string> texts;
        for (const auto& heading : markdown.front()->headings()) {
            texts.push_back(heading.text);
        }
        return texts;
    };
    CHECK(headings() == std::vector<std::string>{"First Steps", "Details"});

    auto* started = ShownText(view.component(), "GETTING STARTED");
    auto* usage = ShownText(view.component(), "USAGE");
    REQUIRE(started != nullptr);
    REQUIRE(usage != nullptr);
    const auto items = Find<Sakura::SidebarItem>(view.component());
    REQUIRE(items.size() == 3);
    CHECK(Peek::Frame(*started).bottom() <= Peek::Frame(*items[0]).y);
    CHECK(Peek::Frame(*items[1]).bottom() <= Peek::Frame(*usage).y);
    CHECK(Peek::Frame(*usage).bottom() <= Peek::Frame(*items[2]).y);

    CHECK(Press(rig.host, *items[1]));
    CHECK(Press(rig.host, *items[2]));
    CHECK(calls == std::vector<std::string>{"open:quick-start#", "open:platforms#"});

    config.page = "quick-start";
    config.navigation = 2;
    step();
    CHECK(headings().empty());
    config.page = "overview";
    config.navigation = 3;
    step();
    CHECK(headings() == std::vector<std::string>{"First Steps", "Details"});

    auto* feedback = Owner(view.component(), "Send Feedback");
    REQUIRE(feedback != nullptr);
    const Jetstream::Rect tile = Peek::Frame(view.component());
    CHECK(Peek::Frame(*feedback).bottom() <= tile.bottom());
    CHECK(Peek::Frame(*feedback).y > tile.y + tile.height * 0.5f);
    CHECK(Press(rig.host, *feedback));
    CHECK(calls.back() == "feedback");
}

TEST_CASE("Settings navigation reports every section in order", "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::General);
    CHECK(Peek::Frame(rig.view.component()).width == 1176.0f);

    auto sections = Find<Sakura::SidebarItem>(rig.view.component());
    REQUIRE(sections.size() == 9);
    for (auto* section : sections) {
        CHECK(Press(rig.host, *section));
    }
    CHECK(rig.calls == std::vector<std::string>{"section:0", "section:1", "section:2", "section:3", "section:4",
                                                 "section:5", "section:6", "section:7", "section:8"});
}

TEST_CASE("Maps settings toggle detail and layers and clear downloaded maps", "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::Maps, {1200.0f, 1200.0f});
    auto toggles = Find<Sakura::Toggle>(rig.view.component());
    REQUIRE(toggles.size() == 7);
    REQUIRE(Find<Sakura::PillTabs>(rig.view.component()).size() == 1);
    auto buttons = Find<CompactButton>(rig.view.component());
    REQUIRE(buttons.size() == 1);

    CHECK(Press(rig.host, *toggles[0]));
    CHECK(Press(rig.host, *toggles[1]));
    const auto page = Peek::Frame(*Find<Sakura::ScrollArea>(rig.view.component()).at(0));
    REQUIRE(Peek::Frame(*buttons[0]).bottom() <= page.bottom());
    CHECK(Press(rig.host, *buttons[0]));
    CHECK(rig.calls == std::vector<std::string>{"hires:false", "rendering:falsetruetrue", "clear"});

    rig.calls.clear();
    rig.config.maps.cacheBytes = 0;
    rig.config.maps.highResolution = false;
    rig.show(SettingsSection::Maps, {1200.0f, 1200.0f});
    toggles = Find<Sakura::Toggle>(rig.view.component());
    Press(rig.host, *toggles[1]);
    Press(rig.host, *Find<CompactButton>(rig.view.component()).at(0));
    CHECK(rig.calls.empty());
}

TEST_CASE("Settings sections replace the editor content", "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::General);
    CHECK(rig.combos().empty());
    CHECK(Find<Sakura::PillTabs>(rig.view.component()).size() == 2);
    CHECK(Find<Sakura::PillStepper>(rig.view.component()).size() == 2);
    CHECK(Find<Sakura::Toggle>(rig.view.component()).size() == 2);

    rig.show(SettingsSection::Remote);
    CHECK(rig.combos().size() == 1);
    CHECK(Find<Sakura::PillTabs>(rig.view.component()).size() == 2);
    CHECK(Find<Sakura::PillStepper>(rig.view.component()).size() == 1);
    CHECK(Find<Sakura::PillInput>(rig.view.component()).size() == 8);
    CHECK(Find<Sakura::Toggle>(rig.view.component()).size() == 3);

    rig.show(SettingsSection::Registry);
    CHECK(rig.combos().size() == 1);
    CHECK(Find<Sakura::Table>(rig.view.component()).empty());
    CHECK(Find<Sakura::SettingCard>(rig.view.component()).size() == 3);

    rig.show(SettingsSection::Legal);
    CHECK(Find<Sakura::SettingCard>(rig.view.component()).size() == 2);
}

TEST_CASE("General settings report theme, scale, scroll speed, background particles, and tips", "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::General);

    CHECK(PressLabel(rig.host, rig.view.component(), "Light"));
    auto steppers = Find<Sakura::PillStepper>(rig.view.component());
    REQUIRE(steppers.size() == 2);
    CHECK(Step(rig.host, *steppers[0], false));
    CHECK(Step(rig.host, *steppers[1], false));
    auto toggles = Find<Sakura::Toggle>(rig.view.component());
    REQUIRE(toggles.size() == 2);
    CHECK(Press(rig.host, *toggles[0]));
    CHECK(Press(rig.host, *toggles[1]));
    CHECK(rig.calls == std::vector<std::string>{"theme:Light", "scale:" + std::to_string(0.95f),
                                                 "scroll:" + std::to_string(0.8f), "particles:false", "tips:false"});
}

TEST_CASE("General settings list GPUs in a pill combo with a restart note and report the picked index",
          "[core][sakura][views]") {
    SettingsRig rig;
    rig.config.general.gpuVisible = true;
    rig.config.general.gpuOptions = {"Automatic (Intel(R) Graphics (PTL))", "Intel(R) Graphics (PTL)",
                                     "NVIDIA GeForce RTX 5060 Ti"};
    rig.config.general.gpuDetails = {"", "Integrated", "Discrete"};
    rig.config.general.gpuSelected = 0;
    rig.config.general.gpuDisabled = false;
    rig.config.general.onGpuSelect = [&](U64 index) { rig.calls.push_back("gpu:" + std::to_string(index)); };
    rig.show(SettingsSection::General, {1200.0f, 1400.0f});

    const auto shows = [&](const std::string& str) {
        for (auto* text : Find<Sakura::Text>(rig.view.component())) {
            if (text->config().str == str) {
                return true;
            }
        }
        return false;
    };
    const auto noted = [&] {
        return shows("Changing the graphics device requires restarting CyberEther.");
    };
    REQUIRE(rig.combos().size() == 1);
    CHECK(noted());
    CHECK(shows("Graphics Device"));
    rig.choose(0, 2);
    CHECK(rig.calls == std::vector<std::string>{"gpu:2"});

    rig.calls.clear();
    rig.config.general.gpuOptions = {"Automatic (Intel(R) Graphics (PTL))", "Intel(R) Graphics (PTL)"};
    rig.config.general.gpuDetails = {"", "Integrated"};
    rig.config.general.gpuDisabled = true;
    rig.show(SettingsSection::General, {1200.0f, 1400.0f});
    REQUIRE(rig.combos().size() == 1);
    rig.choose(0, 1);
    CHECK(rig.calls.empty());

    rig.config.general.gpuVisible = false;
    rig.show(SettingsSection::General);
    CHECK(rig.combos().empty());
    CHECK_FALSE(noted());
}

TEST_CASE("Developer settings report toggles and the log level", "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::Developer);

    auto toggles = Find<Sakura::Toggle>(rig.view.component());
    REQUIRE(toggles.size() == 2);
    CHECK(Press(rig.host, *toggles[0]));
    CHECK(Press(rig.host, *toggles[1]));
    auto steppers = Find<Sakura::PillStepper>(rig.view.component());
    REQUIRE(steppers.size() == 1);
    CHECK(Step(rig.host, *steppers[0], true));
    CHECK(Step(rig.host, *steppers[0], false));
    CHECK(rig.calls == std::vector<std::string>{"timing:false", "render:true", "log:3", "log:1"});
}

TEST_CASE("Developer settings open the benchmarks and reload plugins", "[core][sakura][views]") {
    SettingsRig rig;
    rig.config.developer.onShowBenchmarks = [&] { rig.calls.push_back("benchmarks"); };
    rig.config.developer.onReloadPlugins = [&] { rig.calls.push_back("plugins"); };
    rig.show(SettingsSection::Developer);

    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() >= 2);
    CHECK(Press(rig.host, *buttons[buttons.size() - 2]));
    rig.place();
    CHECK(Press(rig.host, *buttons[buttons.size() - 1]));
    CHECK(rig.calls == std::vector<std::string>{"benchmarks", "plugins"});
}

TEST_CASE("Developer settings presenter opens the benchmark modal and reloads every plugin",
          "[core][sakura][views]") {
    Mailbox mailbox;
    const auto config = DeveloperSettingsPresenter(mailbox.context()).build();
    config.onShowBenchmarks();
    REQUIRE(mailbox.last<MailOpenModal>() != nullptr);
    CHECK(mailbox.last<MailOpenModal>()->content == ModalContent::Benchmark);
    config.onReloadPlugins();
    CHECK(mailbox.count<MailReloadAllPlugins>() == 1);
}

TEST_CASE("Remote settings report codec, framerate, approval, viewer matching, and audio while the encoder stays disabled",
          "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::Remote, {1200.0f, 2400.0f});
    REQUIRE(rig.combos().size() == 1);
    auto toggles = Find<Sakura::Toggle>(rig.view.component());
    REQUIRE(toggles.size() == 3);
    auto steppers = Find<Sakura::PillStepper>(rig.view.component());
    REQUIRE(steppers.size() == 1);

    CHECK(PressLabel(rig.host, rig.view.component(), "AV1"));
    CHECK(Step(rig.host, *steppers[0], true));
    rig.choose(0, 0);
    CHECK(Press(rig.host, *toggles[0]));
    CHECK(Press(rig.host, *toggles[1]));
    CHECK(Press(rig.host, *toggles[2]));
    CHECK(rig.calls == std::vector<std::string>{"codec:1", "fps:60", "approve:true", "match:false", "audio:false"});
}

TEST_CASE("Remote settings forward only valid invite tokens", "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::Remote, {1200.0f, 2400.0f});
    auto inputs = Find<Sakura::PillInput>(rig.view.component());
    REQUIRE(inputs.size() == 8);

    CHECK(Press(rig.host, *inputs[0]));
    Type(rig.host, "living-room-screen-2026");
    Tap(rig.host, KeyCode::Enter);
    rig.show(SettingsSection::Remote, {1200.0f, 2400.0f});

    std::vector<std::string> tokens;
    for (const auto& call : rig.calls) {
        if (call.starts_with("token:")) {
            tokens.push_back(call.substr(6));
        }
    }
    REQUIRE_FALSE(tokens.empty());
    CHECK(tokens.back() == "living-room-screen-2026");
    for (const auto& token : tokens) {
        CHECK(IsRemoteTokenValid(token));
    }
}

TEST_CASE("Runtime settings pick interpreters and browse for a custom path", "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::Runtime);
    REQUIRE(rig.combos().size() == 2);

    rig.choose(1, 1);
    rig.choose(0, 1);
    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 1);
    CHECK(Press(rig.host, *buttons[0]));
    CHECK(rig.calls == std::vector<std::string>{"policy:allow", "python:/opt/homebrew/bin/python3", "cache"});

    rig.calls.clear();
    rig.choose(0, 2);
    CHECK(rig.calls.empty());
    rig.show(SettingsSection::Runtime);
    buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 2);
    CHECK(Press(rig.host, *buttons[0]));
    CHECK(rig.calls == std::vector<std::string>{"browse:", "python:/custom/python"});
}

TEST_CASE("Registry overview lists plugins by name and navigates to their pages", "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::Registry);

    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 2);
    CHECK(Press(rig.host, *buttons[0]));
    CHECK(Press(rig.host, *buttons[1]));
    CHECK(Find<Sakura::Badge>(rig.view.component()).empty());

    auto cards = Find<Sakura::SettingCard>(rig.view.component());
    REQUIRE(cards.size() == 3);
    const auto plugins = Peek::Frame(*cards[1]);
    CHECK(rig.host.click(plugins.x + 40.0f, plugins.y + 20.0f));
    CHECK(rig.host.click(plugins.x + 40.0f, plugins.bottom() - 20.0f));
    CHECK(rig.calls == std::vector<std::string>{"browse-plugins", "nav:1:", "nav:2:alpha", "nav:2:beta"});

    rig.calls.clear();
    rig.config.registry.plugins.clear();
    rig.config.registry.domains.clear();
    rig.show(SettingsSection::Registry);
    CHECK(Actions(rig.view.component()).size() == 2);
    CHECK(Find<Sakura::SettingCard>(rig.view.component()).size() == 3);
}

TEST_CASE("Registry offers plugin updates in the list and on the plugin page", "[core][sakura][views]") {
    SettingsRig rig;
    rig.config.registry.plugins[0].update = "2.0";
    rig.show(SettingsSection::Registry);

    REQUIRE(Actions(rig.view.component()).size() == 3);
    CHECK(ShownText(rig.view.component(), "Version 1.0 (Version 2.0 available)") != nullptr);
    auto* update = Pill(rig.view.component(), "Update");
    REQUIRE(update != nullptr);
    CHECK(Press(rig.host, *update));
    REQUIRE(rig.combos().size() == 1);
    rig.choose(0, 2);
    CHECK(rig.calls == std::vector<std::string>{"update:alpha", "updates:manual"});

    rig.calls.clear();
    rig.config.registry.page = RegistryPage::Plugin;
    rig.config.registry.plugin = "alpha";
    rig.show(SettingsSection::Registry);
    REQUIRE(Actions(rig.view.component()).size() == 3);
    update = Pill(rig.view.component(), "Update");
    REQUIRE(update != nullptr);
    CHECK(Press(rig.host, *update));
    CHECK(rig.calls == std::vector<std::string>{"update:alpha"});

    rig.calls.clear();
    rig.config.registry.plugins[0].updating = true;
    rig.show(SettingsSection::Registry);
    update = Pill(rig.view.component(), "Updating...");
    REQUIRE(update != nullptr);
    Press(rig.host, *update);
    CHECK(rig.calls.empty());
}

TEST_CASE("Registry plugin page removes installed plugins, reloads temporary ones, and returns to the overview",
          "[core][sakura][views]") {
    SettingsRig rig;
    rig.config.registry.page = RegistryPage::Plugin;
    rig.config.registry.plugin = "alpha";
    rig.show(SettingsSection::Registry);

    CHECK(Find<Sakura::Badge>(rig.view.component()).size() == 1);
    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 2);
    for (auto* button : buttons) {
        CHECK(Press(rig.host, *button));
    }
    CHECK(rig.calls == std::vector<std::string>{"nav:0:", "remove:alpha"});

    rig.calls.clear();
    rig.config.registry.plugin = "beta";
    rig.show(SettingsSection::Registry);
    buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 2);
    for (auto* button : buttons) {
        CHECK(Press(rig.host, *button));
    }
    CHECK(rig.calls == std::vector<std::string>{"nav:0:", "reload:beta"});

    rig.config.registry.plugin = "missing";
    rig.show(SettingsSection::Registry);
    CHECK(Find<Sakura::Badge>(rig.view.component()).empty());
    CHECK(Find<Sakura::SettingCard>(rig.view.component()).size() == 3);
}

TEST_CASE("Registry add page registers a browsed path only after the source is trusted", "[core][sakura][views]") {
    SettingsRig rig;
    rig.config.registry.page = RegistryPage::AddPlugin;
    rig.show(SettingsSection::Registry);

    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 3);
    Press(rig.host, *buttons[2]);
    CHECK(rig.calls.empty());

    CHECK(Press(rig.host, *buttons[1]));
    rig.show(SettingsSection::Registry);
    Press(rig.host, *Actions(rig.view.component())[2]);
    CHECK(rig.calls == std::vector<std::string>{"browse-plugin:"});

    auto toggles = Find<Sakura::Toggle>(rig.view.component());
    REQUIRE(toggles.size() == 1);
    CHECK(Press(rig.host, *toggles[0]));
    rig.show(SettingsSection::Registry);
    CHECK(Press(rig.host, *Actions(rig.view.component())[2]));
    CHECK(rig.calls == std::vector<std::string>{"browse-plugin:", "register:/plugins/gamma.cep"});

    rig.config.registry.page = RegistryPage::Overview;
    rig.show(SettingsSection::Registry);
    rig.config.registry.page = RegistryPage::AddPlugin;
    rig.show(SettingsSection::Registry);
    Press(rig.host, *Actions(rig.view.component())[2]);
    CHECK(rig.calls.size() == 2);
}

TEST_CASE("Intelligence settings toggle features and manage providers and models", "[core][sakura][views]") {
    SettingsRig rig;
    const auto log = [&rig](std::string entry) {
        rig.calls.push_back(std::move(entry));
    };
    rig.config.intelligence = {
        .enabled = true,
        .providers = {{.name = "openai", .status = {.label = "Ready", .tone = StatusBadge::Tone::Success}}},
        .models = {{.provider = "openai", .id = "gpt", .label = "GPT", .tags = {"128k context"}}},
        .voice = {.status = {.label = "Unsupported"}},
        .onEnabledChange = [log](bool value) { log("enabled:" + Flag(value)); },
        .onOpenAddProvider = [log] { log("add-provider"); },
        .onEditProvider = [log](const std::string& name) { log("edit:" + name); },
        .onRemoveProvider = [log](const std::string& name) { log("remove:" + name); },
        .onOpenAddModel = [log] { log("add-model"); },
        .onRemoveModel = [log](const IntelligenceSettingsView::ModelRow& model) { log("remove-model:" + model.id); },
    };
    rig.show(SettingsSection::Intelligence);

    CHECK(Find<Sakura::SettingCard>(rig.view.component()).size() == 5);
    CHECK(Find<Sakura::Badge>(rig.view.component()).size() == 4);
    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 5);
    for (auto* button : buttons) {
        CHECK(Press(rig.host, *button));
    }
    auto toggles = Find<Sakura::Toggle>(rig.view.component());
    REQUIRE(toggles.size() == 2);
    CHECK(Press(rig.host, *toggles[0]));
    CHECK(rig.calls == std::vector<std::string>{"add-provider", "edit:openai", "remove:openai", "add-model",
                                                 "remove-model:gpt", "enabled:false"});

    rig.config.intelligence.enabled = false;
    rig.config.intelligence.providers.clear();
    rig.show(SettingsSection::Intelligence);
    CHECK(Find<Sakura::SettingCard>(rig.view.component()).size() == 1);
}

TEST_CASE("Intelligence model rows keep Remove reachable when their tags overflow a narrow page",
          "[core][sakura][views]") {
    SettingsRig rig;
    std::vector<std::string> removed;
    rig.config.intelligence = {
        .enabled = true,
        .models = {{.provider = "openrouter", .id = "anthropic/claude", .label = "Claude",
                    .tags = {"1M context", "$15.00 in", "$75.00 out", "Reasoning", "Vision"}}},
        .onRemoveModel = [&](const IntelligenceSettingsView::ModelRow& model) { removed.push_back(model.id); },
    };
    rig.config.section = SettingsSection::Intelligence;
    rig.view.update(rig.config);
    rig.ModalRig::show({.content = &rig.view.component(), .size = Extent2D<F32>{800.0f, 900.0f}});

    std::vector<Sakura::Component*> removes;
    for (auto* button : Actions(rig.view.component())) {
        if (Peek::Frame(*button).width > 0.0f) {
            removes.push_back(button);
        }
    }
    REQUIRE_FALSE(removes.empty());
    auto* remove = removes.back();
    const auto cards = Find<Sakura::SettingCard>(rig.view.component());
    REQUIRE(cards.size() >= 3);
    CHECK(Peek::Frame(*remove).right() <= Peek::Frame(*cards[2]).right());
    CHECK(Press(rig.host, *remove));
    CHECK(removed == std::vector<std::string>{"anthropic/claude"});
}

TEST_CASE("Intelligence provider page tests the draft and returns to the overview", "[core][sakura][views]") {
    SettingsRig rig;
    const auto log = [&rig](std::string entry) {
        rig.calls.push_back(std::move(entry));
    };
    Settings::Intelligence::Provider preset;
    preset.name = "Local";
    preset.host = "http://localhost:11434";
    rig.config.intelligence.page = IntelligencePage::Provider;
    rig.config.intelligence.provider = {
        .defaultPreset = "Custom",
        .session = 1,
        .presets = {{.label = "Custom", .description = "Any compatible endpoint.", .provider = preset}},
        .isValid = [](const Settings::Intelligence::Provider&) { return true; },
        .onTest = [log](const Settings::Intelligence::Provider& provider, const std::string&, U64) {
            log("test:" + provider.name);
        },
        .onAdd = [log](const Settings::Intelligence::Provider& provider, const std::string&) {
            log("add:" + provider.name);
        },
    };
    rig.config.intelligence.onNavigate = [log](IntelligencePage page) {
        log(page == IntelligencePage::Overview ? "back" : "navigate");
    };
    rig.config.section = SettingsSection::Intelligence;
    rig.view.update(rig.config);
    rig.ModalRig::show({.content = &rig.view.component(), .size = Extent2D<F32>{1200.0f, 1180.0f}});

    CHECK(Find<Sakura::SettingCard>(rig.view.component()).size() == 3);
    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 3);
    for (auto* button : buttons) {
        Press(rig.host, *button);
    }
    CHECK(rig.calls == std::vector<std::string>{"back", "test:Local"});
}

TEST_CASE("Intelligence model page lists models and adds the chosen one", "[core][sakura][views]") {
    SettingsRig rig;
    const auto log = [&rig](std::string entry) {
        rig.calls.push_back(std::move(entry));
    };
    rig.config.intelligence.page = IntelligencePage::AddModel;
    rig.config.intelligence.model = {
        .models = {
            {.model = {.provider = "openai", .id = "gpt-a"}, .label = "GPT A"},
            {.model = {.provider = "openai", .id = "gpt-b"}, .label = "GPT B"},
        },
        .status = "2 of 2 models shown.",
        .onCommit = [log](const Settings::Intelligence::Model& model) { log("commit:" + model.id); },
    };
    rig.config.intelligence.onNavigate = [log](IntelligencePage page) {
        log(page == IntelligencePage::Overview ? "back" : "navigate");
    };
    rig.show(SettingsSection::Intelligence);

    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 3);
    for (auto* button : buttons) {
        CHECK(Press(rig.host, *button));
    }
    CHECK(rig.calls == std::vector<std::string>{"back", "commit:gpt-a", "commit:gpt-b"});

    rig.config.intelligence.model.models.clear();
    rig.show(SettingsSection::Intelligence);
    CHECK(Actions(rig.view.component()).size() == 1);
    CHECK(Find<Sakura::SettingCard>(rig.view.component()).size() == 1);
}

TEST_CASE("About settings check for updates, send feedback, and list info tables", "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::About);

    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 2);
    CHECK(Press(rig.host, *buttons[0]));
    CHECK(Press(rig.host, *buttons[1]));
    CHECK(rig.calls == std::vector<std::string>{"check", "feedback"});
    CHECK(Find<Sakura::Table>(rig.view.component()).empty());
    CHECK(Find<AboutInfoTable>(rig.view.component()).size() == 1);
}

TEST_CASE("About update card offers the action for each update state", "[core][sakura][views]") {
    Scene scene{kWide};
    std::vector<std::string> calls;
    AboutUpdateCard card;
    Stage stage(card, {100.0f, 100.0f, 600.0f, 400.0f});
    const auto show = [&](AboutUpdateCard::Config config) {
        config.version = "CyberEther v1.0";
        config.updateVersion = "v2.0";
        config.onCheckForUpdates = [&] { calls.push_back("check"); };
        config.onDownloadUpdate = [&] { calls.push_back("download"); };
        config.onApplyUpdate = [&] { calls.push_back("apply"); };
        card.update(config);
        stage.place(scene.ctx);
        auto buttons = Actions(card);
        for (auto* button : buttons) {
            Press(stage.host, *button);
        }
        return buttons.size();
    };

    CHECK(show({}) == 1);
    CHECK(show({.supported = true, .checking = true}) == 1);
    CHECK(calls.empty());
    CHECK(show({.supported = true}) == 1);
    CHECK(show({.supported = true, .updateAvailable = true, .releaseNotes = "Fixes"}) == 1);
    CHECK(show({.supported = true, .ready = true}) == 1);
    CHECK(show({.supported = true, .applying = true}) == 1);
    CHECK(calls == std::vector<std::string>{"check", "download", "apply"});

    CHECK(show({.supported = true, .downloading = true, .progress = 0.5f}) == 0);
    CHECK(Find<Sakura::ProgressBar>(card).size() == 1);
}

TEST_CASE("Legal settings show the license with a full licenses button",
          "[core][sakura][views]") {
    SettingsRig rig;
    rig.show(SettingsSection::Legal);

    CHECK(Find<Sakura::SettingCard>(rig.view.component()).size() == 2);
    CHECK(Find<Sakura::Badge>(rig.view.component()).empty());
    auto buttons = Actions(rig.view.component());
    REQUIRE(buttons.size() == 1);
    CHECK(Press(rig.host, *buttons[0]));
    CHECK(rig.calls == std::vector<std::string>{"licenses"});
}

TEST_CASE("File picker entries select on click and navigate or open on double click",
          "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    FilePickerView view;
    view.update(PickerState(mailbox, FilePickerMode::Open, "/srv/flows/radio"));
    rig.show(view.layer());
    CHECK(Peek::Frame(*view.layer().content).width == 720.0f - 24.0f);

    auto entries = Find<Sakura::NavigationItem>(*view.layer().content);
    REQUIRE(entries.size() == 2);
    CHECK(Press(rig.host, *entries[0]));
    REQUIRE(mailbox.last<MailFilePickerSelect>() != nullptr);
    CHECK(mailbox.last<MailFilePickerSelect>()->generation == 7);
    CHECK(mailbox.last<MailFilePickerSelect>()->path == "/srv/flows/radio/sub");

    mailbox.mails.clear();
    DoublePress(rig.host, *entries[0]);
    REQUIRE(mailbox.mails.size() == 1);
    CHECK(mailbox.mails[0].get<MailFilePickerNavigate>().path == "/srv/flows/radio/sub");

    mailbox.mails.clear();
    DoublePress(rig.host, *entries[1]);
    REQUIRE(mailbox.mails.size() == 2);
    CHECK(mailbox.mails[0].get<MailFilePickerSelect>().path == "/srv/flows/radio/a.yml");
    CHECK(mailbox.mails[1].get<MailFilePickerConfirm>().generation == 7);
}

TEST_CASE("File picker open button needs a selected file and the close button cancels",
          "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    FilePickerView view;
    view.update(PickerState(mailbox, FilePickerMode::Open, "/srv/flows"));
    rig.show(view.layer());

    auto buttons = Buttons(*view.layer().content);
    REQUIRE_FALSE(buttons.empty());
    Press(rig.host, *buttons.back());
    CHECK(mailbox.mails.empty());

    mailbox.state.filePicker.selectedPath = "/srv/flows/sub";
    view.update(FilePickerPresenter(mailbox.context()).build());
    rig.show(view.layer());
    Press(rig.host, *Buttons(*view.layer().content).back());
    CHECK(mailbox.mails.empty());

    mailbox.state.filePicker.selectedPath = "/srv/flows/a.yml";
    view.update(FilePickerPresenter(mailbox.context()).build());
    rig.show(view.layer());
    CHECK(Press(rig.host, *Buttons(*view.layer().content).back()));
    CHECK(mailbox.count<MailFilePickerConfirm>() == 1);

    CHECK(Press(rig.host, rig.close()));
    REQUIRE(mailbox.last<MailFilePickerCancel>() != nullptr);
    CHECK(mailbox.last<MailFilePickerCancel>()->generation == 7);
}

TEST_CASE("File picker breadcrumbs navigate to parent folders and collapse deep paths",
          "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    FilePickerView view;
    view.update(PickerState(mailbox, FilePickerMode::Open, "/srv/flows/radio/fm"));
    rig.show(view.layer());

    auto buttons = Buttons(*view.layer().content);
    REQUIRE(buttons.size() == 3);
    CHECK(Press(rig.host, *buttons[1]));
    CHECK(Press(rig.host, *buttons[0]));
    REQUIRE(mailbox.mails.size() == 2);
    CHECK(mailbox.mails[0].get<MailFilePickerNavigate>().path == "/srv/flows/radio");
    CHECK(mailbox.mails[1].get<MailFilePickerNavigate>().path == "/srv/flows");

    mailbox.mails.clear();
    view.update(PickerState(mailbox, FilePickerMode::Open, "/srv/flows/a/b/c/d"));
    rig.show(view.layer());
    buttons = Buttons(*view.layer().content);
    REQUIRE(buttons.size() == 4);
    CHECK(Press(rig.host, *buttons[1]));
    CHECK(Press(rig.host, *buttons[2]));
    REQUIRE(mailbox.mails.size() == 2);
    CHECK(mailbox.mails[0].get<MailFilePickerNavigate>().path == "/srv/flows/a/b");
    CHECK(mailbox.mails[1].get<MailFilePickerNavigate>().path == "/srv/flows/a/b/c");
}

TEST_CASE("File picker save button follows the filename and the overwrite prompt", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    FilePickerView view;
    const auto confirm = [&] {
        view.update(FilePickerPresenter(mailbox.context()).build());
        rig.show(view.layer());
        CHECK(Find<Sakura::TextInput>(*view.layer().content).size() == 1);
        Press(rig.host, *Buttons(*view.layer().content).back());
        return mailbox.count<MailFilePickerConfirm>();
    };
    PickerState(mailbox, FilePickerMode::Save, "/srv/flows");

    CHECK(confirm() == 0);
    mailbox.state.filePicker.filename = "out.yml";
    CHECK(confirm() == 1);
    mailbox.state.filePicker.overwritePending = true;
    CHECK(confirm() == 2);
    mailbox.state.filePicker.overwritePending = false;
    mailbox.state.filePicker.filename.clear();
    CHECK(confirm() == 2);
    mailbox.state.filePicker.generation = 8;
    mailbox.state.filePicker.filename = "next.yml";
    CHECK(confirm() == 3);
    CHECK(mailbox.last<MailFilePickerConfirm>()->generation == 8);
}

TEST_CASE("Inactive file pickers and empty folders show no entries", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    FilePickerView view;
    view.update(FilePickerPresenter(mailbox.context()).build());
    CHECK(view.layer().content == nullptr);

    PickerState(mailbox, FilePickerMode::Open, "/srv/flows");
    mailbox.state.filePicker.entries.clear();
    view.update(FilePickerPresenter(mailbox.context()).build());
    rig.show(view.layer());
    CHECK(Find<Sakura::NavigationItem>(*view.layer().content).empty());
    CHECK(rig.modal.covers({10.0f, 10.0f}));
}

TEST_CASE("Benchmark modal runs and resets through the presenter", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    BenchmarkView view;
    const auto show = [&] {
        view.update(BenchmarkModalPresenter(mailbox.context()).build());
        rig.show({.content = &view.component()});
        return Buttons(view.component());
    };

    auto buttons = show();
    REQUIRE(buttons.size() == 2);
    CHECK(Press(rig.host, *buttons[0]));
    Press(rig.host, *buttons[1]);
    CHECK(mailbox.count<MailRunBenchmark>() == 1);
    CHECK(mailbox.count<MailResetBenchmark>() == 0);
    CHECK(Find<Sakura::Table>(view.component()).empty());

    mailbox.state.benchmark.results = {
        {"fft", {{.name = "cpu", .opsPerSec = 10.0, .msPerOp = 0.1, .error = 0.01}}},
        {"filter", {{.name = "cpu", .opsPerSec = 5.0, .msPerOp = 0.2, .error = 0.02}}},
    };
    buttons = show();
    CHECK(Press(rig.host, *buttons[1]));
    CHECK(mailbox.count<MailResetBenchmark>() == 1);
    CHECK(Find<Sakura::Table>(view.component()).size() == 2);

    mailbox.state.benchmark.running = true;
    buttons = show();
    Press(rig.host, *buttons[0]);
    Press(rig.host, *buttons[1]);
    CHECK(mailbox.count<MailRunBenchmark>() == 1);
    CHECK(mailbox.count<MailResetBenchmark>() == 1);
    CHECK(Find<Sakura::ProgressBar>(view.component()).size() == 1);
}

TEST_CASE("Benchmark module combo reports the chosen module", "[core][sakura][views]") {
    Scene scene{kWide};
    std::vector<std::string> modules;
    BenchmarkView view;
    view.update({
        .moduleOptions = {"All", "FFT", "Filter"},
        .selectedModule = "All",
        .onModuleChange = [&](const std::string& module) { modules.push_back(module); },
    });
    Stage stage(view.component(), {100.0f, 100.0f, 600.0f, 700.0f});
    stage.place(scene.ctx);

    auto combos = Find<Sakura::Combo>(view.component());
    REQUIRE(combos.size() == 1);
    Choose(stage.host, scene.ctx, kWide, *combos[0], 2);
    CHECK(modules == std::vector<std::string>{"Filter"});
}

TEST_CASE("Remote section starts streaming or opens the remote settings", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    mailbox.state.remote.supported = true;
    mailbox.state.remote.config.broker.address = "127.0.0.1";
    mailbox.state.remote.config.broker.port = 9000;
    mailbox.state.remote.config.video.framerate = 60;
    RemoteSectionView view;
    view.update(RemoteSectionPresenter(mailbox.context()).build().value());
    rig.show({.content = &view.component()});

    auto buttons = Buttons(view.component());
    REQUIRE(buttons.size() == 2);
    CHECK(Press(rig.host, *buttons[0]));
    CHECK(Press(rig.host, *buttons[1]));
    REQUIRE(mailbox.mails.size() == 2);
    const auto& start = mailbox.mails[0].get<MailStartRemote>();
    CHECK(start.config.broker.address == "127.0.0.1");
    CHECK(start.config.broker.port == 9000);
    CHECK(start.config.video.framerate == 60);
    CHECK(mailbox.mails[1].get<MailOpenSettings>().section == SettingsSection::Remote);
}

TEST_CASE("Remote section shares the invite and approves or removes viewers", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    auto& remote = mailbox.state.remote;
    remote.supported = true;
    remote.started = true;
    remote.inviteUrl = "https://cyberether.org/remote/abc";
    remote.clients = {{.sessionId = "approved-777777"}, {.sessionId = "session-abcdef12"}};
    remote.waitlist = {"session-abcdef12", "zz-pending9"};
    RemoteSectionView view;
    view.update(RemoteSectionPresenter(mailbox.context()).build().value());
    rig.show({.content = &view.component()});

    auto buttons = Buttons(view.component());
    REQUIRE(buttons.size() == 9);
    for (auto* button : buttons) {
        Press(rig.host, *button);
    }
    std::vector<std::string> calls;
    for (const auto& mail : mailbox.mails) {
        if (mail.is<MailStopRemote>()) {
            calls.push_back("stop");
        } else if (const auto* settings = mail.getIf<MailOpenSettings>()) {
            calls.push_back(settings->section == SettingsSection::Remote ? "settings" : "other");
        } else if (const auto* modal = mail.getIf<MailOpenModal>()) {
            calls.push_back(modal->content == ModalContent::RemoteQr ? "qr" : "other");
        } else if (const auto* copy = mail.getIf<MailCopyText>()) {
            calls.push_back("copy:" + copy->value);
        } else if (const auto* approve = mail.getIf<MailApproveRemoteClient>()) {
            calls.push_back("approve:" + approve->sessionId);
        } else if (const auto* remove = mail.getIf<MailRemoveRemoteClient>()) {
            calls.push_back("remove:" + remove->sessionId);
        }
    }
    CHECK(calls == std::vector<std::string>{
                       "stop",
                       "settings",
                       "qr",
                       "copy:https://cyberether.org/remote/abc",
                       "remove:approved-777777",
                       "approve:session-abcdef12",
                       "remove:session-abcdef12",
                       "approve:zz-pending9",
                       "remove:zz-pending9",
                   });
    CHECK(ShownText(view.component(), "777777") != nullptr);
    CHECK(ShownText(view.component(), "CDEF12") != nullptr);
    CHECK(ShownText(view.component(), "NDING9") != nullptr);
}

TEST_CASE("Remote viewers that share a display code stay distinct", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    auto& remote = mailbox.state.remote;
    remote.supported = true;
    remote.started = true;
    remote.waitlist = {"first-abcdef", "second-abcdef"};
    RemoteSectionView view;
    view.update(RemoteSectionPresenter(mailbox.context()).build().value());
    rig.show({.content = &view.component()});

    U64 codes = 0;
    for (auto* text : Find<Sakura::Text>(view.component())) {
        codes += text->config().str == "ABCDEF" ? 1 : 0;
    }
    CHECK(codes == 2);
    const auto approves = IconButtons(view.component(), ICON_LC_CHECK);
    const auto removes = IconButtons(view.component(), ICON_LC_X);
    REQUIRE(approves.size() == 2);
    REQUIRE(removes.size() == 2);
    for (U64 row = 0; row < 2; ++row) {
        CHECK(Press(rig.host, *approves[row]));
        CHECK(Press(rig.host, *removes[row]));
    }
    REQUIRE(mailbox.mails.size() == 4);
    CHECK(mailbox.mails[0].get<MailApproveRemoteClient>().sessionId == "first-abcdef");
    CHECK(mailbox.mails[1].get<MailRemoveRemoteClient>().sessionId == "first-abcdef");
    CHECK(mailbox.mails[2].get<MailApproveRemoteClient>().sessionId == "second-abcdef");
    CHECK(mailbox.mails[3].get<MailRemoveRemoteClient>().sessionId == "second-abcdef");
}

TEST_CASE("Remote viewer refresh during a press does not retarget the click", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    auto& remote = mailbox.state.remote;
    remote.supported = true;
    remote.started = true;
    remote.clients = {{.sessionId = "viewer-aaaaaa"}, {.sessionId = "viewer-bbbbbb"}};
    RemoteSectionView view;
    view.update(RemoteSectionPresenter(mailbox.context()).build().value());
    rig.show({.content = &view.component()});

    auto removes = IconButtons(view.component(), ICON_LC_X);
    REQUIRE(removes.size() == 2);
    const auto point = Center(*removes.front());
    CHECK(rig.host.send(Mouse(MouseEventType::Click, point.x, point.y)));

    remote.clients = {{.sessionId = "viewer-bbbbbb"}, {.sessionId = "viewer-aaaaaa"}};
    view.update(RemoteSectionPresenter(mailbox.context()).build().value());
    rig.place();
    rig.host.send(Mouse(MouseEventType::Release, point.x, point.y));
    CHECK(mailbox.count<MailRemoveRemoteClient>() == 0);

    CHECK(rig.host.send(Mouse(MouseEventType::Click, point.x, point.y)));
    remote.clients = {{.sessionId = "viewer-aaaaaa"}};
    view.update(RemoteSectionPresenter(mailbox.context()).build().value());
    rig.place();
    rig.host.send(Mouse(MouseEventType::Release, point.x, point.y));
    CHECK(mailbox.count<MailRemoveRemoteClient>() == 0);

    remote.clients = {{.sessionId = "viewer-bbbbbb"}};
    view.update(RemoteSectionPresenter(mailbox.context()).build().value());
    rig.place();
    removes = IconButtons(view.component(), ICON_LC_X);
    REQUIRE(removes.size() == 1);
    CHECK(Press(rig.host, *removes.front()));
    REQUIRE(mailbox.count<MailRemoveRemoteClient>() == 1);
    CHECK(mailbox.last<MailRemoveRemoteClient>()->sessionId == "viewer-bbbbbb");
}

TEST_CASE("Dependency review installs approved requests through the presenter", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    auto& request = mailbox.state.runtime.dependencyRequest;
    request.generation = 3;
    request.state = PythonDependencyRequestState::ApprovalRequired;
    request.dependencies = {{.requirement = "numpy>=1.0", .block = "fft-python"}, {.requirement = "scipy"}};
    mailbox.state.runtime.dependencyGeneration = 3;
    DependencyReviewView view;
    const auto show = [&] {
        const auto config = DependencyReviewModalPresenter(mailbox.context()).build();
        view.update(config);
        rig.show({.content = &view.component(), .size = Extent2D<F32>{DependencyReviewView::Width, 0.0f},
                  .closeButton = false});
        return config;
    };

    auto config = show();
    REQUIRE(config.dependencies.size() == 2);
    CHECK(config.dependencies[0].requestedBy == "fft");
    CHECK(config.installEnabled);
    CHECK(Find<Sakura::Table>(view.component()).size() == 1);
    CHECK(Buttons(view.component()).empty());
    auto* install = Pill(view.component(), "Install Packages");
    REQUIRE(install != nullptr);
    CHECK(Press(rig.host, *install));
    REQUIRE(mailbox.last<MailInstallPythonDependencies>() != nullptr);
    CHECK(mailbox.last<MailInstallPythonDependencies>()->generation == 3);

    auto* later = Pill(view.component(), "Not Now");
    REQUIRE(later != nullptr);
    CHECK(Press(rig.host, *later));
    CHECK(mailbox.last<MailCloseModal>() != nullptr);

    request.state = PythonDependencyRequestState::Installing;
    config = show();
    CHECK_FALSE(config.terminal.has_value());
    request.output = "Collecting numpy\r\n";
    config = show();
    CHECK(config.terminal.has_value() == TerminalSession::Supported());
    if (config.terminal.has_value()) {
        CHECK(config.terminal->screen == &mailbox.state.runtime.dependencyConsole);
        CHECK(Find<Sakura::Terminal>(view.component()).size() == 1);
        CHECK(Find<Sakura::LogView>(view.component()).empty());
        config.terminal->onResize({.columns = 90, .rows = 18, .cellWidth = 8.0f, .cellHeight = 16.0f});
        REQUIRE(mailbox.last<MailDependencyConsoleInput>() != nullptr);
        CHECK(std::get<Sakura::Terminal::Grid>(mailbox.last<MailDependencyConsoleInput>()->input).columns == 90);
    }
    request.state = PythonDependencyRequestState::ApprovalRequired;
    request.output.clear();

    mailbox.mails.clear();
    mailbox.state.runtime.dependencyGeneration = 4;
    config = show();
    CHECK(config.stale);
    Press(rig.host, *Pill(view.component(), "Install Packages"));
    CHECK(mailbox.mails.empty());
}

TEST_CASE("Dependency review layout follows the install state", "[core][sakura][views]") {
    using State = DependencyReviewView::State;
    ModalRig rig;
    DependencyReviewView view;
    const auto show = [&](DependencyReviewView::Config config) {
        config.dependencies = {{.requirement = "numpy", .requestedBy = "graph / fft"}};
        view.update(std::move(config));
        rig.show({.content = &view.component(), .size = Extent2D<F32>{DependencyReviewView::Width, 0.0f},
                  .closeButton = false});
    };
    const auto tables = [&] {
        return Find<Sakura::Table>(view.component()).size();
    };
    const auto logs = [&] {
        return Find<Sakura::LogView>(view.component()).size();
    };
    const auto has = [&](const char* label) {
        return Pill(view.component(), label) != nullptr;
    };

    show({.state = State::Review, .installEnabled = true});
    CHECK(tables() == 1);
    CHECK(logs() == 0);
    CHECK(has("Not Now"));
    CHECK(has("Install Package"));

    show({.state = State::Installing});
    CHECK(tables() == 0);
    CHECK(logs() == 1);
    CHECK(has("Close"));
    CHECK_FALSE(has("Install Package"));

    show({.state = State::Installing, .output = "Collecting numpy", .terminal = Sakura::Terminal::Config{}});
    CHECK(logs() == 0);
    CHECK(Find<Sakura::Terminal>(view.component()).size() == 1);

    show({.state = State::Installed});
    CHECK(tables() == 0);
    CHECK(has("Done"));

    show({.state = State::Denied});
    CHECK(tables() == 1);
    CHECK(has("Close"));
    CHECK_FALSE(has("Install Package"));

    show({.state = State::Failed, .approved = true, .installEnabled = true});
    CHECK(tables() == 0);
    CHECK(logs() == 1);
    CHECK(has("Try Again"));

    show({.state = State::Failed, .approved = false, .installEnabled = true});
    CHECK(tables() == 1);
    CHECK(has("Install Package"));

    view.update({.state = State::Review});
    rig.place();
    CHECK(tables() == 0);
}

TEST_CASE("Flowgraph info modal saves to the browsed path and resets it when the flowgraph or its path changes",
          "[core][sakura][views]") {
    ModalRig rig;
    std::vector<std::string> saved;
    std::vector<std::string> browsed;
    U64 closed = 0;
    FlowgraphInfoView view;
    FlowgraphInfoView::Config config{
        .flowgraphId = "a",
        .title = "Radio",
        .path = "/flows/a.yml",
        .onBrowse = [&](const std::string& current, std::function<void(std::string)> onSelect) {
            browsed.push_back(current);
            onSelect("/flows/b.yml");
        },
        .onSave = [&](const std::string& path) { saved.push_back(path); },
        .onClose = [&] { ++closed; },
    };
    const auto show = [&] {
        view.update(config);
        rig.show({.content = &view.component(), .size = Extent2D<F32>{FlowgraphInfoView::Width, 0.0f},
                  .closeButton = false});
    };
    const auto save = [&] {
        show();
        auto* pill = Pill(view.component(), "Save Flowgraph");
        REQUIRE(pill != nullptr);
        Press(rig.host, *pill);
    };
    const auto browse = [&] {
        show();
        for (auto* pill : Find<Sakura::PillButton>(view.component())) {
            if (pill != Pill(view.component(), "Save Flowgraph") && pill != Pill(view.component(), "Cancel")) {
                return Press(rig.host, *pill);
            }
        }
        return false;
    };

    show();
    CHECK(Buttons(view.component()).empty());
    CHECK(Find<Sakura::PillButton>(view.component()).size() == 3);
    CHECK(Find<Sakura::PillInput>(view.component()).size() == 4);
    CHECK(Find<Sakura::CodeEditor>(view.component()).size() == 2);

    save();
    CHECK(browse());
    CHECK(browsed == std::vector<std::string>{"/flows/a.yml"});
    save();

    config.path = "/flows/c.yml";
    save();

    config.flowgraphId = "c";
    save();
    CHECK(saved == std::vector<std::string>{"/flows/a.yml", "/flows/b.yml", "/flows/c.yml", "/flows/c.yml"});

    config.path = "/flows/c.txt";
    save();
    CHECK(saved.size() == 4);

    show();
    auto* cancel = Pill(view.component(), "Cancel");
    REQUIRE(cancel != nullptr);
    CHECK(Press(rig.host, *cancel));
    CHECK(closed == 1);
}

TEST_CASE("Feedback modal submits only within the length limits and while idle", "[core][sakura][views]") {
    ModalRig rig;
    U64 submitted = 0;
    U64 closed = 0;
    FeedbackView view;
    const auto show = [&](std::string text, FeedbackView::Config::Status status) {
        view.update({.text = std::move(text), .minLength = 10, .maxLength = 40, .status = status,
                     .onSubmit = [&] { ++submitted; }, .onClose = [&] { ++closed; }});
        rig.show({.content = &view.component(), .size = Extent2D<F32>{520.0f, 0.0f}, .closeButton = false});
        CHECK(Buttons(view.component()).empty());
        CHECK(Find<Sakura::PillButton>(view.component()).size() == 2);
    };
    const auto submit = [&](std::string text, FeedbackView::Config::Status status) {
        show(std::move(text), status);
        const bool sending = status == FeedbackView::Config::Status::Submitting;
        auto* send = Pill(view.component(), sending ? "Sending..." : "Send Feedback");
        REQUIRE(send != nullptr);
        Press(rig.host, *send);
        return submitted;
    };

    CHECK(submit("too short", FeedbackView::Config::Status::Idle) == 0);
    CHECK(submit("long enough feedback", FeedbackView::Config::Status::Idle) == 1);
    CHECK(submit(std::string(41, 'x'), FeedbackView::Config::Status::Idle) == 1);
    CHECK(submit("long enough feedback", FeedbackView::Config::Status::Submitting) == 1);

    show("long enough feedback", FeedbackView::Config::Status::Idle);
    auto* cancel = Pill(view.component(), "Cancel");
    REQUIRE(cancel != nullptr);
    CHECK(Press(rig.host, *cancel));
    CHECK(closed == 1);
    CHECK(submitted == 1);
}

TEST_CASE("Feedback modal block report mode shows debug info editor and submits combined length",
          "[core][sakura][views]") {
    ModalRig rig;
    U64 submitted = 0;
    std::string userText;
    std::string debugText = "Block: fft_1 (type: fft)\nError: invalid shape";
    FeedbackView view;
    const auto show = [&] {
        view.update({
            .text = userText,
            .debugInfo = debugText,
            .blockReport = true,
            .minLength = 10,
            .maxLength = 120,
            .status = FeedbackView::Config::Status::Idle,
            .onTextChange = [&](const std::string& value) { userText = value; },
            .onDebugInfoChange = [&](const std::string& value) { debugText = value; },
            .onSubmit = [&] { ++submitted; },
        });
        rig.show({.content = &view.component(), .size = Extent2D<F32>{520.0f, 0.0f}, .closeButton = false});
    };

    show();
    CHECK(Find<Sakura::CodeEditor>(view.component()).size() == 2);
    auto* send = Pill(view.component(), "Send Report");
    REQUIRE(send != nullptr);
    CHECK(Press(rig.host, *send));
    CHECK(submitted == 1);

    userText = std::string(100, 'x');
    show();
    send = Pill(view.component(), "Send Report");
    REQUIRE(send != nullptr);
    Press(rig.host, *send);
    CHECK(submitted == 1);

    // Reopening with a new session recreates both editors so local edits and undo history cannot leak across cancels.
    const std::string originalDebug = "Block: fft_1 (type: fft)\nError: invalid shape";
    std::string liveDebug = originalDebug;
    view.update({
        .session = 1,
        .text = "",
        .debugInfo = originalDebug,
        .blockReport = true,
        .minLength = 10,
        .maxLength = 120,
        .status = FeedbackView::Config::Status::Idle,
        .onDebugInfoChange = [&](const std::string& value) { liveDebug = value; },
    });
    rig.show({.content = &view.component(), .size = Extent2D<F32>{520.0f, 0.0f}, .closeButton = false});
    auto grids = Find<Sakura::TextGrid>(view.component());
    REQUIRE(grids.size() == 2);
    auto* firstDebugGrid = grids[1];

    // Reopen on a new session with the same configured debug text without echoing any intermediate edit.
    view.update({
        .session = 2,
        .text = "",
        .debugInfo = originalDebug,
        .blockReport = true,
        .minLength = 10,
        .maxLength = 120,
        .status = FeedbackView::Config::Status::Idle,
    });
    rig.show({.content = &view.component(), .size = Extent2D<F32>{520.0f, 0.0f}, .closeButton = false});
    grids = Find<Sakura::TextGrid>(view.component());
    REQUIRE(grids.size() == 2);
    CHECK(grids[1] != firstDebugGrid);
}

TEST_CASE("Crash report modal shows the report and sends or dismisses it", "[core][sakura][views]") {
    ModalRig rig;
    U64 submitted = 0;
    U64 dismissed = 0;
    CrashReportView view;
    view.update({.report = "CyberEther Crash Report 1\nsignal 11\n", .count = 1,
                 .onSubmit = [&] { ++submitted; }, .onDismiss = [&] { ++dismissed; }});
    rig.show({.content = &view.component(), .size = Extent2D<F32>{CrashReportView::Width, 0.0f},
              .closeButton = false});
    CHECK(Buttons(view.component()).empty());
    CHECK(Find<Sakura::PillButton>(view.component()).size() == 2);
    CHECK(Find<Sakura::LogView>(view.component()).size() == 1);

    auto* send = Pill(view.component(), "Send Report");
    REQUIRE(send != nullptr);
    CHECK(Press(rig.host, *send));
    CHECK(submitted == 1);
    CHECK(dismissed == 0);

    auto* dismiss = Pill(view.component(), "Don't Send");
    REQUIRE(dismiss != nullptr);
    CHECK(Press(rig.host, *dismiss));
    CHECK(submitted == 1);
    CHECK(dismissed == 1);
}

TEST_CASE("Modal views settle under identical updates", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    mailbox.state.remote.started = true;
    mailbox.state.remote.inviteUrl = "https://cyberether.org/remote/abc";
    mailbox.state.remote.waitlist = {"session-1"};
    mailbox.state.benchmark.results = {{"fft", {{.name = "cpu", .opsPerSec = 1.0, .msPerOp = 1.0, .error = 0.0}}}};
    mailbox.state.runtime.dependencyRequest = {
        .generation = 1,
        .state = PythonDependencyRequestState::ApprovalRequired,
        .dependencies = {{.requirement = "numpy"}},
    };
    mailbox.state.runtime.dependencyGeneration = 1;
    mailbox.state.crashReport = {.reports = {"pending.crash"}, .preview = "CyberEther Crash Report 1\nsignal 11\n"};
    Frames frames(rig.host, kWide, rig.scene.ctx);
    ModalView view;

    for (const auto content : {ModalContent::About, ModalContent::Benchmark, ModalContent::Dependencies,
                               ModalContent::RemoteQr, ModalContent::CrashReport}) {
        mailbox.state.modal.content = content;
        const auto update = [&] {
            view.update(ModalPresenter(mailbox.context()).build());
            rig.modal.update(view.layer());
        };
        CHECK(Settles(frames, update));
    }
}

TEST_CASE("Modal layer opens, closes, and reopens through its close button without rebuilding",
          "[core][sakura][views]") {
    KeyedModalRig rig;
    Mailbox mailbox;
    ModalView view;
    rig.update = [&] {
        if (mailbox.count<MailCloseModal>() > 0) {
            mailbox.state.modal.content.reset();
        }
        mailbox.mails.clear();
        view.update(ModalPresenter(mailbox.context()).build());
        rig.modal.update(view.layer());
    };
    const auto step = [&] {
        return rig.frame();
    };
    const Extent2D<F32> away = {20.0f, 20.0f};
    REQUIRE(rig.settles());
    const U64 rebuilds = rig.frames.rebuilds;

    for (U64 round = 0; round < 2; ++round) {
        CAPTURE(round);
        mailbox.state.modal.content = ModalContent::About;
        const auto opened = rig.frame();
        CHECK_FALSE(opened.rebuilt);
        CHECK(opened.repainted);
        CHECK(rig.settles());
        CHECK(rig.move(away).clean());

        auto& close = *Find<Sakura::Button>(rig.modal).back();
        CheckHover(rig.host, step, close, away);
        CHECK(Press(rig.host, close));
        const auto closed = rig.frame();
        CHECK_FALSE(closed.rebuilt);
        CHECK(closed.repainted);
        CHECK_FALSE(mailbox.state.modal.content.has_value());
        CHECK_FALSE(rig.modal.covers({800.0f, 600.0f}));
        CHECK(rig.settles());
    }
    CHECK(rig.frames.rebuilds == rebuilds);
}

TEST_CASE("Rename and feedback modal buttons and fields repaint without rebuilding and settle",
          "[core][sakura][views]") {
    KeyedModalRig rig;
    const auto step = [&] {
        return rig.frame();
    };
    const Extent2D<F32> away = {20.0f, 20.0f};
    std::vector<std::string> calls;
    U64 closes = 0;

    RenameBlockView rename;
    rig.update = [&] {
        rename.update({.oldName = "fft", .onRename = [&](const std::string& name) { calls.push_back(name); }});
        rig.modal.update({.content = &rename.component(), .onClose = [&] { ++closes; }});
    };
    REQUIRE(rig.settles());
    const U64 rebuilds = rig.frames.rebuilds;
    auto inputs = Find<Sakura::TextInput>(rename.component());
    REQUIRE(inputs.size() == 1);
    CHECK(inputs[0]->focused());
    auto& confirm = *Buttons(rename.component()).at(0);
    CHECK(rig.move(Center(confirm)).clean());
    CHECK(rig.move(away).clean());
    CHECK(RepaintOnly(rig.click(Center(*inputs[0]))));
    CHECK(rig.settles());
    CHECK(RepaintOnly(rig.type("2")));
    CHECK(rig.settles());
    CheckHover(rig.host, step, confirm, away);
    CHECK(Press(rig.host, confirm));
    CHECK(Kept(rig.frame()));
    CHECK(rig.settles());
    CHECK(calls.back() == "fft2");

    FeedbackView feedback;
    std::string text;
    U64 submitted = 0;
    rig.update = [&] {
        feedback.update({
            .text = text,
            .minLength = 10,
            .maxLength = 40,
            .onTextChange = [&](const std::string& value) { text = value; },
            .onSubmit = [&] { ++submitted; },
        });
        rig.modal.update({.content = &feedback.component(), .size = Extent2D<F32>{520.0f, 0.0f}, .closeButton = false});
    };
    CHECK_FALSE(rig.frame().rebuilt);
    CHECK(rig.settles());
    auto editors = Find<Sakura::TextGrid>(feedback.component());
    REQUIRE_FALSE(editors.empty());
    auto* sendPill = Pill(feedback.component(), "Send Feedback");
    REQUIRE(sendPill != nullptr);
    auto& submit = *sendPill;
    CHECK(Kept(rig.move(Center(submit))));
    CHECK(Kept(rig.move(away)));
    CHECK(RepaintOnly(rig.click(Center(*editors[0]))));
    CHECK(rig.settles());
    CHECK(RepaintOnly(rig.type("long enough feedback")));
    CHECK(rig.settles());
    CHECK(text == "long enough feedback");
    CHECK(RepaintOnly(rig.click(away)));
    CHECK(rig.settles());
    CheckHover(rig.host, step, submit, away);
    CHECK(Press(rig.host, submit));
    CHECK(Kept(rig.frame()));
    CHECK(rig.settles());
    CHECK(submitted == 1);
    CHECK(rig.frames.rebuilds == rebuilds);
}

TEST_CASE("Settings modal settles under identical updates", "[core][sakura][views]") {
    SettingsRig rig;
    Frames frames(rig.host, kWide, rig.scene.ctx);
    for (const auto section : {SettingsSection::General, SettingsSection::Registry, SettingsSection::About}) {
        const auto update = [&] {
            rig.config.section = section;
            rig.view.update(rig.config);
            rig.modal.update({.content = &rig.view.component(), .size = Extent2D<F32>{1200.0f, 900.0f}});
        };
        CHECK(Settles(frames, update));
    }
}

TEST_CASE("Settings navigation, toggles, tabs, and text fields repaint without rebuilding and settle",
          "[core][sakura][views]") {
    KeyedModalRig rig;
    SettingsView::Config config;
    config.general = {
        .themes = {"Dark", "Light"},
        .currentThemeKey = "Dark",
        .renderer = "Metal",
        .onThemeChange = [&](const std::string& value) { config.general.currentThemeKey = value; },
        .onBackgroundParticlesChange = [&](bool value) { config.general.backgroundParticles = value; },
    };
    config.remote = {
        .broker = {.address = "127.0.0.1", .port = 8686},
        .onBrokerChange = [&](const Instance::Remote::Config::Broker& value) { config.remote.broker = value; },
    };
    config.onSectionChange = [&](SettingsSection section) { config.section = section; };
    SettingsView view;
    rig.update = [&] {
        view.update(config);
        rig.modal.update({.content = &view.component(), .size = Extent2D<F32>{1200.0f, 900.0f}});
    };
    const auto step = [&] {
        return rig.frame();
    };
    const Extent2D<F32> away = {20.0f, 20.0f};
    REQUIRE(rig.settles());
    const U64 rebuilds = rig.frames.rebuilds;

    auto sections = Find<Sakura::SidebarItem>(view.component());
    REQUIRE(sections.size() == 9);
    CheckHover(rig.host, step, *sections[1], away);

    for (const auto section : {SettingsSection::Remote, SettingsSection::Runtime}) {
        CAPTURE(static_cast<int>(section));
        CHECK(Press(rig.host, *sections[static_cast<U64>(section)]));
        CHECK(config.section == section);
        const auto mounted = rig.frame();
        CHECK_FALSE(mounted.rebuilt);
        CHECK(mounted.repainted);
        CHECK(rig.settles());
    }
    CHECK(Press(rig.host, *sections[static_cast<U64>(SettingsSection::General)]));
    CHECK(RepaintOnly(rig.frame()));
    CHECK(rig.settles());
    CHECK(rig.move(away).clean());

    auto toggles = Find<Sakura::Toggle>(view.component());
    REQUIRE(toggles.size() == 2);
    CheckHover(rig.host, step, *toggles[0], away);
    CHECK(Press(rig.host, *toggles[0]));
    CHECK(config.general.backgroundParticles);
    CHECK(RepaintOnly(rig.frame()));
    CHECK(rig.settles());
    CHECK(rig.move(away).clean());

    auto& themes = *Find<Sakura::PillTabs>(view.component()).at(0);
    CheckHover(rig.host, step, themes, away);
    auto* light = ShownText(themes, "Light");
    REQUIRE(light != nullptr);
    CHECK(Press(rig.host, *light));
    CHECK(config.general.currentThemeKey == "Light");
    CHECK(RepaintOnly(rig.frame()));
    CHECK(rig.settles());
    CHECK(rig.move(away).clean());

    CHECK(Press(rig.host, *sections[static_cast<U64>(SettingsSection::Remote)]));
    CHECK(RepaintOnly(rig.frame()));
    CHECK(rig.settles());
    auto inputs = Find<Sakura::TextInput>(view.component());
    REQUIRE(inputs.size() > 1);
    auto& broker = *inputs[1];
    const auto shown = [&] {
        const auto center = Center(broker);
        const auto shift = Peek::Translation(broker);
        auto clip = Peek::Clip(broker);
        clip.x += shift.x;
        clip.y += shift.y;
        return clip.contains(center.x, center.y);
    };
    const auto areas = Find<Sakura::ScrollArea>(view.component());
    REQUIRE(areas.size() == 2);
    const auto editor = Center(*areas[1]);
    for (int notch = 0; notch < 40 && !shown(); ++notch) {
        rig.host.send(Wheel(editor.x, editor.y, 0.0f, -1.0f));
        CHECK_FALSE(rig.frame().rebuilt);
    }
    REQUIRE(shown());
    CHECK(rig.settles());
    CHECK(RepaintOnly(rig.click(Center(broker))));
    CHECK(broker.focused());
    CHECK(rig.settles());
    CHECK(RepaintOnly(rig.type("1")));
    CHECK(config.remote.broker.address == "127.0.0.1");
    CHECK(rig.settles());
    CHECK(RepaintOnly(rig.click(away)));
    CHECK_FALSE(broker.focused());
    CHECK(rig.settles());
    CHECK(config.remote.broker.address == "127.0.0.11");
    CHECK(rig.frames.rebuilds == rebuilds);
}

TEST_CASE("File picker modal settles under identical updates", "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    PickerState(mailbox, FilePickerMode::Open, "/srv/flows/radio");
    FilePickerView view;
    Frames frames(rig.host, kWide, rig.scene.ctx);
    const auto update = [&] {
        view.update(FilePickerPresenter(mailbox.context()).build());
        rig.modal.update(view.layer());
    };
    CHECK(Settles(frames, update));
}

TEST_CASE("File picker hover, selection, navigation, filename typing, and scrolling repaint without rebuilding",
          "[core][sakura][views]") {
    KeyedModalRig rig;
    Mailbox mailbox;
    auto& picker = mailbox.state.filePicker;
    const auto list = [&](const std::string& directory, U64 count) {
        picker.directory = directory;
        picker.entries = {{.name = "sub", .path = directory + "/sub", .directory = true}};
        for (U64 index = 1; index < count; ++index) {
            const std::string name = "flow" + std::to_string(index) + ".yml";
            picker.entries.push_back({.name = name, .path = directory + "/" + name});
        }
    };
    PickerState(mailbox, FilePickerMode::Save, "/srv/flows");
    list("/srv/flows", 40);
    FilePickerView view;
    rig.update = [&] {
        for (const auto& mail : mailbox.mails) {
            if (const auto* select = mail.getIf<MailFilePickerSelect>()) {
                picker.selectedPath = select->path;
            } else if (const auto* navigate = mail.getIf<MailFilePickerNavigate>()) {
                list(navigate->path, 44);
            } else if (const auto* filename = mail.getIf<MailFilePickerSetFilename>()) {
                picker.filename = filename->value;
            }
        }
        mailbox.mails.clear();
        view.update(FilePickerPresenter(mailbox.context()).build());
        rig.modal.update(view.layer());
    };
    const auto step = [&] {
        return rig.frame();
    };
    const Extent2D<F32> away = {20.0f, 20.0f};
    REQUIRE(rig.settles());
    const U64 rebuilds = rig.frames.rebuilds;
    auto& content = *view.layer().content;

    auto entries = Find<Sakura::NavigationItem>(content);
    REQUIRE(entries.size() == 40);
    CheckHover(rig.host, step, *entries[1], away);
    CHECK(Press(rig.host, *entries[1]));
    CHECK(RepaintOnly(rig.frame()));
    CHECK(picker.selectedPath == "/srv/flows/flow1.yml");
    CHECK(rig.settles());

    const auto navigated = rig.click(Center(*entries[0]), 2);
    CHECK_FALSE(navigated.rebuilt);
    CHECK(navigated.repainted);
    CHECK(picker.directory == "/srv/flows/sub");
    CHECK(rig.settles());
    entries = Find<Sakura::NavigationItem>(content);
    REQUIRE(entries.size() == 44);
    CHECK(rig.move(away).clean());

    auto inputs = Find<Sakura::TextInput>(content);
    REQUIRE(inputs.size() == 1);
    auto& filename = *inputs[0];
    CHECK(RepaintOnly(rig.click(Center(filename))));
    CHECK(filename.focused());
    CHECK(rig.settles());
    CHECK(RepaintOnly(rig.type("out")));
    CHECK(rig.settles());
    CHECK(picker.filename == "out");
    CHECK(RepaintOnly(rig.click(away)));
    CHECK_FALSE(filename.focused());
    CHECK(rig.settles());
    CHECK(picker.filename == "out");

    auto grids = Find<Sakura::Grid>(content);
    REQUIRE(grids.size() == 1);
    const auto scroller = Center(*grids[0]);
    const F32 top = Peek::Frame(*entries[0]).y;
    rig.host.send(Wheel(scroller.x, scroller.y, -1.0f));
    CHECK(RepaintOnly(rig.frame()));
    CHECK(Peek::Frame(*entries[0]).y < top);
    CHECK(rig.settles());
    CHECK(rig.frames.rebuilds == rebuilds);
}

TEST_CASE("Workbench view accepts welcome, modal, and file pending configs without rendering",
          "[core][sakura][views]") {
    Mailbox mailbox;
    std::vector<TitlebarView::Action> actions;
    WorkbenchView view;
    WorkbenchView::Config config;
    config.titlebar = TitlebarPresenter(mailbox.context()).build();
    config.titlebar.onAction = [&actions](TitlebarView::Action action) {
        actions.push_back(action);
    };
    config.startTab = WorkbenchPresenter(mailbox.context()).build().startTab;
    CHECK_NOTHROW(view.update(config));

    mailbox.state.modal.content = ModalContent::About;
    config.modal = ModalPresenter(mailbox.context()).build();
    CHECK_NOTHROW(view.update(config));

    config.filePending = true;
    CHECK_NOTHROW(view.update(config));
    CHECK(actions.empty());
}

TEST_CASE("Workbench activates only the tab the model navigated to last within a poll",
          "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.system.render = std::make_shared<SakuraTest::FakeWindow>();
    WorkbenchActions actions(mailbox.state, mailbox.callbacks);
    WorkbenchView view;
    const auto update = [&] {
        mailbox.mails.clear();
        view.update(WorkbenchPresenter(mailbox.context()).build());
    };

    actions.handle(MailOpenSettings{});
    update();

    actions.handle(MailOpenSettings{});
    actions.handle(MailOpenStartTab{});
    update();
    CHECK(mailbox.count<MailFocusStartTab>() == 1);
    CHECK(mailbox.count<MailFocusSettings>() == 0);

    actions.handle(MailOpenStartTab{});
    actions.handle(MailOpenSettings{});
    update();
    CHECK(mailbox.count<MailFocusSettings>() == 1);
    CHECK(mailbox.count<MailFocusStartTab>() == 0);

    actions.handle(MailOpenStartTab{});
    actions.handle(MailCloseStartTab{});
    actions.handle(MailFocusSettings{});
    update();
    CHECK(mailbox.mails.empty());
}

TEST_CASE("Terminal presenter builds one config per terminal and per tab and routes their callbacks by id",
          "[core][sakura][views][terminal]") {
    Mailbox mailbox;
    auto& terminals = mailbox.state.terminal;
    terminals.items[1] = {.tab = 1};
    terminals.items[3] = {.title = "zsh", .flowgraph = std::string("graph"), .revision = 7, .focusRequests = 2};
    terminals.items[4] = {.title = "vim", .tab = 1};
    terminals.tabs[1] = TileMeta{
        .split = "column",
        .children = std::vector<TileMeta>{{.size = 200.0f, .pane = "terminal:9"}, {.size = 200.0f, .pane = "terminal:4"},
                                          {.size = 200.0f, .pane = "terminal:1"}},
    };
    terminals.tabs[2] = TileMeta{.pane = "terminal:9"};
    const auto context = mailbox.context();
    const TerminalPresenter presenter(context);
    const auto configs = presenter.build();
    REQUIRE(configs.size() == 3);
    CHECK(configs[0].id == "terminal:1");
    CHECK(configs[0].title == "Terminal");
    CHECK_FALSE(configs[0].flowgraph.has_value());
    CHECK(configs[0].tab == std::optional<std::string>("terminals:1"));
    CHECK(configs[1].id == "terminal:3");
    CHECK(configs[1].title == "Terminal (zsh)");
    CHECK(configs[1].flowgraph == std::optional<std::string>("graph"));
    CHECK_FALSE(configs[1].tab.has_value());
    CHECK(configs[1].terminal.id == "terminal:3");
    CHECK(configs[1].terminal.screen == &terminals.items.at(3).screen);
    CHECK(configs[1].terminal.revision == 7);
    CHECK(configs[1].terminal.focusRequest == 2);
    CHECK(configs[0].terminal.focusRequest == 0);
    CHECK(configs[2].title == "Terminal (vim)");

    configs[1].terminal.onText("l", {});
    configs[1].terminal.onResize({.columns = 30, .rows = 5, .cellWidth = 9.0f, .cellHeight = 17.0f});
    configs[0].terminal.onScroll(-2, {4.0f, 8.0f}, {.control = true});
    REQUIRE(mailbox.count<MailTerminalInput>() == 3);
    const auto& typed = mailbox.mails[0].get<MailTerminalInput>();
    CHECK(typed.terminal == 3);
    REQUIRE(std::holds_alternative<MailTerminalInput::Text>(typed.input));
    CHECK(std::get<MailTerminalInput::Text>(typed.input).value == "l");
    const auto& resized = mailbox.mails[1].get<MailTerminalInput>();
    CHECK(resized.terminal == 3);
    REQUIRE(std::holds_alternative<Sakura::Terminal::Grid>(resized.input));
    CHECK(std::get<Sakura::Terminal::Grid>(resized.input).columns == 30);
    const auto& scrolled = mailbox.mails[2].get<MailTerminalInput>();
    CHECK(scrolled.terminal == 1);
    REQUIRE(std::holds_alternative<MailTerminalInput::Scroll>(scrolled.input));
    CHECK(std::get<MailTerminalInput::Scroll>(scrolled.input).rows == -2);

    mailbox.mails.clear();
    configs[1].onClose();
    configs[0].onSplit(false);
    configs[2].onSplit(true);
    REQUIRE(mailbox.mails.size() == 3);
    REQUIRE(mailbox.mails[0].is<MailCloseTerminal>());
    CHECK(mailbox.mails[0].get<MailCloseTerminal>().terminal == 3);
    REQUIRE(mailbox.mails[1].is<MailOpenTerminal>());
    CHECK(mailbox.mails[1].get<MailOpenTerminal>().split == std::optional<U64>(1));
    CHECK_FALSE(mailbox.mails[1].get<MailOpenTerminal>().stacked);
    REQUIRE(mailbox.mails[2].is<MailOpenTerminal>());
    CHECK(mailbox.mails[2].get<MailOpenTerminal>().split == std::optional<U64>(4));
    CHECK(mailbox.mails[2].get<MailOpenTerminal>().stacked);

    mailbox.mails.clear();
    const auto tabs = presenter.tabs();
    REQUIRE(tabs.size() == 2);
    CHECK(tabs[0].id == "terminals:1");
    CHECK(tabs[0].title == "Terminal (vim)");
    REQUIRE(tabs[0].tiles.has_value());
    CHECK(tabs[0].tiles->vertical);
    REQUIRE(tabs[0].tiles->children.size() == 3);
    CHECK(tabs[0].tiles->children[1].pane == "terminal:4");
    CHECK(tabs[1].id == "terminals:2");
    CHECK(tabs[1].title == "Terminal");

    tabs[0].onTiles(Row({500.0f, 500.0f}, {Leaf("terminal:1"), Leaf("terminal:4")}));
    tabs[0].onTiles(std::nullopt);
    tabs[0].onClose();
    tabs[1].onFocus();
    REQUIRE(mailbox.mails.size() == 4);
    const auto& tiled = mailbox.mails[0].get<MailSetTerminalTabLayout>();
    CHECK(tiled.tab == 1);
    REQUIRE(tiled.tiles.has_value());
    CHECK(tiled.tiles->split == std::optional<std::string>("row"));
    REQUIRE(tiled.tiles->children.has_value());
    CHECK(tiled.tiles->children->size() == 2);
    const auto& cleared = mailbox.mails[1].get<MailSetTerminalTabLayout>();
    CHECK(cleared.tab == 1);
    CHECK_FALSE(cleared.tiles.has_value());
    CHECK(mailbox.mails[2].get<MailCloseTerminalTab>().tab == 1);
    CHECK(mailbox.mails[3].get<MailFocusTerminalTab>().tab == 2);
}

TEST_CASE("Splitting a terminal asks its tab dock to place the new terminal in the terminal's own slot like a drag",
          "[core][sakura][views][terminal][placement]") {
    const bool stacked = GENERATE(false, true);
    CAPTURE(stacked);
    Mailbox mailbox;
    TerminalActions actions(mailbox.state, mailbox.callbacks);
    REQUIRE(actions.handle(MailOpenTerminal{}) == Result::SUCCESS);
    REQUIRE(actions.handle(MailOpenTerminal{.split = 1, .stacked = stacked}) == Result::SUCCESS);
    auto& terminals = mailbox.state.terminal;
    REQUIRE(terminals.tabs.size() == 1);
    REQUIRE(terminals.items.at(2).placement.has_value());

    const auto context = mailbox.context();
    const TerminalPresenter presenter(context);
    std::unordered_map<std::string, std::unique_ptr<TerminalView>> views;
    TerminalTabView tab;
    const auto update = [&] {
        std::vector<Sakura::Dock::Pane> panes;
        for (auto& config : presenter.build()) {
            auto& view = views[config.id];
            if (!view) {
                view = std::make_unique<TerminalView>();
            }
            view->update(std::move(config));
            panes.push_back(view->pane());
        }
        auto configs = presenter.tabs();
        REQUIRE(configs.size() == 1);
        tab.update(std::move(configs.front()), std::move(panes));
    };
    update();
    auto* dock = tab.pane().content;
    REQUIRE(dock != nullptr);
    Host host(*dock);
    host.place(MakeContext(), kScreen);

    const auto layouts = [&] {
        std::vector<MailSetTerminalTabLayout> found;
        for (const auto& mail : mailbox.mails) {
            if (const auto* layout = mail.getIf<MailSetTerminalTabLayout>()) {
                found.push_back(*layout);
            }
        }
        return found;
    };
    REQUIRE(layouts().size() == 1);
    REQUIRE(actions.handle(layouts().front()) == Result::SUCCESS);
    const auto& tiles = terminals.tabs.at(1);
    REQUIRE(tiles.children.has_value());
    CHECK(tiles.split == std::optional<std::string>(stacked ? "column" : "row"));
    std::vector<std::string> panes;
    CollectTilePanes(tiles, panes);
    CHECK(panes == std::vector<std::string>{"terminal:1", "terminal:2"});
    const F32 half = ((stacked ? 588.0f : 788.0f) - Sakura::Dock::ContentPadding) * 0.5f;
    REQUIRE(tiles.children->size() == 2);
    CHECK(*tiles.children->at(0).size == half);
    CHECK(*tiles.children->at(1).size == half);

    mailbox.mails.clear();
    update();
    host.place(MakeContext(), kScreen);
    CHECK(layouts().empty());
}

TEST_CASE("A terminal tab is a main dock tab whose inner dock titles its terminal tiles even when alone",
          "[core][sakura][views][terminal]") {
    TitleRig rig;
    Sakura::Terminal::Screen screen;
    std::vector<std::string> events;
    TerminalView first;
    TerminalView second;
    TerminalTabView tab;
    std::optional<Sakura::DockTiles> tiles = Leaf("terminal:1");
    bool split = false;
    const auto terminal = [&](U64 id, std::string title) {
        return TerminalView::Config{
            .id = MakeTerminalPaneKey(id),
            .title = std::move(title),
            .tab = MakeTerminalTabKey(1),
            .terminal = {.id = MakeTerminalPaneKey(id), .screen = &screen, .revision = 1},
            .onClose = [&events, id] {
                events.push_back("close:" + std::to_string(id));
            },
            .onSplit = [&events, id](bool stacked) {
                events.push_back("split:" + std::to_string(id) + (stacked ? ":below" : ":beside"));
            },
        };
    };
    const auto update = [&](std::optional<std::string> activate) {
        first.update(terminal(1, "Terminal (zsh)"));
        std::vector<Sakura::Dock::Pane> panes = {first.pane()};
        if (split) {
            second.update(terminal(2, "Terminal"));
            panes.push_back(second.pane());
        }
        tab.update({
                       .id = "terminals:1",
                       .title = "Terminal (zsh)",
                       .tiles = tiles,
                       .onTiles = [&events](std::optional<Sakura::DockTiles>) {
                           events.push_back("tiles");
                       },
                       .onClose = [&events] {
                           events.push_back("close tab");
                       },
                       .onFocus = [&events] {
                           events.push_back("focus");
                       },
                   },
                   std::move(panes));
        rig.shell.updatePanes({
            .panes = {{.id = "a", .title = "Alpha", .group = "main", .icon = ICON_LC_WORKFLOW, .content = &rig.a},
                      tab.pane()},
            .activate = std::move(activate),
        });
        rig.place();
    };
    const auto glyph = [&](const std::string& str) -> Sakura::Text* {
        for (auto* text : Direct<Sakura::Text>(*tab.pane().content)) {
            if (text->config().str == str && text->visible()) {
                return text;
            }
        }
        return nullptr;
    };
    const auto headers = [&](const std::string& title) {
        U64 count = 0;
        for (auto* text : Direct<Sakura::Text>(*tab.pane().content)) {
            count += text->config().str == title && text->visible() ? 1 : 0;
        }
        return count;
    };

    update("terminals:1");
    const auto pane = tab.pane();
    CHECK(pane.id == "terminals:1");
    CHECK(pane.group == TerminalView::Group);
    CHECK(pane.icon == ICON_LC_SQUARE_TERMINAL);
    REQUIRE(dynamic_cast<Sakura::Dock*>(pane.content) != nullptr);
    CHECK(events == std::vector<std::string>{"focus"});
    CHECK_FALSE(rig.a.visible());
    const auto shown = Find<Sakura::Terminal>(*pane.content);
    REQUIRE(shown.size() == 1);
    CHECK(shown.front()->visible());
    CHECK(headers("Terminal (zsh)") == 1);
    auto* beside = glyph(ICON_LC_COLUMNS_2);
    REQUIRE(beside != nullptr);
    REQUIRE(glyph(ICON_LC_ROWS_2) != nullptr);
    CHECK(Peek::Frame(*beside).y < Peek::Frame(*shown.front()).y);

    events.clear();
    Press(rig.host, *beside);
    rig.place();
    Press(rig.host, *glyph(ICON_LC_ROWS_2));
    rig.place();
    CHECK(events == std::vector<std::string>{"split:1:beside", "split:1:below"});

    split = true;
    tiles = Row({500.0f, 500.0f}, {Leaf("terminal:1"), Leaf("terminal:2")});
    events.clear();
    update(std::nullopt);
    REQUIRE(Find<Sakura::Terminal>(*pane.content).size() == 2);
    CHECK(headers("Terminal (zsh)") == 1);
    CHECK(headers("Terminal") == 1);
    const auto left = Peek::Frame(*Find<Sakura::Terminal>(*pane.content)[0]);
    const auto right = Peek::Frame(*Find<Sakura::Terminal>(*pane.content)[1]);
    CHECK(left.y == right.y);
    CHECK(left.x != right.x);

    const auto pill = rig.pill(1);
    rig.host.click(pill.x, pill.y, MouseButton::Right);
    rig.place();
    CHECK(PopupFrames(rig.host).empty());
    CHECK(rig.tabActions.empty());
}

TEST_CASE("Workbench shows a terminal tab as a main tab and a tiled terminal inside its flowgraph",
          "[core][sakura][views][terminal]") {
    Mailbox mailbox;
    auto& terminals = mailbox.state.terminal;
    terminals.items[1] = {.tab = 1};
    terminals.items[2] = {.flowgraph = std::string("graph")};
    terminals.tabs[1] = TileMeta{.pane = "terminal:1"};
    terminals.focused = 1;
    terminals.requested = 1;
    terminals.requests = 1;
    CHECK_FALSE(mailbox.state.tabsHidden());

    const auto presented = WorkbenchPresenter(mailbox.context()).build();
    CHECK_FALSE(presented.hideTabs);
    CHECK(presented.terminals.size() == 2);
    REQUIRE(presented.terminalTabs.size() == 1);
    CHECK(presented.terminalTabs[0].id == "terminals:1");
    CHECK(presented.terminalRequested == std::optional<std::string>("terminals:1"));
    CHECK(presented.terminalRequests == 1);
    CHECK(presented.terminalFocused);

    FakeWindow window(1.0f, {1200.0f, 600.0f});
    Sakura::Runtime runtime;
    runtime.update({.render = &window});
    WorkbenchView view;
    const auto show = [&] {
        const auto context = mailbox.context();
        const TerminalPresenter presenter(context);
        WorkbenchView::Config config;
        config.backgroundParticles = false;
        config.flowgraphs.push_back({
            .id = "graph",
            .title = "Graph",
            .layoutGroup = "layout:graph",
            .editorPane = "editor:graph",
            .layout = Row({500.0f, 500.0f}, {Leaf("editor:graph"), Leaf("terminal:2")}),
        });
        config.terminals = presenter.build();
        config.terminalTabs = presenter.tabs();
        if (terminals.requested.has_value()) {
            config.terminalRequested = MakeTerminalTabKey(*terminals.requested);
        }
        config.terminalRequests = terminals.requests;
        config.terminalFocused = terminals.focused == terminals.requested;
        mailbox.mails.clear();
        view.update(std::move(config));
        for (U64 frame = 0; frame < 3; ++frame) {
            REQUIRE(window.begin() == Result::SUCCESS);
            view.render(runtime.context());
            REQUIRE(window.end() == Result::SUCCESS);
        }
    };
    const auto grid = [&](U64 terminal) -> std::optional<Sakura::Terminal::Grid> {
        std::optional<Sakura::Terminal::Grid> found;
        for (const auto& mail : mailbox.mails) {
            if (const auto* input = mail.getIf<MailTerminalInput>(); input && input->terminal == terminal) {
                if (const auto* resized = std::get_if<Sakura::Terminal::Grid>(&input->input)) {
                    found = *resized;
                }
            }
        }
        return found;
    };

    show();
    REQUIRE(mailbox.count<MailFocusTerminalTab>() == 1);
    CHECK(mailbox.last<MailFocusTerminalTab>()->tab == 1);
    const auto tabbed = grid(1);
    REQUIRE(tabbed.has_value());
    CHECK_FALSE(grid(2).has_value());

    show();
    CHECK(mailbox.count<MailFocusTerminalTab>() == 0);

    terminals.requests = 2;
    terminals.focused.reset();
    show();
    CHECK(mailbox.count<MailFocusTerminalTab>() == 0);
    CHECK_FALSE(WorkbenchPresenter(mailbox.context()).build().terminalFocused);

    terminals.items.erase(1);
    terminals.tabs.clear();
    terminals.focused.reset();
    terminals.requested.reset();
    show();
    const auto tiled = grid(2);
    REQUIRE(tiled.has_value());
    CHECK(tiled->columns < tabbed->columns);
    CHECK(tiled->columns * 3 > tabbed->columns);
    CHECK_FALSE(grid(1).has_value());
}

TEST_CASE("Workbench reveals a requested flowgraph tab once per request",
          "[core][sakura][views][flowgraph]") {
    Mailbox mailbox;
    auto& ui = mailbox.state.interface;
    ui.focusedFlowgraph = "b";
    ui.requestedFlowgraph = "b";
    ui.flowgraphRequests = 1;

    const auto presented = WorkbenchPresenter(mailbox.context()).build();
    CHECK(presented.flowgraphRequested == std::optional<std::string>("b"));
    CHECK(presented.flowgraphRequests == 1);
    CHECK(presented.flowgraphFocused);

    FakeWindow window(1.0f, {1200.0f, 600.0f});
    Sakura::Runtime runtime;
    runtime.update({.render = &window});
    WorkbenchView view;
    std::vector<std::string> focused;
    const auto show = [&] {
        WorkbenchView::Config config;
        config.backgroundParticles = false;
        for (const char* id : {"a", "b"}) {
            config.flowgraphs.push_back({
                .id = id,
                .title = id,
                .layoutGroup = std::string("layout:") + id,
                .editorPane = std::string("editor:") + id,
                .layout = Leaf(std::string("editor:") + id),
                .onFocus = [&focused, id] {
                    focused.push_back(id);
                },
            });
        }
        config.flowgraphRequested = ui.requestedFlowgraph;
        config.flowgraphRequests = ui.flowgraphRequests;
        config.flowgraphFocused = ui.focusedFlowgraph == ui.requestedFlowgraph;
        view.update(std::move(config));
        for (U64 frame = 0; frame < 3; ++frame) {
            REQUIRE(window.begin() == Result::SUCCESS);
            view.render(runtime.context());
            REQUIRE(window.end() == Result::SUCCESS);
        }
    };

    show();
    REQUIRE_FALSE(focused.empty());
    CHECK(focused.back() == "b");

    focused.clear();
    show();
    CHECK(focused.empty());

    ui.focusedFlowgraph = "a";
    ui.requestedFlowgraph = "a";
    ui.flowgraphRequests = 2;
    show();
    REQUIRE_FALSE(focused.empty());
    CHECK(focused.back() == "a");

    focused.clear();
    ui.requestedFlowgraph = "b";
    ui.flowgraphRequests = 3;
    show();
    CHECK(focused.empty());
}

TEST_CASE("Flowgraph info view settles under identical updates",
          "[core][sakura][views]") {
    Scene scene{kWide};
    FlowgraphInfoView info;
    LayerSlot infoSlot;
    LayerHost host;
    Frames frames(host, kWide, scene.ctx);
    const auto update = [&] {
        info.update({.flowgraphId = "a", .title = "Radio", .path = "/flows/a.yml"});
    };
    update();
    infoSlot.hold(info.component(), {0.0f, 600.0f, 800.0f, 600.0f});
    host.setLayers({&infoSlot});
    CHECK(Settles(frames, update));
}

TEST_CASE("Update button sits in the top right corner of the title row only while an update is pending",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    TitleRig rig;
    CHECK(Indicator(rig.shell.bar(), ICON_LC_CIRCLE_ARROW_UP) == nullptr);

    rig.config.updateAvailable = true;
    rig.update();
    rig.place();
    auto* button = Indicator(rig.shell.bar(), ICON_LC_CIRCLE_ARROW_UP);
    REQUIRE(button != nullptr);
    const auto frame = Peek::Frame(*button);
    const auto plus = Peek::Frame(rig.shell.bar().trailing());
    CHECK(std::abs(frame.right() + TitlebarView::IndicatorGap - Peek::Frame(Help(rig.shell.bar())).x) <= 0.5f);
    CHECK(frame.x > plus.right());
    CHECK(frame.height == 28.0f);
    std::optional<F32> closeCenter;
    for (auto* child : Peek::Children(rig.shell.dock())) {
        if (auto* text = dynamic_cast<Sakura::Text*>(child); text && text->config().str == ICON_LC_X) {
            const auto glyph = Peek::Frame(*text);
            closeCenter = glyph.y + glyph.height * 0.5f;
        }
    }
    REQUIRE(closeCenter.has_value());
    CHECK(std::abs(frame.y + frame.height * 0.5f - *closeCenter) <= 0.5f);
    bool label = false;
    for (auto* child : Peek::Children(*button)) {
        if (auto* text = dynamic_cast<Sakura::Text*>(child)) {
            label = label || text->config().str == "Update Available";
            CHECK(text->config().colorKey == "action_btn_text");
        }
        if (auto* box = dynamic_cast<Sakura::Box*>(child); box && box->config().softness == 0.0f &&
                                                             box->config().borderWidth == 0.0f) {
            CHECK(box->config().instances.front().backgroundColor == rig.scene.ctx.color("action_btn"));
        }
    }
    CHECK(label);

    rig.host.click(frame.x + frame.width * 0.5f, frame.y + frame.height * 0.5f);
    rig.place();
    CHECK(rig.actions == std::vector<Action>{Action::OpenUpdateModal});
    CHECK(rig.presses.empty());

    rig.config.updateAvailable = false;
    rig.config.updateReady = true;
    rig.update();
    rig.place();
    REQUIRE(Indicator(rig.shell.bar(), ICON_LC_CIRCLE_ARROW_UP) == button);
    bool ready = false;
    for (auto* child : Peek::Children(*button)) {
        if (auto* text = dynamic_cast<Sakura::Text*>(child)) {
            ready = ready || text->config().str == "Update Ready";
        }
    }
    CHECK(ready);

    rig.config.updateReady = false;
    rig.update();
    rig.place();
    CHECK(Indicator(rig.shell.bar(), ICON_LC_CIRCLE_ARROW_UP) == nullptr);
    CHECK(Indicator(rig.shell.bar(), ICON_LC_CIRCLE_QUESTION_MARK) != nullptr);
}

TEST_CASE("Help button is always in the top right corner, faint, and opens the documentation",
          "[core][sakura][views]") {
    using Action = TitlebarView::Action;
    TitleRig rig;
    auto& help = Help(rig.shell.bar());
    const auto frame = Peek::Frame(help);
    CHECK(frame.width == 28.0f);
    CHECK(frame.height == 28.0f);
    CHECK(frame.right() <= 1200.0f);
    CHECK(frame.right() >= 1185.0f);

    std::vector<Sakura::Box*> boxes;
    Sakura::Text* glyph = nullptr;
    for (auto* child : Peek::Children(help)) {
        if (auto* box = dynamic_cast<Sakura::Box*>(child)) {
            boxes.push_back(box);
        }
        if (auto* text = dynamic_cast<Sakura::Text*>(child); text && text->visible()) {
            glyph = text;
        }
    }
    REQUIRE(boxes.size() == 4);
    REQUIRE(glyph);
    CHECK(glyph->config().str == ICON_LC_CIRCLE_QUESTION_MARK);
    CHECK(glyph->config().colorKey == "text_secondary");
    const auto glyphFrame = Peek::Frame(*glyph);
    CHECK(std::abs(glyphFrame.x + glyphFrame.width * 0.5f - (frame.x + 14.0f)) <= 0.5f);
    CHECK(boxes[2]->config().instances.front().backgroundColor.a == 0.0f);
    CHECK_FALSE(boxes[0]->config().instances.front().visible);
    CHECK_FALSE(boxes[1]->config().instances.front().visible);
    CHECK_FALSE(boxes[3]->config().instances.front().visible);

    const F32 cx = frame.x + 14.0f;
    const F32 cy = frame.y + 14.0f;
    rig.host.send(Mouse(MouseEventType::Move, cx, cy));
    rig.place();
    CHECK(boxes[2]->config().instances.front().backgroundColor == rig.scene.ctx.color("chrome_button_hover"));
    CHECK(boxes[2]->config().cornerRadius == 14.0f);

    rig.host.click(cx, cy);
    rig.place();
    CHECK(rig.actions == std::vector<Action>{Action::Documentation});
    CHECK(rig.presses.empty());
}

namespace {

struct AgentChatRig {
    Jetstream::Rect bounds = {0.0f, 0.0f, AgentChatView::Width, 720.0f};
    Scene scene{bounds};
    Mailbox mailbox;
    AgentChatView view;
    Sakura::Layer layer;
    LayerHost host{{&layer}};

    void update() {
        auto config = AgentChatPresenter(mailbox.context()).build();
        config.open = true;
        config.hidden = false;
        view.update(std::move(config));
        layer.update({.content = &view.component()});
    }

    void show() {
        update();
        host.place(scene.ctx, bounds);
    }

    void configureModel() {
        mailbox.state.agent.settings.models.push_back({.provider = "local", .id = "model"});
    }

    void focusFlowgraph(U64 blocks) {
        mailbox.state.flowgraph.items["graph"] = nullptr;
        mailbox.state.interface.focusedFlowgraph = "graph";
        mailbox.state.flowgraph.blocks["graph"].resize(blocks);
    }
};

}  // namespace

TEST_CASE("The agent dock and the welcome composer share one model selector", "[core][sakura][views][agent]") {
    Mailbox mailbox;
    auto& settings = mailbox.state.agent.settings;
    settings.enabled = true;
    const auto selectors = [&] {
        const auto context = mailbox.context();
        auto dock = AgentChatPresenter(context).build().chat.selector;
        auto welcome = WelcomePresenter(context).build().assistantSelector;
        REQUIRE(dock.has_value());
        REQUIRE(welcome.has_value());
        const auto shared = AgentChatPresenter::ModelSelector(context);
        for (const auto* selector : {&*dock, &*welcome}) {
            CHECK(selector->options == shared.options);
            CHECK(selector->value == shared.value);
            CHECK(selector->placeholder == shared.placeholder);
            CHECK(selector->disabled == shared.disabled);
            CHECK(selector->efforts == shared.efforts);
            CHECK(selector->effort == shared.effort);
        }
        return std::make_pair(std::move(*dock), std::move(*welcome));
    };

    auto [emptyDock, emptyWelcome] = selectors();
    CHECK(emptyWelcome.options.empty());
    CHECK(emptyWelcome.disabled);
    CHECK(emptyWelcome.placeholder == "No models");

    settings.models = {
        {.provider = "local", .id = "alpha", .reasoningEffort = "low", .reasoningEfforts = {"low", "high"}},
        {.provider = "cloud", .id = "beta"},
    };
    settings.provider = "local";
    settings.model = "alpha";
    auto [dock, welcome] = selectors();
    REQUIRE(welcome.options.size() == 2);
    CHECK_FALSE(welcome.disabled);
    CHECK(welcome.value == welcome.options[0].id);
    REQUIRE(welcome.efforts.size() == 2);
    CHECK(welcome.efforts[0].id == "low");
    CHECK(welcome.efforts[1].id == "high");

    for (auto* selector : {&dock, &welcome}) {
        mailbox.mails.clear();
        REQUIRE(selector->onSelect);
        REQUIRE(selector->onEffort);
        selector->onSelect(selector->options[1].id);
        REQUIRE(mailbox.last<MailSelectAgentModel>() != nullptr);
        CHECK(mailbox.last<MailSelectAgentModel>()->provider == "cloud");
        CHECK(mailbox.last<MailSelectAgentModel>()->model == "beta");
        selector->onEffort("high");
        REQUIRE(mailbox.last<MailSetAgentReasoningEffort>() != nullptr);
        CHECK(mailbox.last<MailSetAgentReasoningEffort>()->provider == "local");
        CHECK(mailbox.last<MailSetAgentReasoningEffort>()->model == "alpha");
        CHECK(mailbox.last<MailSetAgentReasoningEffort>()->value == "high");
        CHECK(mailbox.mails.size() == 2);
    }
}

TEST_CASE("The assistant placeholder asks for a model before offering suggestions", "[core][sakura][views][agent]") {
    AgentChatRig rig;
    rig.show();
    CHECK(ShownText(rig.view.component(), "Connect a model") != nullptr);
    CHECK(ShownText(rig.view.component(), "What should we build?") == nullptr);
    auto* setup = LabeledButton(rig.view.component(), "Open Settings");
    REQUIRE(setup != nullptr);
    CHECK(Press(rig.host, *setup));
    const auto* mail = rig.mailbox.last<MailOpenSettings>();
    REQUIRE(mail != nullptr);
    CHECK(mail->section == SettingsSection::Intelligence);
}

TEST_CASE("The assistant placeholder suggests prompts for the focused flowgraph and submits them on click",
          "[core][sakura][views][agent]") {
    AgentChatRig rig;
    rig.configureModel();
    rig.show();
    const auto title = Peek::Frame(*ShownText(rig.view.component(), "What should we build?"));
    CHECK(title.y > 120.0f);
    CHECK(LabeledButton(rig.view.component(), "Open Settings") == nullptr);
    auto* build = LabeledButton(rig.view.component(), "Build an FM radio receiver.");
    REQUIRE(build != nullptr);
    CHECK(LabeledButton(rig.view.component(), "What can CyberEther do?") != nullptr);
    CHECK(LabeledButton(rig.view.component(), "Track nearby aircraft with ADS-B.") != nullptr);
    CHECK(Press(rig.host, *build));
    const auto* submit = rig.mailbox.last<MailSubmitAgentChat>();
    REQUIRE(submit != nullptr);
    CHECK(submit->text == "Build an FM radio receiver.");
    CHECK(submit->composer == AgentComposer::Dock);

    rig.focusFlowgraph(0);
    rig.show();
    CHECK(ShownText(rig.view.component(), "What goes in here?") != nullptr);
    CHECK(LabeledButton(rig.view.component(), "Generate a test tone and plot its spectrum.") != nullptr);
    CHECK(LabeledButton(rig.view.component(), "Open a recording and plot its waterfall.") != nullptr);

    rig.focusFlowgraph(3);
    rig.show();
    CHECK(ShownText(rig.view.component(), "What should we change?") != nullptr);
    auto* explain = LabeledButton(rig.view.component(), "Explain how this flowgraph works.");
    REQUIRE(explain != nullptr);
    CHECK(LabeledButton(rig.view.component(), "Build an FM radio receiver.") == nullptr);
    CHECK(LabeledButton(rig.view.component(), "Make this flowgraph run faster.") != nullptr);
    CHECK(Press(rig.host, *explain));
    CHECK(rig.mailbox.last<MailSubmitAgentChat>()->text == "Explain how this flowgraph works.");
}

TEST_CASE("Pending assistant steers show in the dock and post withdraw and resume mail",
          "[core][sakura][views][agent]") {
    AgentChatRig rig;
    rig.configureModel();
    auto& chat = rig.mailbox.state.agent.chat;
    chat.conversation.generation = 1;
    chat.conversation.messages.push_back(
        std::make_shared<const Agent::Session::Entry>(Agent::Session::Entry{.user = true, .text = "Build a radio."}));
    chat.conversation.pending = {{.key = 3, .text = "Add a waterfall."}, {.key = 5, .text = "Tune to 96.9 MHz."}};
    rig.show();

    const auto glyph = [&](const std::string& icon) {
        std::vector<Jetstream::Rect> rects;
        const auto transcripts = Find<Sakura::ChatTranscript>(rig.view.component());
        REQUIRE(transcripts.size() == 1);
        for (auto* label : Find<Sakura::Label>(*transcripts.front())) {
            for (const auto& instance : label->config().instances) {
                if (instance.visible && instance.str == icon) {
                    rects.push_back(instance.rect);
                }
            }
        }
        std::sort(rects.begin(), rects.end(), [](const auto& a, const auto& b) {
            return a.y < b.y;
        });
        return rects;
    };
    const auto removes = glyph(ICON_LC_X);
    const auto resumes = glyph(ICON_LC_PLAY);
    REQUIRE(removes.size() == 2);
    REQUIRE(resumes.size() == 1);

    const auto second = removes[1].center();
    rig.host.click(second.x, second.y);
    const auto* withdraw = rig.mailbox.last<MailWithdrawAgentChat>();
    REQUIRE(withdraw != nullptr);
    CHECK(withdraw->key == 5);

    const auto resume = resumes[0].center();
    rig.host.click(resume.x, resume.y);
    CHECK(rig.mailbox.last<MailResumeAgentChat>() != nullptr);

    chat.conversation.streaming = true;
    rig.show();
    CHECK(glyph(ICON_LC_PLAY).empty());
}

TEST_CASE("The assistant placeholder settles and repaints once per suggestion hover", "[core][sakura][views][agent]") {
    AgentChatRig rig;
    Frames frames(rig.host, rig.bounds, rig.scene.context());
    const auto update = [&] {
        rig.update();
    };
    const auto step = [&] {
        return frames.run(update);
    };
    CHECK(Settles(frames, update));
    rig.configureModel();
    CHECK(Settles(frames, update));
    rig.focusFlowgraph(3);
    CHECK(Settles(frames, update));
    auto* suggestion = LabeledButton(rig.view.component(), "Explain how this flowgraph works.");
    REQUIRE(suggestion != nullptr);
    CheckHover(rig.host, step, *suggestion, {rig.bounds.width * 0.5f, 5.0f});
    CHECK(Settles(frames, update));
}

TEST_CASE("A live voice session swaps the assistant button for a voice pill beside help", "[core][sakura][views]") {
    TitleRig rig;
    rig.config.intelligenceEnabled = true;
    rig.update();
    rig.place();
    REQUIRE(Indicator(rig.shell.bar(), ICON_LC_WAND_SPARKLES) != nullptr);
    CHECK(Find<Sakura::Voice>(rig.shell.bar().end()).empty());

    U64 stops = 0;
    rig.config.voice = TitlebarView::VoiceIndicator{
        .phase = TitlebarView::VoiceIndicator::Phase::Listening,
        .onStop = [&] { ++stops; },
    };
    rig.update();
    rig.place();
    CHECK(Indicator(rig.shell.bar(), ICON_LC_WAND_SPARKLES) == nullptr);
    const auto pills = Find<Sakura::Voice>(rig.shell.bar().end());
    REQUIRE(pills.size() == 1);
    const auto pill = Peek::Frame(*pills.front());
    const auto help = Peek::Frame(Help(rig.shell.bar()));
    CHECK(pill.height == 28.0f);
    CHECK(pill.right() + TitlebarView::IndicatorGap == help.x);
    rig.host.click(pill.x + pill.width * 0.5f, pill.y + 14.0f);
    CHECK(stops == 1);

    rig.config.voice.reset();
    rig.update();
    rig.place();
    CHECK(Indicator(rig.shell.bar(), ICON_LC_WAND_SPARKLES) != nullptr);
    CHECK(Find<Sakura::Voice>(rig.shell.bar().end()).empty());
}

TEST_CASE("Voice levels from the microphone and the assistant share one decibel scale", "[core][sakura][views][agent]") {
    Mailbox mailbox;
    const auto context = mailbox.context();
    const AgentVoicePresenter presenter{context};
    CHECK_FALSE(presenter.build().has_value());

    mailbox.state.agent.ui.voiceVisible = true;
    mailbox.state.agent.voice.phase = Agent::Session::Phase::Listening;
    const auto level = [&](F32 input, F32 output) {
        mailbox.state.agent.voice.input = input;
        mailbox.state.agent.voice.output = output;
        const auto config = presenter.build();
        REQUIRE(config.has_value());
        return config->level;
    };
    CHECK(level(0.0f, 0.0f) == 0.0f);
    CHECK(level(0.001f, 0.0f) == 0.0f);
    CHECK(level(0.03f, 0.0f) == level(0.0f, 0.03f));
    CHECK(level(0.03f, 0.0f) > 0.4f);
    CHECK(level(0.03f, 0.0f) < level(0.1f, 0.0f));
    CHECK(level(0.5f, 0.0f) == 1.0f);
    CHECK(level(0.03f, 0.2f) == level(0.0f, 0.2f));

    const auto phase = [&](Agent::Session::Phase value) {
        mailbox.state.agent.voice.phase = value;
        const auto config = presenter.build();
        REQUIRE(config.has_value());
        return config->phase;
    };
    using Phase = TitlebarView::VoiceIndicator::Phase;
    CHECK(phase(Agent::Session::Phase::Connecting) == Phase::Connecting);
    CHECK(phase(Agent::Session::Phase::Delegating) == Phase::Busy);
    CHECK(phase(Agent::Session::Phase::Idle) == Phase::Idle);
    const auto idle = presenter.build();
    REQUIRE(idle.has_value());
    REQUIRE(idle->onStart);
    idle->onStart();
    CHECK(mailbox.count<MailStartAgentVoice>() == 1);
    REQUIRE(idle->onMute);
    CHECK_FALSE(idle->muted);
    idle->onMute();
    REQUIRE(mailbox.last<MailSetAgentVoiceMuted>() != nullptr);
    CHECK(mailbox.last<MailSetAgentVoiceMuted>()->value);
    mailbox.state.agent.voice.muted = true;
    const auto muted = presenter.build();
    REQUIRE(muted.has_value());
    CHECK(muted->muted);
    muted->onMute();
    CHECK_FALSE(mailbox.last<MailSetAgentVoiceMuted>()->value);
    CHECK(TitlebarPresenter(mailbox.context()).build().voice.has_value());
}

TEST_CASE("Close prompt presenter only builds for an open closing flowgraph and wires each choice",
          "[core][sakura][views]") {
    Mailbox mailbox;
    const auto context = mailbox.context();
    CHECK_FALSE(FlowgraphClosePromptPresenter(context).build().has_value());

    mailbox.state.interface.closingFlowgraph = "gone";
    CHECK_FALSE(FlowgraphClosePromptPresenter(context).build().has_value());

    mailbox.state.flowgraph.items["graph"] = std::make_shared<Flowgraph>();
    mailbox.state.interface.closingFlowgraph = "graph";
    const auto config = FlowgraphClosePromptPresenter(context).build();
    REQUIRE(config.has_value());
    CHECK(config->flowgraph == "graph");
    CHECK(WorkbenchPresenter(context).build().closePrompt.has_value());

    config->onSave();
    REQUIRE(mailbox.mails.size() == 2);
    CHECK(mailbox.mails[0].is<MailCancelCloseFlowgraph>());
    const auto& info = mailbox.mails[1].get<MailOpenModal>();
    CHECK(info.content == ModalContent::FlowgraphInfo);
    CHECK(info.flowgraph == std::optional<std::string>("graph"));

    config->onDontSave();
    REQUIRE(mailbox.last<MailCloseFlowgraph>() != nullptr);
    CHECK(mailbox.last<MailCloseFlowgraph>()->flowgraph == "graph");
    CHECK(mailbox.last<MailCloseFlowgraph>()->force);

    config->onCancel();
    CHECK(mailbox.count<MailCancelCloseFlowgraph>() == 2);
}

TEST_CASE("Close prompt opens under the closing tab, runs its buttons, and hides without a prompt",
          "[core][sakura][views]") {
    TitleRig rig;
    std::vector<std::string> calls;
    const auto show = [&](std::optional<FlowgraphClosePromptView::Config> prompt) {
        rig.shell.updateTitlebar(rig.config);
        rig.shell.updatePanes({
            .panes = {
                {.id = "a", .title = "Alpha", .group = "main", .icon = ICON_LC_WORKFLOW, .content = &rig.a},
                {.id = "b", .title = "Beta", .group = "main", .icon = ICON_LC_WORKFLOW, .content = &rig.b},
            },
            .closePrompt = std::move(prompt),
        });
        rig.prompt.update(rig.shell.promptLayer());
        rig.place();
        rig.place();
    };
    show(FlowgraphClosePromptView::Config{
        .flowgraph = "b",
        .onSave = [&] { calls.push_back("save"); },
        .onDontSave = [&] { calls.push_back("discard"); },
        .onCancel = [&] { calls.push_back("cancel"); },
    });

    const auto buttons = Find<CardButton>(rig.prompt);
    REQUIRE(buttons.size() == 3);
    const auto tab = rig.shell.dock().tabRect("b");
    REQUIRE(tab.has_value());
    CHECK(Peek::Frame(*buttons[0]).y > tab->bottom());
    CHECK(Press(rig.host, *buttons[0]));
    CHECK(Press(rig.host, *buttons[1]));
    CHECK(Press(rig.host, *buttons[2]));
    CHECK(calls == std::vector<std::string>{"cancel", "discard", "save"});

    show(std::nullopt);
    CHECK(Find<CardButton>(rig.prompt).empty());
}

TEST_CASE("Close prompt settles, repaints once per button hover, and reopens without rebuilding",
          "[core][sakura][views]") {
    TitleRig rig;
    bool prompt = true;
    U64 cancels = 0;
    const auto update = [&] {
        std::optional<FlowgraphClosePromptView::Config> closePrompt;
        if (prompt) {
            closePrompt = FlowgraphClosePromptView::Config{
                .flowgraph = "b",
                .onSave = [] {},
                .onDontSave = [] {},
                .onCancel = [&] { ++cancels; },
            };
        }
        rig.shell.updateTitlebar(rig.config);
        rig.shell.updatePanes({
            .panes = {
                {.id = "a", .title = "Alpha", .group = "main", .icon = ICON_LC_WORKFLOW, .content = &rig.a},
                {.id = "b", .title = "Beta", .group = "main", .icon = ICON_LC_WORKFLOW, .content = &rig.b},
            },
            .closePrompt = std::move(closePrompt),
        });
        rig.prompt.update(rig.shell.promptLayer());
    };
    Frames frames(rig.host, TitleRig::bounds(), rig.scene.context());
    const auto step = [&] {
        return frames.run(update);
    };
    REQUIRE(Settles(frames, update));
    const U64 rebuilds = frames.rebuilds;
    const auto buttons = Find<CardButton>(rig.prompt);
    REQUIRE(buttons.size() == 3);
    for (auto* button : buttons) {
        CheckHover(rig.host, step, *button, {600.0f, 700.0f});
    }

    prompt = false;
    CHECK(Kept(step()));
    CHECK(Settles(frames, update));
    CHECK(Find<CardButton>(rig.prompt).empty());
    prompt = true;
    CHECK(Kept(step()));
    CHECK(Settles(frames, update));
    REQUIRE(Find<CardButton>(rig.prompt).size() == 3);
    CHECK(Press(rig.host, *Find<CardButton>(rig.prompt).front()));
    CHECK(cancels == 1);
    CHECK(frames.rebuilds == rebuilds);
}

TEST_CASE("Remote QR modal encodes the invite while streaming and closes once streaming stops",
          "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    const auto context = mailbox.context();
    mailbox.state.modal.content = ModalContent::RemoteQr;
    mailbox.state.remote.inviteUrl = "https://cyberether.org/remote/abc";
    CHECK(ModalPresenter(context).build().remoteQr.inviteUrl.empty());

    mailbox.state.remote.started = true;
    const auto config = ModalPresenter(context).build();
    CHECK(config.remoteQr.inviteUrl == "https://cyberether.org/remote/abc");

    RemoteQrView view;
    const auto modules = [&](const std::string& url) {
        view.update({.inviteUrl = url});
        rig.show({.content = &view.component()});
        const auto codes = Find<Sakura::QrCode>(view.component());
        REQUIRE(codes.size() == 1);
        U64 count = 0;
        for (auto* box : Find<Sakura::Box>(*codes.front())) {
            for (const auto& instance : box->config().instances) {
                count += instance.visible ? 1 : 0;
            }
        }
        return count;
    };
    CHECK(modules("https://cyberether.org/remote/abc") > 1);
    CHECK(modules("") == 0);

    WorkbenchActions actions(mailbox.state, mailbox.callbacks);
    actions.reconcileModal();
    CHECK(mailbox.state.modal.content == std::optional<ModalContent>(ModalContent::RemoteQr));
    mailbox.state.remote.started = false;
    actions.reconcileModal();
    CHECK_FALSE(mailbox.state.modal.content.has_value());
}

TEST_CASE("Remote QR modal copies the invite link and closes from its own footer buttons",
          "[core][sakura][views]") {
    ModalRig rig;
    Mailbox mailbox;
    mailbox.state.modal.content = ModalContent::RemoteQr;
    mailbox.state.remote.started = true;
    mailbox.state.remote.inviteUrl = "https://cyberether.org/remote/abc";
    ModalView view;
    view.update(ModalPresenter(mailbox.context()).build());
    const auto layer = view.layer();
    CHECK_FALSE(layer.closeButton);
    CHECK(layer.size.x == 460.0f);
    rig.show(layer);

    CHECK(ShownText(rig.modal, "Scan to Connect") != nullptr);
    const auto codes = Find<Sakura::QrCode>(rig.modal);
    REQUIRE(codes.size() == 1);
    const auto tiles = Find<Sakura::Box>(*codes.front());
    REQUIRE(tiles.size() == 2);
    CHECK(tiles.front()->config().cornerRadius == RemoteQrView::TileRounding);
    CHECK(tiles.front()->config().instances.front().visible);

    auto* close = LabeledButton(rig.modal, "Close");
    auto* copy = LabeledButton(rig.modal, ICON_LC_COPY "  Copy Link");
    REQUIRE(close != nullptr);
    REQUIRE(copy != nullptr);
    CHECK(Peek::Frame(*close).y == Peek::Frame(*copy).y);
    CHECK(Peek::Frame(*close).right() < Peek::Frame(*copy).x);
    CHECK(Peek::Frame(*close).height == RemoteQrView::ButtonHeight);
    CHECK(Peek::Frame(*close).width == Peek::Frame(*copy).width);
    CHECK(Find<Sakura::Button>(rig.modal).size() == 2);

    CHECK(Press(rig.host, *copy));
    REQUIRE(mailbox.last<MailCopyText>() != nullptr);
    CHECK(mailbox.last<MailCopyText>()->value == "https://cyberether.org/remote/abc");
    CHECK(mailbox.count<MailCloseModal>() == 0);
    CHECK(Press(rig.host, *close));
    CHECK(mailbox.count<MailCloseModal>() == 1);
    CHECK(mailbox.mails.size() == 2);
}

TEST_CASE("Settings presenter builds only the active section", "[core][sakura][views]") {
    Mailbox mailbox;
    mailbox.state.graphics.device = DeviceType::CPU;
    const auto context = mailbox.context();
    const SettingsPresenter presenter(context);

    mailbox.state.settings.section = SettingsSection::Registry;
    auto config = presenter.build();
    CHECK_FALSE(config.registry.domains.empty());
    CHECK(config.general.themes.empty());
    CHECK_FALSE(config.legal.onViewFullLicenses);

    mailbox.state.settings.section = SettingsSection::General;
    config = presenter.build();
    CHECK(config.registry.domains.empty());
    CHECK_FALSE(config.general.themes.empty());
    config.general.onShowTipsChange(false);
    REQUIRE(mailbox.last<MailSetShowTips>() != nullptr);
    CHECK_FALSE(mailbox.last<MailSetShowTips>()->value);
    CHECK(config.general.touchpadScrollSpeed == Settings::Interface::DefaultTouchpadScrollSpeed);
    config.general.onTouchpadScrollSpeedChange(2.4f);
    REQUIRE(mailbox.last<MailSetTouchpadScrollSpeed>() != nullptr);
    CHECK(mailbox.last<MailSetTouchpadScrollSpeed>()->value == 2.4f);
}

TEST_CASE("Intelligence presenter selects voice models and voices by index", "[core][sakura][views]") {
    Mailbox mailbox;
    const auto context = mailbox.context();
    const auto models = Agent::Live::Models();
    const auto voices = Agent::Live::Voices();
    REQUIRE_FALSE(models.empty());
    REQUIRE(voices.size() > 1);
    mailbox.state.agent.settings.voice.model = models.front();
    mailbox.state.agent.settings.voice.voice = voices[1];

    const auto config = IntelligenceSettingsPresenter(context).build();
    CHECK(config.voice.models.size() == models.size());
    CHECK(config.voice.voices.size() == voices.size());
    CHECK(config.voice.model == std::optional<U64>(0));
    CHECK(config.voice.voice == std::optional<U64>(1));
    CHECK(config.voice.voices[1] == AgentLabels::Title(voices[1]));

    config.onVoiceModelSelect(0);
    REQUIRE(mailbox.last<MailSetAgentVoiceModel>() != nullptr);
    CHECK(mailbox.last<MailSetAgentVoiceModel>()->value == models.front());
    config.onVoiceSelect(0);
    REQUIRE(mailbox.last<MailSetAgentVoiceName>() != nullptr);
    CHECK(mailbox.last<MailSetAgentVoiceName>()->value == voices[0]);
    config.onVoiceSelect(voices.size());
    config.onVoiceModelSelect(models.size());
    CHECK(mailbox.count<MailSetAgentVoiceName>() == 1);
    CHECK(mailbox.count<MailSetAgentVoiceModel>() == 1);

    config.onNavigate(IntelligencePage::Overview);
    REQUIRE(mailbox.last<MailSetIntelligencePage>() != nullptr);
    CHECK(mailbox.last<MailSetIntelligencePage>()->page == IntelligencePage::Overview);
}

TEST_CASE("Docs tab scrolls to the navigated anchor and back to the top on the next navigation",
          "[core][sakura][views]") {
    std::string body = "Intro paragraph.\n\n";
    for (U64 index = 0; index < 80; ++index) {
        body += "Filler paragraph " + std::to_string(index) + ".\n\n";
    }
    body += "## Target Heading\n\nTarget text.\n\n";
    for (U64 index = 0; index < 80; ++index) {
        body += "Trailing paragraph " + std::to_string(index) + ".\n\n";
    }
    const std::string overview = "---\ntitle: Overview\norder: 1\ncategory: Getting Started\n---\n\n" + body;
    const Docs docs = Docs::Parse({{"overview", overview}});
    ModalRig rig;
    DocsView view;
    DocsView::Config config{.docs = &docs, .page = "overview", .navigation = 1};
    const auto scrollY = [&] {
        const auto markdown = Find<Sakura::TextMarkdown>(view.component());
        REQUIRE(markdown.size() == 1);
        return markdown.front()->metrics().scrollY;
    };
    const auto step = [&] {
        view.update(config);
        rig.place();
    };

    view.update(config);
    rig.show({.content = &view.component(), .size = Extent2D<F32>{1200.0f, 900.0f}});
    step();
    CHECK(scrollY() == 0.0f);

    config.anchor = "target-heading";
    config.navigation = 2;
    step();
    step();
    CHECK(scrollY() > 0.0f);

    config.anchor.clear();
    config.navigation = 3;
    step();
    CHECK(scrollY() == 0.0f);
}

TEST_CASE("Docs tab keeps a pending anchor through hidden updates until its heading exists",
          "[core][sakura][views]") {
    std::string body = "Intro paragraph.\n\n";
    for (U64 index = 0; index < 80; ++index) {
        body += "Filler paragraph " + std::to_string(index) + ".\n\n";
    }
    body += "## Target Heading\n\nTarget text.\n\n";
    for (U64 index = 0; index < 80; ++index) {
        body += "Trailing paragraph " + std::to_string(index) + ".\n\n";
    }
    const std::string overview = "---\ntitle: Overview\norder: 1\ncategory: Getting Started\n---\n\n" + body;
    const Docs docs = Docs::Parse({{"overview", overview}});
    ModalRig rig;
    DocsView view;
    const DocsView::Config config{.docs = &docs, .page = "overview", .anchor = "target-heading", .navigation = 1};

    view.update(config);
    view.update(config);
    view.update(config);
    rig.show({.content = &view.component(), .size = Extent2D<F32>{1200.0f, 900.0f}});
    view.update(config);
    rig.place();
    view.update(config);
    rig.place();
    const auto markdown = Find<Sakura::TextMarkdown>(view.component());
    REQUIRE(markdown.size() == 1);
    CHECK(markdown.front()->metrics().scrollY > 0.0f);
}

TEST_CASE("Docs tab keeps a pending anchor when the previous page shares its heading",
          "[core][sakura][views]") {
    std::string body = "Intro paragraph.\n\n";
    for (U64 index = 0; index < 80; ++index) {
        body += "Filler paragraph " + std::to_string(index) + ".\n\n";
    }
    body += "## Troubleshooting\n\nLate text.\n\n";
    for (U64 index = 0; index < 80; ++index) {
        body += "Trailing paragraph " + std::to_string(index) + ".\n\n";
    }
    const Docs docs = Docs::Parse({
        {"first", "---\ntitle: First\norder: 1\ncategory: Getting Started\n---\n\n## Troubleshooting\n\nEarly text."},
        {"second", "---\ntitle: Second\norder: 2\ncategory: Getting Started\n---\n\n" + body},
    });
    ModalRig rig;
    DocsView view;
    DocsView::Config config{.docs = &docs, .page = "first", .navigation = 1};
    view.update(config);
    rig.show({.content = &view.component(), .size = Extent2D<F32>{1200.0f, 900.0f}});
    rig.place();

    config = {.docs = &docs, .page = "second", .anchor = "troubleshooting", .navigation = 2};
    view.update(config);
    view.update(config);
    view.update(config);
    rig.place();
    view.update(config);
    rig.place();
    const auto markdown = Find<Sakura::TextMarkdown>(view.component());
    REQUIRE(markdown.size() == 1);
    CHECK(markdown.front()->metrics().scrollY > 0.0f);
}

TEST_CASE("Docs tab scrolls to an anchor after the outline has reflowed the article", "[core][sakura][views]") {
    std::string body;
    for (U64 index = 0; index < 60; ++index) {
        body += "A paragraph long enough to wrap onto one more line once the outline narrows the article column "
                "because the rail takes space on the right side of the tile, number " + std::to_string(index) +
                ".\n\n";
    }
    body += "## Destination\n\nThe end.\n\n";
    for (U64 index = 0; index < 20; ++index) {
        body += "Trailing paragraph " + std::to_string(index) + ".\n\n";
    }
    const Docs docs = Docs::Parse({
        {"plain", "---\ntitle: Plain\norder: 1\ncategory: Getting Started\n---\n\nNo headings here."},
        {"long", "---\ntitle: Long\norder: 2\ncategory: Getting Started\n---\n\n" + body},
    });
    ModalRig rig;
    DocsView view;
    DocsView::Config config{.docs = &docs, .page = "plain", .navigation = 1};
    view.update(config);
    rig.show({.content = &view.component(), .size = Extent2D<F32>{1300.0f, 700.0f}});
    for (U64 frame = 0; frame < 3; ++frame) {
        view.update(config);
        rig.place();
    }

    config = {.docs = &docs, .page = "long", .anchor = "destination", .navigation = 2};
    for (U64 frame = 0; frame < 6; ++frame) {
        view.update(config);
        rig.place();
    }
    const auto markdown = Find<Sakura::TextMarkdown>(view.component());
    REQUIRE(markdown.size() == 1);
    const auto& metrics = markdown.front()->metrics();
    REQUIRE(markdown.front()->headings().size() == 1);
    const auto& row = metrics.sourceLines.at(markdown.front()->headings().front().line);
    CHECK(row.top >= metrics.viewportTop);
    CHECK(row.top < metrics.viewportTop + metrics.viewportHeight * 0.5f);
}

TEST_CASE("Docs tab lists the page headings in an outline that scrolls the article", "[core][sakura][views]") {
    std::string body = "Intro.\n\n## Alpha\n\n### Nested\n\n#### Too Deep\n\n";
    for (U64 index = 0; index < 60; ++index) {
        body += "Paragraph " + std::to_string(index) + ".\n\n";
    }
    body += "## Omega\n\n";
    for (U64 index = 0; index < 60; ++index) {
        body += "Paragraph " + std::to_string(index) + ".\n\n";
    }
    const Docs docs = Docs::Parse({
        {"long", "---\ntitle: Long\norder: 1\ncategory: Getting Started\n---\n\n" + body},
        {"plain", "---\ntitle: Plain\norder: 2\ncategory: Getting Started\n---\n\nNo headings here."},
    });
    ModalRig rig;
    DocsView view;
    DocsView::Config config{.docs = &docs, .page = "long", .navigation = 1};
    const auto refresh = [&] {
        for (U64 frame = 0; frame < 3; ++frame) {
            view.update(config);
            rig.place();
        }
    };
    view.update(config);
    rig.show({.content = &view.component(), .size = Extent2D<F32>{1300.0f, 700.0f}});
    refresh();

    auto outlines = Find<Sakura::Outline>(view.component());
    REQUIRE(outlines.size() == 1);
    std::vector<std::string> labels;
    for (auto* text : Find<Sakura::Text>(*outlines.front())) {
        labels.push_back(text->config().str);
    }
    CHECK(labels == std::vector<std::string>{"Alpha", "Nested", "Omega"});

    const auto article = Find<Sakura::TextMarkdown>(view.component());
    REQUIRE(article.size() == 1);
    const F32 before = article.front()->metrics().padding.right;
    CHECK(before > DocsView::ArticlePadding + DocsView::RailWidth * 0.5f);

    CHECK(article.front()->metrics().scrollY == 0.0f);
    const auto* omega = outlines.front()->row(2);
    REQUIRE(omega != nullptr);
    CHECK(Press(rig.host, *omega));
    refresh();
    CHECK(article.front()->gliding());

    config.page = "plain";
    config.navigation = 2;
    refresh();
    CHECK(Find<Sakura::Outline>(view.component()).empty());
}

TEST_CASE("Docs tab follows bundled links in the app and opens other docs links on the website",
          "[core][sakura][views]") {
    const Docs docs = Docs::Parse({
        {"overview", "---\ntitle: Overview\norder: 1\ncategory: Getting Started\n---\n\n"
                     "[Guide](/docs/quick-start#next-steps)\n\n"
                     "[Elsewhere](/docs/not-bundled#part)\n\n"
                     "[Website](https://cyberether.org/docs/quick-start/)"},
        {"quick-start", "---\ntitle: Quick Start\norder: 2\ncategory: Getting Started\n---\n\nRun it."},
    });
    ModalRig rig;
    DocsView view;
    std::vector<std::string> calls;
    const DocsView::Config config{
        .docs = &docs,
        .page = "overview",
        .navigation = 1,
        .onNavigate = [&](const std::string& page, const std::string& anchor) {
            calls.push_back("open:" + page + "#" + anchor);
        },
        .onOpenUrl = [&](const std::string& url) {
            calls.push_back("url:" + url);
        },
    };
    view.update(config);
    rig.show({.content = &view.component(), .size = Extent2D<F32>{1200.0f, 900.0f}});
    view.update(config);
    rig.place();

    const auto follow = [&](const std::string& text) {
        for (auto* label : Find<Sakura::Label>(view.component())) {
            for (const auto& instance : label->config().instances) {
                if (instance.visible && instance.str.find(text) != std::string::npos) {
                    return rig.host.click(instance.rect.x + instance.rect.width * 0.5f,
                                          instance.rect.y + instance.rect.height * 0.5f);
                }
            }
        }
        return false;
    };
    CHECK(follow("Guide"));
    CHECK(follow("Elsewhere"));
    CHECK(follow("Website"));
    CHECK(calls == std::vector<std::string>{"open:quick-start#next-steps",
                                            "url:https://cyberether.org/docs/not-bundled#part",
                                            "open:quick-start#"});
}

TEST_CASE("Docs tab settles under identical updates", "[core][sakura][views]") {
    const Docs docs = Docs::Parse({
        {"overview", "---\ntitle: Overview\norder: 1\ncategory: Getting Started\n---\n\n"
                     "Intro.\n\n## First Steps\n\nText."},
        {"platforms", "---\ntitle: Platforms\norder: 2\ncategory: Usage\n---\n\nThree ways."},
        {"native", "---\ntitle: Native\norder: 3\ncategory: Usage\nparent: platforms\n---\n\nDesktop."},
    });
    ModalRig rig;
    Frames frames(rig.host, kWide, rig.scene.ctx);
    DocsView view;
    DocsView::Config config{.docs = &docs, .page = "native", .anchor = "", .navigation = 1};
    const auto update = [&] {
        view.update(config);
        rig.modal.update({.content = &view.component(), .size = Extent2D<F32>{1200.0f, 900.0f}});
    };
    CHECK(Settles(frames, update));

    config.page = "overview";
    config.anchor = "first-steps";
    config.navigation = 2;
    CHECK(Settles(frames, update));
}

namespace {

Docs SearchDocs() {
    return Docs::Parse({
        {"overview", "---\ntitle: Overview\norder: 1\ncategory: Getting Started\n---\n\nIntro to the blueprint."},
        {"plugins", "---\ntitle: Creating Plugins\norder: 2\ncategory: Guides\n---\n\n"
                    "## Bundling\n\nUse the blueprint bundler.\n\n"
                    "## Folder Layout\n\nThe blueprint folder layout."},
    });
}

}  // namespace

TEST_CASE("Docs search keeps one height across the hint, the results, and the no-results state",
          "[core][sakura][views]") {
    const Docs docs = SearchDocs();
    KeyedModalRig rig;
    DocsSearchView view;
    std::string query;
    rig.update = [&] {
        view.update({.docs = &docs, .query = query, .onQueryChange = [&](const std::string& next) { query = next; }});
        rig.modal.update(view.layer());
    };
    REQUIRE(rig.settles());
    CHECK(ShownText(view.component(), "Search the documentation.") != nullptr);
    CHECK(Find<Sakura::HighlightText>(view.component()).empty());
    const F32 height = Peek::Frame(view.component()).height;
    REQUIRE(height > 0.0f);

    rig.type("blueprint");
    CHECK(query == "blueprint");
    REQUIRE(rig.settles());
    CHECK(Find<Sakura::HighlightText>(view.component()).size() == docs.search("blueprint", 6).size());
    CHECK(ShownText(view.component(), "Creating Plugins") != nullptr);
    CHECK(Peek::Frame(view.component()).height == height);

    query = "zzz";
    REQUIRE(rig.settles());
    CHECK(ShownText(view.component(), "No results for \"zzz\".") != nullptr);
    CHECK(Find<Sakura::HighlightText>(view.component()).empty());
    CHECK(Peek::Frame(view.component()).height == height);
}

TEST_CASE("Docs search opens the selected section from the keyboard and closes on escape and outside clicks",
          "[core][sakura][views]") {
    const Docs docs = SearchDocs();
    KeyedModalRig rig;
    DocsSearchView view;
    std::vector<std::string> opened;
    U64 closes = 0;
    rig.update = [&] {
        view.update({
            .docs = &docs,
            .query = "blueprint",
            .onOpen = [&](const std::string& page, const std::string& anchor) {
                opened.push_back(page + "#" + anchor);
            },
            .onClose = [&] { ++closes; },
        });
        rig.modal.update(view.layer());
    };
    REQUIRE(rig.settles());
    const auto hits = docs.search("blueprint", 6);
    REQUIRE(hits.size() >= 2);
    const auto expected = [&](U64 index) {
        return docs.pages()[hits[index].page].slug + "#" + hits[index].anchor;
    };

    rig.press(KeyCode::Enter);
    rig.press(KeyCode::DownArrow);
    rig.press(KeyCode::Enter);
    rig.press(KeyCode::UpArrow);
    rig.press(KeyCode::UpArrow);
    rig.press(KeyCode::Enter);
    CHECK(opened == std::vector<std::string>{expected(0), expected(1), expected(hits.size() - 1)});

    const auto card = Peek::Frame(view.component());
    rig.click({card.x + card.width * 0.5f, card.bottom() - 4.0f});
    CHECK(closes == 0);
    rig.click({card.x * 0.5f, card.y + card.height * 0.5f});
    CHECK(closes == 1);
    rig.press(KeyCode::Escape);
    CHECK(closes == 2);
}

TEST_CASE("Docs search presenters open the modal, store the query, and replace the modal with the docs page",
          "[core][sakura][views]") {
    Mailbox mailbox;
    const auto context = mailbox.context();
    WorkbenchActions actions(mailbox.state, mailbox.callbacks);
    actions.handle(MailSetDocsQuery{.query = "bundler"});
    CHECK(mailbox.state.interface.docsQuery == "bundler");

    mailbox.state.modal.content = ModalContent::DocsSearch;
    const auto config = ModalPresenter(context).build();
    CHECK(config.docsSearch.query == "bundler");
    CHECK(config.docsSearch.docs == &Docs::Bundled());

    config.docsSearch.onQueryChange("bundle");
    REQUIRE(mailbox.last<MailSetDocsQuery>() != nullptr);
    CHECK(mailbox.last<MailSetDocsQuery>()->query == "bundle");
    mailbox.mails.clear();
    config.docsSearch.onOpen("plugins", "bundling");
    REQUIRE(mailbox.mails.size() == 2);
    CHECK(mailbox.mails[0].is<MailCloseModal>());
    const auto* open = mailbox.mails[1].getIf<MailOpenDocs>();
    REQUIRE(open != nullptr);
    CHECK(open->page == "plugins");
    CHECK(open->anchor == "bundling");
}

TEST_CASE("Welcome screen scrolls back to the top on a new visit and keeps its scroll within one",
          "[core][sakura][views]") {
    WelcomeRig rig({0.0f, 0.0f, 1400.0f, 480.0f});
    auto config = rig.build();
    rig.show(config);
    const auto cards = Find<Sakura::FlowgraphCard>(rig.root());
    REQUIRE(cards.size() > 3);
    const F32 top = Peek::Frame(*cards.back()).y;
    const auto scroll = [&] {
        rig.host.send(Wheel(rig.bounds.width * 0.7f, rig.bounds.height * 0.5f, -3.0f));
        rig.host.place(rig.scene.ctx, rig.bounds);
    };

    scroll();
    const F32 scrolled = Peek::Frame(*cards.back()).y;
    CHECK(scrolled < top);
    rig.show(config);
    CHECK(Peek::Frame(*cards.back()).y == scrolled);

    config.visit += 1;
    rig.show(config);
    rig.show(config);
    CHECK(Peek::Frame(*cards.back()).y == top);
}

TEST_CASE("Titlebar shows the new tab sidebar toggle only while tabs are hidden and stretches to the sidebar edge",
          "[core][sakura][views]") {
    Mailbox mailbox;
    const auto context = mailbox.context();
    WorkbenchActions actions(mailbox.state, mailbox.callbacks);
    REQUIRE(mailbox.state.tabsHidden());

    auto config = TitlebarPresenter(context).build();
    REQUIRE(config.sidebarOpen.has_value());
    CHECK(*config.sidebarOpen);
    TitlebarView view;
    view.update(config);
    CHECK(view.leadingReach() == Sakura::Dock::ContentPadding + SidebarTiles::SidebarWidth);
    CHECK(ShownText(view.leading(), ICON_LC_PANEL_LEFT_CLOSE) != nullptr);

    mailbox.mails.clear();
    config.onAction(TitlebarView::Action::ToggleSidebar);
    REQUIRE(mailbox.last<MailSetWelcomeSidebar>() != nullptr);
    CHECK_FALSE(mailbox.last<MailSetWelcomeSidebar>()->open);
    actions.handle(*mailbox.last<MailSetWelcomeSidebar>());
    CHECK_FALSE(mailbox.state.interface.welcomeSidebarOpen);
    CHECK_FALSE(WelcomePresenter(context).build().sidebarOpen);

    view.update(TitlebarPresenter(context).build());
    CHECK(view.leadingReach() == 0.0f);
    CHECK(ShownText(view.leading(), ICON_LC_PANEL_LEFT_OPEN) != nullptr);

    mailbox.state.interface.startTab = true;
    REQUIRE_FALSE(mailbox.state.tabsHidden());
    CHECK_FALSE(TitlebarPresenter(context).build().sidebarOpen.has_value());
}

TEST_CASE("Welcome category cells glide to their section and back to top returns to the top",
          "[core][sakura][views]") {
    WelcomeRig rig({0.0f, 0.0f, 1400.0f, 480.0f});
    rig.show();
    const auto topmost = [&](const std::string& str) -> Sakura::Text* {
        Sakura::Text* found = nullptr;
        for (auto* text : Find<Sakura::Text>(rig.root())) {
            if (text->visible() && text->config().str == str &&
                (!found || Peek::Frame(*text).y < Peek::Frame(*found).y)) {
                found = text;
            }
        }
        return found;
    };
    auto* heading = ShownText(rig.root(), "DSP Flowgraphs");
    REQUIRE(heading != nullptr);
    const F32 resting = Peek::Frame(*heading).y;
    REQUIRE(resting > rig.bounds.height);
    CHECK(ShownText(rig.root(), "Back to top") == nullptr);

    auto* cell = topmost("DSP");
    REQUIRE(cell != nullptr);
    const auto point = Center(*cell);
    REQUIRE(point.y < rig.bounds.height);
    CHECK(rig.host.send(Mouse(MouseEventType::Click, point.x, point.y)));
    rig.host.send(Mouse(MouseEventType::Release, point.x, point.y));
    rig.show();
    rig.wait(0.6);
    rig.show();
    CHECK(Peek::Frame(*heading).y < resting);
    CHECK(Peek::Frame(*heading).y < rig.bounds.height * 0.5f);

    auto* back = ShownText(rig.root(), "Back to top");
    REQUIRE(back != nullptr);
    const auto backPoint = Center(*back);
    rig.host.send(Mouse(MouseEventType::Click, backPoint.x, backPoint.y));
    rig.host.send(Mouse(MouseEventType::Release, backPoint.x, backPoint.y));
    rig.show();
    rig.wait(0.6);
    rig.show();
    CHECK(std::abs(Peek::Frame(*heading).y - resting) <= 1.0f);
}

TEST_CASE("Welcome category cells clear an active search before gliding to their section", "[core][sakura][views]") {
    WelcomeRig rig({0.0f, 0.0f, 1400.0f, 480.0f});
    rig.mailbox.state.interface.welcomeQuery = "FM";
    rig.show();
    REQUIRE(ShownText(rig.root(), "Basics Flowgraphs") == nullptr);
    Sakura::Text* cell = nullptr;
    for (auto* text : Find<Sakura::Text>(rig.root())) {
        if (text->visible() && text->config().str == "Basics" && (!cell || Peek::Frame(*text).y < Peek::Frame(*cell).y)) {
            cell = text;
        }
    }
    REQUIRE(cell != nullptr);
    CHECK(cell->config().shrinkToFit);
    const auto point = Center(*cell);
    REQUIRE(point.y < rig.bounds.height);
    rig.mailbox.mails.clear();
    CHECK(rig.host.send(Mouse(MouseEventType::Click, point.x, point.y)));
    rig.host.send(Mouse(MouseEventType::Release, point.x, point.y));
    REQUIRE(rig.mailbox.last<MailSetWelcomeQuery>() != nullptr);
    CHECK(rig.mailbox.last<MailSetWelcomeQuery>()->query.empty());

    rig.mailbox.state.interface.welcomeQuery.clear();
    rig.show();
    rig.wait(0.6);
    rig.show();
    auto* heading = ShownText(rig.root(), "Basics Flowgraphs");
    REQUIRE(heading != nullptr);
    CHECK(Peek::Frame(*heading).y < rig.bounds.height * 0.5f);
}

TEST_CASE("Welcome category cells clear an active search even when their section is still shown",
          "[core][sakura][views]") {
    WelcomeRig rig({0.0f, 0.0f, 1400.0f, 480.0f});
    rig.mailbox.state.interface.welcomeQuery = "FM";
    rig.show();
    REQUIRE(ShownText(rig.root(), "Receivers Flowgraphs") != nullptr);
    Sakura::Text* cell = nullptr;
    for (auto* text : Find<Sakura::Text>(rig.root())) {
        if (text->visible() && text->config().str == "Receivers" &&
            (!cell || Peek::Frame(*text).y < Peek::Frame(*cell).y)) {
            cell = text;
        }
    }
    REQUIRE(cell != nullptr);
    const auto point = Center(*cell);
    REQUIRE(point.y < rig.bounds.height);
    rig.mailbox.mails.clear();
    CHECK(rig.host.send(Mouse(MouseEventType::Click, point.x, point.y)));
    rig.host.send(Mouse(MouseEventType::Release, point.x, point.y));
    REQUIRE(rig.mailbox.last<MailSetWelcomeQuery>() != nullptr);
    CHECK(rig.mailbox.last<MailSetWelcomeQuery>()->query.empty());
}
