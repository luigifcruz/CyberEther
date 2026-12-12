#include <jetstream/render/sakura/components/code_editor.hh>

#include <jetstream/render/sakura/clipboard.hh>
#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/button.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/polyline.hh>
#include <jetstream/render/sakura/components/status_bar.hh>
#include <jetstream/render/sakura/components/text_editor.hh>
#include <jetstream/render/sakura/components/text_view.hh>
#include <jetstream/render/tools/icons_lucide.hh>

#include "../context.hh"
#include "../detail/corner_mask.hh"
#include "../metrics.hh"
#include "tools/text.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kConsoleHeaderHeight = 18.0f;
constexpr F32 kConsoleHeaderTint = 0.06f;
constexpr F32 kConsoleIconSize = 11.0f;
constexpr F32 kConsoleButtonWidth = 22.0f;
constexpr F32 kConsoleButtonGap = 2.0f;
constexpr F32 kConsoleButtonInset = 1.5f;
constexpr F32 kConsoleButtonRounding = 3.0f;
constexpr F32 kConsoleGripWidth = 32.0f;
constexpr F32 kConsoleGripHeight = 3.0f;
constexpr F32 kConsoleAutoHeightLimit = 128.0f;
constexpr F32 kConsoleMinHeight = 28.0f;
constexpr F32 kConsoleMaxHeightRatio = 0.55f;

bool SameEditorConfig(const CodeEditor::Config& a, const CodeEditor::Config& b) {
    return a.id == b.id && a.value == b.value && a.fontSize == b.fontSize && a.lineNumbers == b.lineNumbers &&
           a.showActiveLine == b.showActiveLine && a.errorLine == b.errorLine && a.lineWrapping == b.lineWrapping &&
           a.scrollPastEnd == b.scrollPastEnd && a.language == b.language &&
           a.padding == b.padding && a.rounding == b.rounding && a.backgroundColorKey == b.backgroundColorKey &&
           a.fontName == b.fontName;
}

TextEditor::Language ToEditorLanguage(CodeEditor::Language language) {
    switch (language) {
        case CodeEditor::Language::Markdown:
            return TextEditor::Language::Markdown;
        case CodeEditor::Language::Yaml:
            return TextEditor::Language::Yaml;
        case CodeEditor::Language::Samurai:
            return TextEditor::Language::Samurai;
        case CodeEditor::Language::Plain:
            return TextEditor::Language::Plain;
        default:
            return TextEditor::Language::Python;
    }
}

}  // namespace

struct CodeEditor::Impl {
    Config config;

    Box backgroundBox;
    TextEditor textEditor;
    TextView consoleView;
    Box consoleChrome;
    Box consoleGrip;
    Label consoleIcon;
    Button consoleCopy;
    Button consoleMaximize;
    StatusBar statusBar;
    Polyline cornerMask;

    Rect viewRect;
    F32 fontSizePixels = Typography::FontSize;
    F32 ratio = 1.0f;
    bool consoleCollapsed = true;
    bool consoleMaximized = false;
    bool consoleCopied = false;
    Rect consoleCopyRect;
    Rect consoleDragRect;
    bool consoleGripHovered = false;
    bool consoleResizing = false;
    F32 consoleResizeOffset = 0.0f;
    std::optional<F32> consoleResizeHeightPixels;
    F32 consolePanelHeight = 0.0f;
    std::optional<F32> consoleHeight;
    bool consoleStale = true;
    bool editorStale = true;
    F32 syncedRatio = 0.0f;
    F32 barHeight = 0.0f;
    std::optional<Extent2D<F32>> reportedOverflow;

    F32 pixelRatio() const {
        return ratio;
    }
    F32 verticalPaddingLogical() const {
        return config.padding.has_value() ? config.padding->top + config.padding->bottom : 0.0f;
    }
    std::optional<Padding> editorPaddingPixels() const {
        if (!config.padding.has_value()) {
            return std::nullopt;
        }
        const F32 ratio = pixelRatio();
        return Padding{
            config.padding->left * ratio,
            config.padding->top * ratio,
            config.padding->right * ratio,
            config.padding->bottom * ratio,
        };
    }
    F32 lineHeightPixels() const { return std::max(1.0f, fontSizePixels * Typography::CodeLineHeight); }
    F32 barHeightPixels() const { return barHeight; }

    bool consoleVisible() const { return config.consoleVisible; }
    bool consoleExpanded() const { return consoleVisible() && !consoleCollapsed; }
    bool statusVisible() const {
        return config.alwaysShowStatusBar || !config.status.empty() || consoleVisible() || !config.templates.empty();
    }

    F32 statusBarHeightPixels() const { return statusVisible() ? barHeightPixels() : 0.0f; }
    F32 statusBarTopPixels() const { return std::max(viewRect.y, viewRect.bottom() - statusBarHeightPixels()); }
    F32 editorContentBottomPixels() const {
        return statusVisible() ? statusBarTopPixels() : viewRect.bottom();
    }
    F32 consoleHeaderHeightPixels() const {
        return std::round(kConsoleHeaderHeight * pixelRatio());
    }
    F32 consoleDividerHeightPixels() const { return consoleExpanded() ? consoleHeaderHeightPixels() : 0.0f; }

    F32 consoleMinEditorHeightPixels() const {
        return verticalPaddingLogical() * pixelRatio() + lineHeightPixels() * 3.0f;
    }
    F32 consoleMaxHeightPixels() const {
        if (!consoleVisible()) {
            return 0.0f;
        }
        const F32 contentHeight = editorContentBottomPixels() - viewRect.y;
        const F32 room = std::max(0.0f, contentHeight - consoleDividerHeightPixels());
        const F32 available = std::max(room - consoleMinEditorHeightPixels(), kConsoleMinHeight * pixelRatio());
        return std::min({room, available, contentHeight * kConsoleMaxHeightRatio});
    }
    F32 preferredConsoleHeight(CodeEditor& self, const Context& ctx, F32 width) {
        if (consoleResizeHeightPixels) {
            return *consoleResizeHeightPixels;
        }
        if (consoleHeight) {
            return Px(ctx, *consoleHeight);
        }
        const F32 limit = Px(ctx, kConsoleAutoHeightLimit);
        if (config.consoleOutput.size() * consoleLineHeightPixels() >= limit) {
            return limit;
        }
        const F32 height = self.measureChild(consoleView, ctx, {width, limit}).y;
        return std::max(Px(ctx, kConsoleMinHeight), std::ceil(height));
    }
    F32 consolePanelTopPixels() const { return editorContentBottomPixels() - consolePanelHeight; }
    F32 consoleHeaderTopPixels() const { return consolePanelTopPixels() - consoleDividerHeightPixels(); }

    Rect editorAreaRect() const {
        const F32 bottom = consoleExpanded() ? consoleHeaderTopPixels() : editorContentBottomPixels();
        return {viewRect.x, viewRect.y, viewRect.width, std::max(0.0f, bottom - viewRect.y)};
    }
    Rect consoleHeaderRect() const {
        return {viewRect.x, consoleHeaderTopPixels(), viewRect.width, consoleDividerHeightPixels()};
    }
    Rect consolePanelRect() const {
        return {viewRect.x, consolePanelTopPixels(), viewRect.width, consolePanelHeight};
    }
    Rect statusBarRect() const {
        return {viewRect.x, statusBarTopPixels(), viewRect.width, statusBarHeightPixels()};
    }

    F32 consoleLineHeightPixels() const {
        return fontSizePixels * Typography::ConsoleScale * Typography::BodyLineHeight;
    }

    void sync(const Context& ctx) {
        ratio = ctx.pixelRatio;
        fontSizePixels = config.fontSize * ratio;
        consoleStale = consoleStale || syncedRatio != ratio;
        if (consoleExpanded() && consoleStale) {
            consoleStale = false;
            const F32 padX = Px(ctx, Spacing::Small);
            const F32 padY = Px(ctx, Spacing::XSmall);
            consoleView.update({
                .id = config.id + ":console",
                .value = Jetstream::Text::JoinLines(config.consoleOutput),
                .fontSize = fontSizePixels,
                .fontScale = Typography::ConsoleScale,
                .lineHeight = Typography::BodyLineHeight,
                .stickToBottom = true,
                .wrap = TextGrid::Wrap::Word,
                .padding = Padding{padX, padY, padX, padY},
                .backgroundColorKey = "card",
                .textColorKey = "text_primary",
            });
        }
        if (!editorStale && syncedRatio == ratio) {
            return;
        }
        editorStale = false;
        syncedRatio = ratio;
        textEditor.update({
            .id = config.id + ":text",
            .value = config.value,
            .fontSize = fontSizePixels,
            .fontName = config.fontName,
            .monospace = IsMonospaceFont(config.fontName),
            .lineNumbers = config.lineNumbers,
            .showActiveLine = config.showActiveLine,
            .errorLine = config.errorLine,
            .wrap = config.language == Language::Markdown                    ? TextGrid::Wrap::Word
                    : !config.lineWrapping                                   ? TextGrid::Wrap::None
                    : config.language == Language::Plain                     ? TextGrid::Wrap::Word
                                                                             : TextGrid::Wrap::Character,
            .scrollPastEnd = config.scrollPastEnd,
            .padding = editorPaddingPixels(),
            .language = ToEditorLanguage(config.language),
            .backgroundColorKey = config.rounding > 0.0f ? std::string("transparent") : config.backgroundColorKey,
            .textColorKey = "editor_text",
            .lineNumberColorKey = "editor_line_number",
            .gutterSeparatorColorKey = "editor_gutter_separator",
            .selectionColorKey = "editor_selection",
            .selectionMatchColorKey = "editor_selection_match",
            .cursorColorKey = "editor_cursor",
            .scrollbarTrackColorKey = "editor_scrollbar_track",
            .scrollbarThumbColorKey = "editor_scrollbar_thumb",
            .onChange = [this](std::string value) {
                if (config.onChange) {
                    config.onChange(std::move(value));
                }
            },
            .onSubmit = [this](std::string value) {
                if (config.onSubmit) {
                    config.onSubmit(std::move(value));
                }
            },
        });
    }

    void layoutConsoleHeader(CodeEditor& self, const Context& ctx) {
        const auto header = consoleHeaderRect();
        const bool visible = !viewRect.empty() && !header.empty();
        const F32 pad = std::round(Px(ctx, Spacing::XSmall));
        const F32 gap = std::round(Px(ctx, kConsoleButtonGap));
        const F32 line = Hairline(ctx);
        const F32 width = std::round(Px(ctx, kConsoleButtonWidth));
        const F32 height = std::max(0.0f, header.height - 2.0f * line);
        const F32 top = std::round(header.y) + line;
        const Rect maximize = {header.right() - pad - width, top, width, height};
        const Rect copy = {maximize.x - gap - width, top, width, height};
        const bool showCopy = visible && !config.consoleOutput.empty() &&
                              copy.x >= header.center().x + Px(ctx, Spacing::Small);
        consoleCopyRect = showCopy ? copy : Rect{};
        const F32 actionsLeft = showCopy ? consoleCopyRect.x : maximize.x;
        const F32 gripRoom = 2.0f * (actionsLeft - header.center().x - gap);
        const F32 gripWidth = std::clamp(gripRoom, 0.0f, Px(ctx, kConsoleGripWidth));
        const bool draggable = visible && !consoleMaximized && gripWidth > 0.0f;
        consoleDragRect = draggable ? Rect{header.x, header.y, actionsLeft - header.x, header.height} : Rect{};

        const auto fill = BlendOver(ctx.color("card"), WithAlpha(ctx.color("cyber_blue"), kConsoleHeaderTint));
        const auto border = ctx.color("tile_border");
        consoleChrome.update({
            .instances = {
                {.rect = header, .visible = visible, .backgroundColor = fill, .corners = Box::TopLeft | Box::TopRight},
                {.rect = {header.x, std::round(header.y), header.width, line},
                 .visible = visible && !consoleMaximized, .backgroundColor = border, .corners = 0},
                {.rect = {header.x, std::round(header.bottom()) - line, header.width, line},
                 .visible = visible, .backgroundColor = border, .corners = 0},
            },
            .cornerRadius = consoleMaximized ? Px(ctx, config.rounding) : 0.0f,
        });
        const F32 gripHeight = std::max(1.0f, std::round(Px(ctx, kConsoleGripHeight)));
        const auto gripColor = consoleResizing ? "cyber_blue" : consoleGripHovered ? "text_primary" : "text_secondary";
        consoleGrip.update({
            .instances = {{
                .rect = {std::round(header.x + (header.width - gripWidth) * 0.5f),
                         std::round(header.y + (header.height - gripHeight) * 0.5f), gripWidth, gripHeight},
                .visible = draggable,
                .backgroundColor = ctx.color(gripColor),
            }},
            .cornerRadius = gripHeight * 0.5f,
        });
        const Rect iconRect = {header.x + pad, top, width, height};
        consoleIcon.update({
            .instances = {{
                .rect = iconRect,
                .str = ICON_LC_TERMINAL,
                .visible = visible && iconRect.right() + gap <= header.center().x - gripWidth * 0.5f,
                .color = ctx.color("tile_header_text"),
                .fontSize = Px(ctx, kConsoleIconSize),
                .alignment = {1, 1},
            }},
            .clip = header,
            .fontName = Typography::IconFont,
            .maxCharacters = 4,
        });
        self.layoutChild(ctx, consoleChrome, header);
        self.layoutChild(ctx, consoleGrip, header);
        self.layoutChild(ctx, consoleIcon, header);

        const auto action = [&](Button& button, const Rect& rect, const char* icon, const char* accent,
                                Callback<void()> onClick) {
            if (rect.empty() && button.visible()) {
                self.cancelMouse(button);
            }
            button.setVisible(!rect.empty());
            if (rect.empty()) {
                return;
            }
            button.update({
                .str = icon,
                .colorKey = "transparent",
                .hoveredColorKey = "chrome_button_hover",
                .activeColorKey = "tile_button_active_bg",
                .borderColorKey = "transparent",
                .textColorKey = accent ? accent : "tile_header_text",
                .hoveredTextColorKey = accent ? accent : "tile_button_hover",
                .textScale = kConsoleIconSize / Typography::FontSize,
                .rounding = kConsoleButtonRounding,
                .backgroundInset = kConsoleButtonInset,
                .padding = {0.0f, 0.0f},
                .onClick = std::move(onClick),
            });
            self.layoutChild(ctx, button, rect, header);
        };
        action(consoleCopy, consoleCopyRect, consoleCopied ? ICON_LC_CHECK : ICON_LC_COPY,
               consoleCopied ? "run_state_running" : nullptr, [this, &self, window = ctx.render]() {
                   SetClipboardText(window, Jetstream::Text::JoinLines(config.consoleOutput));
                   consoleCopied = true;
                   self.invalidate(Dirty::Layout);
               });
        action(consoleMaximize, visible ? maximize : Rect{}, consoleMaximized ? ICON_LC_MINIMIZE_2 : ICON_LC_MAXIMIZE_2,
               consoleMaximized ? "cyber_blue" : nullptr, [this, &self]() {
                   consoleMaximized = !consoleMaximized;
                   consoleGripHovered = false;
                   self.invalidate(Dirty::Layout);
               });
    }

    bool handleChromeMouse(CodeEditor& self, const MouseEvent& event) {
        switch (event.type) {
            case MouseEventType::Click: {
                if (event.button != MouseButton::Left) {
                    return false;
                }
                if (consoleDragRect.contains(event.position)) {
                    consoleResizing = true;
                    consoleResizeOffset = consolePanelTopPixels() - event.position.y;
                    self.invalidate(Dirty::Layout);
                    return true;
                }
                return false;
            }
            case MouseEventType::Move: {
                if (consoleResizing) {
                    self.requestCursor(SurfaceCursor::ResizeNS);
                    const F32 requested = editorContentBottomPixels() - event.position.y - consoleResizeOffset;
                    const F32 minimum = kConsoleMinHeight * pixelRatio();
                    const F32 height = std::clamp(requested, minimum, std::max(minimum, consoleMaxHeightPixels()));
                    if (height != consoleResizeHeightPixels.value_or(consolePanelHeight)) {
                        consoleResizeHeightPixels = height;
                        self.invalidate(Dirty::Layout);
                    }
                    return true;
                }
                return false;
            }
            case MouseEventType::Cancel: {
                if (consoleResizing) {
                    consoleResizing = false;
                    consoleResizeHeightPixels.reset();
                    self.invalidate(Dirty::Layout);
                }
                return false;
            }
            case MouseEventType::Release: {
                if (event.button != MouseButton::Left || !consoleResizing) {
                    return false;
                }
                if (consoleResizeHeightPixels) {
                    consoleHeight = *consoleResizeHeightPixels / pixelRatio();
                    consoleResizeHeightPixels.reset();
                }
                consoleResizing = false;
                self.invalidate(Dirty::Layout);
                return true;
            }
            default:
                return false;
        }
    }
};

CodeEditor::CodeEditor() {
    this->impl = std::make_unique<Impl>();
    setClipsChildren(true);
    addChild(impl->backgroundBox);
    addChild(impl->textEditor);
    addChild(impl->consoleView);
    addChild(impl->consoleChrome);
    addChild(impl->consoleGrip);
    addChild(impl->consoleIcon);
    addChild(impl->consoleCopy);
    addChild(impl->consoleMaximize);
    addChild(impl->statusBar);
    addChild(impl->cornerMask);
}

CodeEditor::~CodeEditor() = default;

void CodeEditor::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    impl->editorStale = impl->editorStale || !SameEditorConfig(impl->config, config);
    const bool outputChanged = config.consoleOutput != impl->config.consoleOutput;
    impl->consoleStale = impl->consoleStale || config.id != impl->config.id ||
                         config.fontSize != impl->config.fontSize || outputChanged;
    if (outputChanged) {
        impl->consoleCopied = false;
    }
    if (!config.consoleVisible || config.id != impl->config.id) {
        impl->consoleMaximized = false;
        impl->consoleCopied = false;
        impl->consoleGripHovered = false;
        impl->consoleResizing = false;
        impl->consoleResizeHeightPixels.reset();
    }
    impl->config = std::move(config);
}

Extent2D<F32> CodeEditor::measure(const Context& ctx, Extent2D<F32> available) {
    const auto& config = impl->config;
    impl->sync(ctx);
    impl->barHeight = measureChild(impl->statusBar, ctx, {std::numeric_limits<F32>::infinity(), std::numeric_limits<F32>::infinity()}).y;
    const F32 width = FillLength(available.x);
    if (config.height != 0.0f) {
        return {width, ResolveLength(ctx, config.height, 0.0f, available.y)};
    }

    const F32 pad = impl->verticalPaddingLogical() * ctx.pixelRatio;
    F32 content = std::max(pad, measureChild(impl->textEditor, ctx, {width, available.y}).y);
    if (impl->consoleExpanded()) {
        content = std::max(content, impl->consoleMinEditorHeightPixels());
        content += impl->consoleHeaderHeightPixels() + impl->preferredConsoleHeight(*this, ctx, available.x);
    }
    content += impl->statusBarHeightPixels();

    const F32 maxHeight = Px(ctx, LogicalViewportHeight(ctx) * std::clamp(config.maxAutoHeightWindowRatio, 0.0f, 1.0f));
    const F32 minHeight = pad + impl->lineHeightPixels();
    const F32 height = std::max(minHeight, maxHeight > 0.0f ? std::min(content, maxHeight) : content);
    return {width, FitLength(height, available.y)};
}

void CodeEditor::layout(const Context& ctx) {
    const auto& config = impl->config;
    impl->sync(ctx);
    impl->barHeight = measureChild(impl->statusBar, ctx, {std::numeric_limits<F32>::infinity(), std::numeric_limits<F32>::infinity()}).y;
    impl->viewRect = frame();

    const Rect viewRect = impl->viewRect;
    const F32 fontSizePixels = impl->fontSizePixels;
    const F32 pixelRatio = impl->pixelRatio();
    const bool visible = !viewRect.empty();
    const auto editorBackground = ctx.color(config.backgroundColorKey);

    impl->backgroundBox.update({
        .instances = {{.rect = viewRect, .visible = visible, .backgroundColor = editorBackground}},
        .cornerRadius = config.rounding * ctx.pixelRatio,
    });

    const bool consoleOn = visible && impl->consoleExpanded();
    impl->consolePanelHeight = 0.0f;
    if (consoleOn && impl->consoleMaximized) {
        const F32 content = impl->editorContentBottomPixels() - viewRect.y;
        impl->consolePanelHeight = std::max(0.0f, content - impl->consoleHeaderHeightPixels());
    } else if (consoleOn) {
        const F32 height = impl->preferredConsoleHeight(*this, ctx, viewRect.width);
        impl->consolePanelHeight = std::min(impl->consoleMaxHeightPixels(), height);
    }
    const auto panel = impl->consolePanelRect();
    if (impl->consoleMaximized && impl->textEditor.visible()) {
        cancelMouse(impl->textEditor);
        releaseFocusWithin(impl->textEditor);
    }
    impl->textEditor.setVisible(!impl->consoleMaximized);
    impl->consoleView.setVisible(consoleOn);

    impl->statusBar.update({
        .id = config.id + ":status",
        .status = config.status,
        .tone = config.statusTone,
        .toggleText = impl->consoleVisible() ? "Console" : "",
        .toggleExpanded = impl->consoleExpanded(),
        .menuText = config.templates.empty() ? "" : "Templates",
        .menuOptions = config.templates,
        .fontSize = fontSizePixels,
        .cornerRadius = config.rounding * pixelRatio,
        .onToggle = [this]() {
            impl->consoleCollapsed = !impl->consoleCollapsed;
            impl->consoleMaximized = false;
            impl->consoleCopied = false;
            impl->consoleGripHovered = false;
            invalidate(Dirty::Layout);
        },
        .onSelect = [this](U64 index) {
            if (impl->config.onTemplateSelect) {
                impl->config.onTemplateSelect(index);
            }
        },
    });

    layoutChild(ctx, impl->backgroundBox, frame());
    if (!impl->consoleMaximized) {
        layoutChild(ctx, impl->textEditor, impl->editorAreaRect());
    }
    if (config.onContentOverflow) {
        Extent2D<F32> overflow{0.0f, 0.0f};
        if (!impl->consoleMaximized) {
            const auto& metrics = impl->textEditor.metrics();
            const Rect area = impl->editorAreaRect();
            const F32 ratio = std::max(1e-3f, pixelRatio);
            overflow = {(metrics.contentWidth - area.width) / ratio, (metrics.contentHeight - area.height) / ratio};
        }
        if (impl->reportedOverflow != overflow) {
            impl->reportedOverflow = overflow;
            config.onContentOverflow(overflow);
        }
    }
    if (consoleOn) {
        layoutChild(ctx, impl->consoleView, panel);
    }
    impl->layoutConsoleHeader(*this, ctx);
    layoutChild(ctx, impl->statusBar, impl->statusBarRect());
    UpdateCornerMask(ctx, impl->cornerMask, config.rounding > 0.0f ? Rect{} : viewRect, clip());
}

std::optional<SurfaceCursor> CodeEditor::cursorOverChildren(const Extent2D<F32>& point) const {
    if (impl->consoleDragRect.contains(point)) {
        return SurfaceCursor::ResizeNS;
    }
    return std::nullopt;
}

bool CodeEditor::mouseEvent(const MouseEvent& event) {
    if (event.type == MouseEventType::Move || event.type == MouseEventType::Leave || event.type == MouseEventType::Cancel) {
        const bool hovered = event.type == MouseEventType::Move && impl->consoleDragRect.contains(event.position);
        if (hovered != impl->consoleGripHovered) {
            impl->consoleGripHovered = hovered;
            invalidate(Dirty::Layout);
        }
        if (impl->consoleCopied && (event.type != MouseEventType::Move || !impl->consoleCopyRect.contains(event.position))) {
            impl->consoleCopied = false;
            invalidate(Dirty::Layout);
        }
    }
    if (impl->consoleResizing && impl->handleChromeMouse(*this, event)) {
        return true;
    }
    if (mouseEventChildren(event)) {
        return true;
    }
    return impl->handleChromeMouse(*this, event);
}

}  // namespace Jetstream::Sakura
