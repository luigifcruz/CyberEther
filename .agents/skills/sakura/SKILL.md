---
name: sakura
description: Create or change a Sakura UI component (anything deriving from Sakura::Component under include/jetstream/render/sakura/components or src/render/sakura). Covers file placement, the Config + update + Impl shape, the update/sync/measure/layout contract, events and hover, children and popups, drawable leaves, units and size conventions, config field names, shared helpers, and required tests. Load whenever a Sakura component is added, ported from ImGui, or its sizing, config or children change.
---

# Sakura

Sakura is CyberEther's retained UI. The whole compositor lives in one root canvas built from a tree of `Sakura::Component` objects. The render window presents the canvas natively, and the viewport feeds input through `Render::InputState`. A component is configured by its owner. Its parent measures and lays it out only when something changed. A few leaf drawables draw it, and they repaint only when their config actually changes.

The rules below came out of a full audit of every component. Each one fixes a bug or an inconsistency that existed before, so do not relax a rule because a local shortcut looks simpler. If the code no longer matches a rule, or your change makes a rule wrong, finish the task and then tell the user which rule in this skill needs updating.

## Mental model

Every frame, in this order:

1. **Owners call `update(Config)`** from the compositor poll phase. Views rebuild every config every frame, so `update` compares the new config with the stored one and calls `invalidate(Dirty::Layout)` only when it changed.
2. **The canvas builds** new drawables and restructures after tree changes (`Dirty::Tree`, `Dirty::Order`). Building a `Box`, `Label`, `Polyline` or `Curves` creates no GPU objects, because they draw through the canvas `Painter`. Only `Image` still rebuilds for a resource change (`Dirty::Resource`).
3. **Layout is retained.** Parents call `measureChild` to ask a child for a size, then `layoutChild` to give it a frame. `layoutChild` skips a child that is not layout dirty when its frame, clip, offset and context key (pixel ratio, font size, font revision, translation, backdrop keys) are unchanged, and `measureChild` returns a cached size until the child or its subtree changes. A settled tree does no layout at all.
4. **Input runs between two layout passes.** The canvas lays out, dispatches the frame's input, then lays out again (with `ctx.deltaTime` of 0) if input dirtied anything. So `layout` can run twice in one frame. Animate from `ctx.time` or integrate `ctx.deltaTime`, never step once per `layout` call.
5. **Only leaves paint**: `Box`, `Label`, `Polyline`, `Curves` and `Image`. They diff their config and call `invalidate(Dirty::Paint)` only when something changed. A settled tree does no layout, no rebuild, no restructure and no repaint.

Layout runs again only when something asks for it:

| Trigger | How |
|---|---|
| A config change | `update` calls `invalidate(Dirty::Layout)` |
| An event changing state (hover, press, scroll, drag) | The handler calls `invalidate(Dirty::Layout)` |
| A child that changed | Its invalidation marks every ancestor, hidden ones included, so the parent that decides its visibility (culling, popups) lays out again. A hidden subtree still never lays itself out. |
| A tree or visibility change | `addChild`, `removeChild`, `setChildren`, `mountChildren` and `setVisible` mark the parent, unless the parent is the one laying out |
| A new frame, clip, offset or context key from the parent | `layoutChild` compares them |
| Time | `requestFrame(at)`, see Animation below |
| Theme, scale, window focus | The canvas forces one full layout |

Components come in two layers:

| Layer | Examples | Config units | Rounding field |
|---|---|---|---|
| **Basic**, low level, configured by other components | `Box`, `Label`, `Polyline`, `Curves`, `Image`, `TextGrid`, `TextView`, `TextEditor`, `TextMarkdown`, `StatusBar`, `Scroller` | Framebuffer pixels. The owner pre-scales with `Px(ctx, ...)`. | `cornerRadius` |
| **Styled**, used by the compositor | `Button`, `Text`, `Panel`, `Stack`, `Div`, `Table`, `Combo`, `CodeEditor`, `Console`, `Dock`, node family, everything else | Logical units. The component scales with `ctx.pixelRatio` internally. | `rounding` |

The compositor only uses styled components. A new component that the compositor configures is styled.

## Where it lives

| What | Path |
|---|---|
| Public header | `include/jetstream/render/sakura/components/<name>.hh`, one header per component, named after it (`button.hh` for `Button`, `scroll_area.hh` for `ScrollArea`). Its `Config`, enums and subclasses (`NavigationItem` next to `Button`) stay in the same header. Node editor components go in `components/node/` without the `Node` prefix (`node/text_input.hh` for `NodeTextInput`) |
| Implementation | `src/render/sakura/components/<name>.cc`, one source per component next to its header, listed in `src/render/sakura/components/meson.build` (node sources in `components/node/meson.build`) |
| `Callback` | `include/jetstream/render/sakura/callback.hh` |
| `RequestPopup`, `PopupRequest`, `PopupLayer` | `src/render/sakura/detail/popup_layer.hh` (and `popup_layer.cc`) |
| Node pointer helpers (`Pointer`, `Pressable`, `TooltipRequest`) | `src/render/sakura/components/node/pointer.hh` |
| Node input parsing helpers (`ParseFloat`, `DecimalCharacter`, `ScientificCharacter`) | `src/render/sakura/components/node/parse.hh` |
| Public export | add the header to `include/jetstream/render/sakura/base.hh` |
| Private tree internals (drawables, routers, popup layer, text metrics, `ClipLayer`, `Anchored`) | `src/render/sakura/detail/` |
| Private scaling, metrics and shared layout constants, node frame style included (`kNodeFont`, `kNodeFramePadX`/`Y`, `NodeFontOf`, `NodeFrameHeight`) | `src/render/sakura/metrics.hh` (and `metrics.cc`) |
| Geometry helpers (`Intersect`, `Inset`, `Inflate`, `Overlaps`, `Snap`, `RectToScissor`) | `src/render/sakura/detail/helpers.hh` |
| Text helpers shared with the rest of the codebase (`JoinLines`, `SplitLines`, `TrimBlank`, `IsBlank`, `ToLower`) | `src/tools/text.hh` (`#include "tools/text.hh"`), always called as `Jetstream::Text::` inside `Sakura`, where `Text` is the component |
| Public typography constants | `include/jetstream/render/sakura/typography.hh` |
| `Sakura::Fill`, `Padding`, `Component` | `include/jetstream/render/sakura/component.hh` |
| Tests | `tests/core/sakura/<family>.cc`, listed in `tests/core/meson.build` |

Everything is in `namespace Jetstream::Sakura`. There is no nested `Retained` namespace and no `retained/` folder. Include guards follow the path: `JETSTREAM_RENDER_SAKURA_<NAME>_HH` for components (no `COMPONENTS_`), `JETSTREAM_RENDER_SAKURA_DETAIL_<NAME>_HH` for `detail/`, and `JETSTREAM_RENDER_SAKURA_<NAME>_HH` for private headers in `src/render/sakura/` (`metrics.hh` is the exception, `JETSTREAM_RENDER_SAKURA_METRICS_PRIVATE_HH`). Never add a README or design doc under `src/` or `include/`.

## Shape

`Chip` below is an illustrative component, not one in the tree. The real `Badge` has a different config, so never copy field names from this example into an existing component.

Every stateful component has the same shape: a nested `Config`, `update`, the overrides it needs, and all state behind `Impl`.

```cpp
#ifndef JETSTREAM_RENDER_SAKURA_CHIP_HH
#define JETSTREAM_RENDER_SAKURA_CHIP_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/types.hh>

#include <memory>
#include <string>

namespace Jetstream::Sakura {

struct Chip : public Component {
    struct Config {
        std::string str;
        Extent2D<F32> size = {0.0f, 0.0f};
        Extent2D<F32> padding = {8.0f, 3.0f};
        F32 rounding = 8.0f;
        std::string colorKey = "card";

        bool operator==(const Config&) const = default;
    };

    Chip();
    ~Chip();

    void update(Config config);

 protected:
    Extent2D<F32> measure(const Context& ctx, Extent2D<F32> available) override;
    void layout(const Context& ctx) override;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Jetstream::Sakura

#endif  // JETSTREAM_RENDER_SAKURA_CHIP_HH
```

```cpp
#include <jetstream/render/sakura/components/chip.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/text.hh>

#include "../context.hh"
#include "../metrics.hh"

#include <cmath>
#include <limits>
#include <utility>

namespace Jetstream::Sakura {

struct Chip::Impl {
    Config config;
    Box frame;
    Text label;
};

Chip::Chip() {
    impl = std::make_unique<Impl>();
    addChild(impl->frame);
    addChild(impl->label);
}

Chip::~Chip() = default;

void Chip::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    impl->config = std::move(config);
    impl->label.update({.str = impl->config.str});
}

Extent2D<F32> Chip::measure(const Context& ctx, Extent2D<F32> available) {
    const auto& config = impl->config;
    const F32 infinite = std::numeric_limits<F32>::infinity();
    const auto text = measureChild(impl->label, ctx, {infinite, infinite});
    return {ResolveLength(ctx, config.size.x, text.x + 2.0f * Px(ctx, config.padding.x), available.x),
            ResolveLength(ctx, config.size.y, text.y + 2.0f * Px(ctx, config.padding.y), available.y)};
}

void Chip::layout(const Context& ctx) {
    const auto& config = impl->config;
    const Rect bounds = frame();
    impl->frame.update({
        .instances = {{.rect = bounds, .visible = !bounds.empty(), .backgroundColor = ctx.color(config.colorKey)}},
        .cornerRadius = Px(ctx, config.rounding),
    });
    layoutChild(ctx, impl->frame, bounds);
    const auto text = measureChild(impl->label, ctx, {bounds.width, bounds.height});
    layoutChild(ctx, impl->label, {bounds.x + std::floor((bounds.width - text.x) * 0.5f),
                                   bounds.y + std::floor((bounds.height - text.y) * 0.5f), text.x, text.y});
}

}  // namespace Jetstream::Sakura
```

`Impl` holds the config, the child components and all state. An `Impl` helper that needs a protected `Component` call (`measureChild`, `mountChildren`, `requestCursor`) takes the component as `X& self`, as `Table::Impl::columns` and `PillField::Impl::mount` do. Do not add a back pointer unless the component needs one for focus or to invalidate itself from a drawable callback (`Image`).

## Names

### Config nomenclature

- **Rounding:** `rounding` in styled components (logical) and `cornerRadius` in basic ones (pixels). The default is the real value (`Button` uses `8`), never `-1` meaning "default".
- **Padding:**
  - The shape follows what it pads: uniform padding is `F32 padding`, per-axis is `Extent2D<F32> padding` (`Button`, `TextInput`, `ChromeButton`, `Dropdown::rowPadding`), and per-side is `Sakura::Padding`.
  - Use a plain default value, not `std::optional`. The only exception is when the default depends on another field, such as the text grid family and `Markdown`, where unset padding derives from the font size.
  - Never inset a text grid's frame to add spacing. Pass `padding` instead.
- **Font size:** styled components take a logical `fontSize`. `Text` and other role-based text take `scale` (`textScale` on `Button`) relative to `Typography::FontSize` and the font role. Do not invent `editorFontSize`-style variants.
- **Colors:** palette keys as strings, named `colorKey`, `backgroundColorKey`, `textColorKey`, `hoveredColorKey`, `borderColorKey`.
- **Callbacks:** `Callback` fields named `onClick`, `onChange`, `onSelect`, `onClose`, `onToggle`, and so on, for notifications. A query that returns a value is named for what it returns (`describe`, `styler`, `widthLayout`, `tooltip`).
- **Identity:** `std::string id` when the component needs a stable identity for children or state.
- **Content:** a child owned by the caller is `Component* content` (or `left`, `right`, `items`), mounted in `update`. Never take it through a separate setter such as `setChild` or `setContent`. Swapping the content is a new `update`. Containers that use `mountChildren` keep the old child mounted but hidden, so swapping between built children costs a repaint. A child never mounted before restructures once, and `Div`, which uses `setChildren`, detaches the old child.
- **Field order is the designated-initializer order.** Callers must write fields in declaration order, or clang warns with `-Wreorder-init-list`.

### Sizes

One convention for every component size field:

| Value | Meaning |
|---|---|
| `0` | Natural size, what the content needs |
| `> 0` | Fixed size in logical units |
| `Sakura::Fill` (`-1`) | Take the available space |

- **Field shape:** a single dimension is an `F32` (`height`, `width`). Two dimensions are one `Extent2D<F32> size`, never separate `width` and `height` fields.
- **Resolve with the helper:** `ResolveLength(ctx, size, natural, available)` applies the convention and caps to `available`.
- **`Fill` on an unbounded axis** falls back to the `natural` value the component passes. Containers whose natural size comes from flexible layout (`Panel`, `Table`, `ScrollArea`, `Grid`) only compute natural when the size is `0`, and pass `0` otherwise, so `Fill` under infinite space measures to `0` and `Stack` `grow` fills it (`Table` still keeps its natural column width). Controls (`Button`, `TextInput`, `Combo`, `ProgressBar`, `Div`) pass their content size so a filling control in a horizontal stack keeps its natural width. Node controls are the exception: they always sit inside a fixed-width node and simply fill it, so they measure `FillLength(available.x)` with no natural width.
- **Defaults keep the component's usual look.** A component that normally fills its width defaults to `{Fill, 0}`. A caller that wants fill passes `Sakura::Fill` explicitly, never `0`.
- **No extra flags or sentinels.** No `autoHeight`, `autoWidth` or `fill` booleans, no negative magic like "available minus 80", and no `std::optional` size.
- **Limits** are separate fields (`maxWidth`, `maxHeight`, `minimumHeight`), where `0` means no limit.
- **Allocation fields** have their own meaning. `Stack::Item::size` is a fixed main-axis size or natural (with `grow` to expand), `FloatingLayer::Window::size` seeds the initial window rect, and node content uses `NodeContentStack::Flex` (`minimum`, `grow`, `basis`, `resizable`). Set `resizable` on both adjacent flexible items to let the user drag the divider between them.

## Rules

### `update(Config)`

- Returns `void`. It starts with `if (config != impl->config) invalidate(Dirty::Layout);` and then always stores the new config, so fresh callbacks take effect even when nothing else changed. Leaves keep their own diff and invalidate `Paint` instead. `Image` also invalidates `Resource` when its texture changes.
- Every `Config` and every struct inside one has `bool operator==(const X&) const = default;`. Callbacks are `Callback<Signature>`, which compares equal when both are set or both are empty, so a fresh lambda every frame is not a change. A swapped callback is therefore invisible to `update`: anything a callback returns that changes the output (tooltip text, a caption, a filter) must also reach the config as data, such as the text itself or a revision, so a change invalidates.
- A component may narrow the comparison to the fields its layout reads (`Shortcuts` only relayouts when `content` changes).
- An early return for an identical config stores the config first (`impl->config = std::move(config); return;`), or the fresh callbacks are lost.
- It may push child config that does not depend on the context, such as strings, scales and color keys (the label text above, `Button`'s label). Push it every `update`, since the child diffs it.
- A pointer to shared data (`ResultList::Config::items`) compares the pointer, not the content. Pass a revision next to it that bumps when the content changes.
- A query callback whose output feeds a cache (`styler`) comes with a revision field (`styleRevision`) that the owner bumps when the output changes, because replacing the callback is not a change.
- Tree changes (`mountChildren`, `setChildren`, `addChild`, `removeChild`) driven by the config belong here, never in `layout`. The canvas applies tree changes right after `update`, so a child mounted during `layout` shows up one frame late and costs a second restructure. When `layout` decides what shows (a width that fits, a tile that is placed), mount every candidate in `update` and toggle visibility in `layout`. Remount only when the set or order of children actually changed.
- Do not copy config fields into loose `Impl` members. Keep the `Config` and read from it.

### `sync(ctx)` for context-dependent child config

When a child's config needs the context (usually `ctx.pixelRatio` for a pixel font size) and `measure` depends on that child, put it in `Impl::sync(const Context&)` and call it first in both `measure` and `layout`. Cache it with a stale flag plus the last pixel ratio, so it does no work when nothing changed. Owners call `update` every frame, so `update` sets `stale` only when a field `sync` reads actually changed. A gated push never refreshes callbacks, so the child gets a forwarding lambda that calls the current `config.onChange` instead of a copy of it. In this example the Chip `Config` also has `value`, `fontSize` and `onChange`, and `Impl` holds a child `view` plus `stale` and `syncedRatio`:

```cpp
void Chip::update(Config config) {
    if (config != impl->config) {
        invalidate(Dirty::Layout);
    }
    impl->stale = impl->stale || config.value != impl->config.value || config.fontSize != impl->config.fontSize;
    impl->config = std::move(config);
}

void sync(const Context& ctx) {
    if (!stale && syncedRatio == ctx.pixelRatio) {
        return;
    }
    stale = false;
    syncedRatio = ctx.pixelRatio;
    view.update({
        .value = config.value,
        .fontSize = config.fontSize * ctx.pixelRatio,
        .onChange = [this](std::string value) {
            if (config.onChange) {
                config.onChange(std::move(value));
            }
        },
    });
}
```

`CodeEditor`, `Console`, `LogView` and `Markdown` follow this pattern, and `MarkdownEditor` does the same with an applied-values cache (`applyContent`). The bug it prevents: `measure` runs before `layout`, so a child configured in `layout` is measured with last frame's config (one frame of wrong size, and an empty child on the first frame).

Config that depends on the frame (rects, positions, clip) stays in `layout`.

### `measure(ctx, available)`

- Returns framebuffer pixels.
- **Never returns infinity**, even when `available` is infinite. Use `FillLength(available.x)` instead of `available.x`.
- **Never exceeds `available`** on a finite axis. Wrap natural sizes with `FitLength` or `FitExtent`, or use `ResolveLength`, which caps for you.
- When a width gets capped, measure the height again at the capped width. Wrapped content is taller when narrower. `Div`, `Table` and popups got this wrong once.
- Measure children only with `measureChild`, never by calling a child's `measure` directly.
- Measure text instead of assuming its height is the font size. A `Text` reports its own height, so use `measureChild(text, ...).y` for rows, titles and labels.
- No side effects except caches and the child config a cached `sync(ctx)` pushes. Do not change visibility, mount children or invoke callbacks in `measure`.
- If `layout` needs the same arrangement `measure` computed, avoid running it twice per frame when it is expensive. Reuse it when the inputs match.
- A custom cache keys on `layoutRevision()`, which changes whenever the component or anything below it is marked for layout. Environment changes (theme, scale, fonts) force a layout through the layout epoch and the context key, not through the revision, so also key the cache on the inputs it measures with.

### `layout(ctx)`

- Place every visible child with `layoutChild`. Containers that put several children side by side pass a per-child clip with the four-argument `layoutChild`.
- **Inputs:** `layout` reads only the config, the component's own state, `frame()`, `clip()` and the context key. A change in `ctx.mouse` or `ctx.time` never schedules a layout, so read them only in a layout that an event, a config change or `requestFrame` caused, and keep requesting frames while the result depends on time. Any state that `layout` reads and an event changes must be invalidated by that event.
- **Order:** push a child's config before `layoutChild` places it. A child updated after it was placed is laid out a frame late.
- Leaf configs (Box instances, Label instances) are rebuilt on each layout. That is fine because leaves diff.
- Do not push a heavy config on each layout when the child's `update` does real work on it (`Menu` copies its entries and updates every row). Gate it on a change, as `ChromeButton` does with its menu (stale flag, open state, bounds). Children whose `update` only stores the config are fine to update.
- Callbacks handed to children forward to `impl->config` instead of copying it, because a skipped layout never refreshes the copy (`Popup` dismiss, the node input character filter).
- An `update` that reconciles internal state against an unchanged config (active tab, tiles, derived captions) compares that state before and after and invalidates when it changed (`Dock`).
- A remount gate checks that each configured child is still mounted here (`hasChild`), not only that the configured pointers are unchanged, because a child can move to another owner and come back (`Panel`, `Chat`).
- `setVisible` in `layout` is fine when it only changes on a real change (culling, popups). `mountChildren` and `addChild` in `layout` are not.
- Never fire an owner callback every frame. Diff against the last reported value first (`NodeEditor::onViewportGridCenterChange`). Layout-reporting callbacks such as `Scroller::onLayout` run on every layout of their component instead, so they must be idempotent.
- Use `Hairline(ctx)` for one-pixel lines, and round or floor positions so edges stay crisp.
- Leaves already intersect their own clip with the one `layoutChild` gave them, so do not intersect leaf clips with `clip()` yourself. Pass the plain rect (`bounds`) as a leaf clip and use `clip()` only for hit tests, hover and culling.
- Containers whose content must stay inside their frame (scroll areas, panels, editors) call `setClipsChildren(true)` in the constructor.

### Mouse events

- **Event meanings:**
  - `Click` is the button press. Set a pressed flag when it lands inside, and act on `Release` only when pressed and still inside. Clear the flag on `Cancel` and `Leave`.
  - A double click is a `Click` with `event.clicks >= 2`.
  - A `Release` the router could not deliver arrives as `Cancel`.
  - Toggles that open popups (`Combo`, `ChromeButton`) act on the press, and so do `Div` and HUD clicks. Buttons and the other controls act on release.
- **`Move` arrives every frame** while the pointer hovers or a button is held, even without motion. Handlers must be idempotent, invalidate only when their state changes, and return false unless dragging, or siblings never clear their hover. Popup bodies (menu, dropdown and search result rows) are the exception and consume a `Move` over one of their rows.
- **Routing:** `Click` and `Scroll` events only reach children whose clip contains the point, so a component still tests its own bounds. A handler that changes its parent's children stops the rest of that parent's traversal. `Move`, `Leave` and `Release` go to every visible child, topmost first, until one returns true. `Cancel` goes to every child, hidden ones included, and never stops.
- **Positions** are framebuffer pixels in the component's local space.
- **Invalidate on state changes:** hover, press, scroll and drag state changes call `invalidate(Dirty::Layout)`. That makes the canvas lay out again in the same frame, so the change shows without a frame of lag. Callbacks from a child (a status bar toggle, a scroller offset, a drop accept) that change the owner's state invalidate the owner too.
- **Forwarding:** forward to children with `mouseEventChildren(event)`. The default `mouseEvent` already does that, so do not override it just to forward. Use `deliverChild` to route an event to one child with its translation, visibility and clip applied. The static `deliver` only translates the event, for routers that apply their own visibility and targeting.
- **Cursors:** they come from `cursorAt` (or `cursorOverChildren` for chrome checked before children). `cursorAt` must test `frame()` itself. A surface without a cursor that must still block targeting below it overrides `occludes`. During a drag, call `requestCursor` on every `Move`, because it only lasts one frame.
- **Hiding mid-press:** `setVisible(false)` sends no `Cancel`. Call `cancelMouse(child)` when hiding a child in the middle of a press. `removeChild` and `clearChildren` cancel for you.
- **Tree changes in event handlers:** a component's own `mouseEvent`, `keyEvent` or `textEvent` code may add, remove or reorder its children in response to the input it just received (raising a window, switching a tab, opening a submenu). The canvas applies those changes at the same point as changes made in `update`. Never destroy a component while the canvas dispatches, whether directly or from a callback. The canvas only logs an error and keeps dispatching, so it is never safe. Record the destruction and apply it in the next `update`.

### Hover

Hover comes only from `Move` and `Leave` events, never from the context in `layout`. Layers above, press capture and stacked nodes are handled by event routing: the root sends layers below a covering `Layer` (its `covers`) a `Move` far away, and the node editor sends `Move` only to the topmost node. A covered component simply gets no `Move` inside. A component keeps its own hovered flag (or region) in `mouseEvent`, as `Button` does, and invalidates only when it changes. Node controls share the `Pointer` helper from `components/node/pointer.hh`, which reports a change only when the set of hovered regions changes, and treats `Cancel` like `Leave`. While a tooltip is requested through `Pointer::tooltip`, it also reports pointer moves inside a hovered region, so the tooltip follows the mouse, and a resting pointer stays clean. Delayed tooltips set `delayed` on their `PopupRequest` (node controls build it with `TooltipRequest(ctx, anchor, content)`, anchored at `ctx.mouse` when known), and the popup layer waits `ctx.hoverDelay` before showing it. When several rows share one tooltip component, pass a different `subject` for each row so the wait restarts when the pointer moves to another row.

### Animation

`requestFrame(at)` asks for one more layout on the first frame whose time differs from this layout's time and is at least `at` (any later frame when `at` is omitted). Each layout drops the component's earlier request, so request again from every layout that still needs one. Ask for the next moment something changes, not for every frame: the caret asks for its next blink, a held toast for its fade start, a delayed tooltip for its delay. A settled animation stops asking. Settling must not depend on the clock advancing, because tests freeze it.

### Focus and keys

- Override `focusesOnClick` to claim focus on press. A click inside the focused component keeps focus. Otherwise the nearest ancestor of the target that claims focus gets it, and focus is released when none does.
- Use `offerFocus` for focus asked for before the component is placed (autofocus). It waits until the component is placed and never steals focus from a text editor. A text field focused this way puts the caret at the end of its text, or selects it all when asked to.
- Keys go to the focused component's `keyEvent`, bubble up through its ancestors, then go to `shortcutEvent` on every visible component, topmost first. A key shortcut in `keyEvent` returns early when `textEditorFocused()`, so typing in a field never triggers it.
- App-level bindings belong in a `Shortcuts` wrapper, where `Primary` means Ctrl or Cmd.
- Text entry wraps a `TextGrid` with a buffer, submitted and cancelled flags, and a revert on blur, as `TextInput` and `NodeTextInput` do. Reuse them instead of a new editor.
- Use `requestFocus`, `releaseFocus`, `hasFocus` and the `focusChanged` and `editsText` hooks. `requestFocus` returns false when the component did not survive the focus change, so stop handling the event then (`SurfaceImage`).
- **Never call the render window or the viewport from a component.** All input arrives through `InputFrame`, which `src/render/sakura/input_bridge.cc` samples from `Render::InputState`. Only boundary code talks to the render window: `Canvas` (present layers), `Root`, the input bridge, `runtime.cc` and the private `SurfaceView`. The frame number reaches components as `ctx.frame`.

### Children

| Call | Effect |
|---|---|
| `addChild` in the constructor | A fixed child that always exists |
| `mountChildren(list)` | Shows and orders the listed children, hides the rest but keeps them mounted with their drawables. Removing a child this way is a repaint, not a restructure. A child it hides gets `Cancel` and loses keyboard focus, so a parked control never keeps a drag, press or edit. It also resets every child's visibility on each call. |
| `setChildren(list)` | Detaches unlisted children. A pure reorder costs only `Dirty::Order`. |
| `removeChild`, `clearChildren` | Detach and cancel the pointer |

- Park optional children with `mountChildren`.
- Repeated children (rows, cells, tabs) live in a `std::vector<std::unique_ptr<T>>` that grows and never shrinks, plus a used count.
- A hidden subtree is deferred while any component in it was never placed, built or marked configured. Showing it later builds it (one restructure). Shown from `update` it appears that frame, shown from `layout` it draws one frame empty. `markConfigured()` marks only the component that calls it (leaves do it in `update`), so a subtree that must build up front needs every component in it configured.
- When adding a child, give it the visibility `layout` will choose (the active tab, a placed tile). Adding it hidden and showing it in the same frame defers its build and costs a second restructure.

### Popups

- While open, call `RequestPopup(ctx, {...})` from `layout`. The request belongs to the component laying out and stays until a later layout of that component makes no request, the component or one of its ancestors is hidden, it leaves the tree, or it is destroyed. A pruned owner is marked for layout, so it requests again once it shows. Closing therefore needs a layout: close state changes invalidate the owner (`Menu` close, `Dropdown` open and close notify their owner).
- The content is a member the requester never mounts itself, because the popup layer adopts it. The popup layer holds a lifetime token for every owner and every content, and drops a request whose owner or content is gone before touching it. Every owner keeps its own request, even for content another owner also requests. Which owner shows shared content is resolved when the layer arranges and routes events (`claim`): the first live owner still requesting it, so a child that lays out inside its parent wins. Content that loses its claim is hidden and stops receiving events in the same frame.
- The anchor is in local framebuffer pixels. `padding`, `maxWidth` and `size` are logical. `padding` and the backdrop only apply with `panel = true`. `placement` picks the side (`Below`, `BelowEnd`, `Point`, `Side`, `Tooltip`, `Center`), and `delayed` waits `ctx.hoverDelay` before showing.
- The content is laid out with the root context, so it gets no node zoom, `fontSize` or backdrop from the requester.
- Keep the open state in the owner and close it from `onDismiss`, which an outside click calls. Set `passthrough` to the anchor rect for toggle anchors. Use `interactive = false` for tooltips.
- `Menu` and `Popup` measure to zero but still need `layoutChild` so they can request.

### Drawable leaves

- **Style vs geometry:** `Box` style (`cornerRadius`, `borderWidth`, `borderColor`, `softness`, `strokeFringe`, `topLit`) applies to the whole Box. Rect, color, `corners` and `visible` are per instance. Batch rects that share a style into one Box with many instances, and use one Box per style. `topLit` needs `strokeFringe` and a border width.
- **Painter:** `Box`, `Label`, `Polyline` and `Curves` own no GPU objects. Each canvas has one `Painter` (`detail/painter.hh`) with shared buffers per kind (shapes, glyphs per font, meshes, curves). A leaf holds a `Painter::Slot`, writes its data into the range it leases, and emits one draw step. The canvas flushes every buffer once per frame and hands the surface the steps in child order. Never give a leaf its own render component, buffer or program.
- **Capacity:**
  - Capacity is only a draw limit now. It no longer sizes a GPU buffer, and changing it is a repaint, never a rebuild.
  - `Box` and `Label` capacity 0 grows to the highest instance count seen and never shrinks.
  - Instances past the capacity are dropped silently.
  - For variable counts, pass a viewport-derived capacity and stop pushing at it. Capacity must never depend on which content happens to be visible.
- **Label style:** `fontName`, `sharpness`, `weight` and `maxCharacters` are plain config, and changing them is a repaint. Strings longer than `maxCharacters` are cut, so pick it up front.
- **Scrolling cost:** `Label` and `Polyline` keep their translation in a per-leaf slot, so a scroll rewrites a few floats. `Box` and `Curves` bake the offset into their instances and rewrite them on a scroll or pan.
- **Label rects:** a Label draws even in an empty rect, so set `visible = !rect.empty()`.
- **Polyline and Curves:** `capacity` is a vertex or curve limit (defaults 4096 and 1024). Curves draw at most `Painter::CurveSegments` segments each. Set their `fringe` to `Fringe(ctx)`, the real screen density.
- **Lines:** rounded outlines use `borderWidth = Px(ctx, 1.0f)` with `strokeFringe`, and straight separators use `Hairline(ctx)`.
- **Opaque surfaces:** a component that paints an opaque surface lays its children out with a copied context whose `backdropColorKey` (and `backdropTopColorKey`) is set. Square-cornered content inside a rounded container draws `UpdateCornerMask` (`detail/corner_mask.hh`) as its last child. It masks `kFrameRounding` corners only, so other radii use `Polyline::CornerMasks` directly.
- **Visibility:** `setVisible` on a built subtree is a paint change and is cheap. Toggle visibility to park content rather than remounting it.
- **Writing a new leaf:** it calls `markConfigured` in `update` and invalidates `Paint` when its config changes. `build` returns `ctx.attach(*this, drawable)`, `paint` applies `translation()` and `inheritedClip()`, and it implements `conceal`. Its drawable draws through the `Painter`: `attach` calls `join(context)` and `painter->demand(...)` with what it needs, `upload` reserves its `Slot` and writes the leased range (a failed reserve draws nothing that frame and the canvas grows the painter before the next one), `steps` emits its draw range and scissor, and `abandon` resets the slot. Add a new `Painter::Kind` and shader only when no existing kind can draw it. A leaf that needs its own texture follows `Image` and keeps its own program.
- **Live textures:** per-frame presentation work goes in `wentOnscreen(frame)`, which the canvas calls every frame on visible components, and `wentOffscreen(frame)`, its counterpart for hidden ones. Neither is layout, so a visible plot costs its ancestors nothing. `SurfaceImage` sends its presentation hint there and invalidates only when its texture size or settle state changes, or when it shows again after frames offscreen. A parent never repeats a hint its child already sends. Never sample a fast-changing module texture inside the canvas. Live content uses `Image` with `live = true` underlays.
- **Draw order:** there is no depth test. Draw order is child order.

### Text

- **Which component:** use `Text` for a single styled string, `Label` for batched or clipped strings (rows, previews, hints, node text), and `TextGrid` (through `TextView`, `TextEditor` or `TextMarkdown`) for editable or scrolling text.
- **Fonts:**
  - `Text::Font::Body` is `default_mono`. H1, H2 and Bold use `default_mono_bold` at the same size, so pass a larger `scale` for headings.
  - Registered fonts are listed in `src/instance.cc`. An unknown font name silently falls back to mono.
- **Tones and colors:** tones map to the text color keys, and `colorKey` overrides the tone.
- **Icons:** a Label has one font, so icons need their own Label with `Typography::IconFont`. `Text` splits icon code points automatically.
- **Label alignment** is `{x, y}`, each 0 for start, 1 for center and 2 for end.
- **Measuring raw strings:** use `TextMetrics`, and call `setWindow(ctx.render)` first in both `measure` and `layout`. It measures 0 without a window. Use its `ellipsize` instead of a local truncation.
- **Glyph advances** are rounded to whole pixels, so text widths never scale exactly with the pixel ratio.

### Context

| Field | Use |
|---|---|
| `pixelRatio` | Through `Px` |
| `render` | The window, for `TextMetrics::setWindow`, `Fringe` and surface scaling |
| `framebufferSize` | The canvas size in pixels, for viewport-derived capacities |
| `time`, `deltaTime`, `hoverDelay` | Animation together with `requestFrame`, and the tooltip delay |
| `frame` | The frame number, for presentation hints and frame-gap checks |
| `mouse` | Anchoring popups at the cursor and drag previews, in layouts an event triggered |
| `windowFocused` | Whether the window has focus. A change forces a full layout |
| `translated(offset)` | Laying out a panned subtree, see translated layers below |
| `backdropColorKey`, `backdropTopColorKey` | The surface color under the children, set on a copied context |
| `fontSize` | Node controls only, set by the editor (`NodeFontOf`) |
| `popups`, `dockDrag` | Exist only under `Root` layers |
| `input` | Null inside the tree. Components receive events instead. |
| `underlays` | Build-time only, set by the canvas |

Measure and layout must get the same derived context, so a container that changes the context does it for both.

To pan a subtree, lay it out with `ctx.translated(offset)` and keep child frames local. The clip moves with the pan, so panned children still lay out again.

### Colors and disabled state

- **Colors:** styled components use palette keys only, never raw colors, and basic leaves receive the resolved colors. The exceptions are fully transparent fills and content whose color is fixed by its meaning, such as the black and white modules of a QR code. A new key goes into both themes in `src/render/sakura/themes.cc`. A missing key silently resolves to a default color, so a typo shows no error. `DistinctPalette()` reads the themes, so tests see new keys automatically.
- **Theme keys:** reuse an existing key whenever its meaning fits, such as `accent_color` for a filled or selected state. Add a key to `src/render/sakura/themes.cc` only for a new meaning, in both themes, and never as a copy of an existing color.
- **Disabled components:**
  - reset hover and press in `update`
  - return false from `mouseEvent` and no cursor from `cursorAt`
  - close any owned dropdown
  - fade every leaf color with `WithAlpha(color, kDisabledAlpha)`

### Scrolling

- `Scroller` is controlled. The owner keeps `scrollY`, `onScrollY` stores it and invalidates Layout, and the owner sends it back every `update`. `Scroller` adopts a configured offset whenever it differs from its own, so sending the same value again resets a wheel scroll, and it clamps the offset in `layout` against the current viewport.
- Lay out the `Scroller` before the content, because its `onLayout` fires inside its own layout.
- `trackInset` moves the scrollbar track in from its edge (`x`) and pulls both ends inward (`y`), for content inside rounded corners. Text grids expose it as `scrollbarInset`, `ScrollArea` takes it as a logical `scrollbarInset`, and `Markdown` takes it in logical units together with `padding` and `scrollbar`.
- Place the content at `contentRect.y - scrollY` inside a clipping child, and draw only the visible rows.
- Forward events to children before the scroller.

### Node family

- **Units:** `NodeFontOf` and `NodeFrameHeight` return logical units and must be wrapped in `Px`. Node controls never use `FrameHeightPx` or the `kFramePadding` constants. Node padding is `kNodeFramePadX` by `kNodeFramePadY` (6 by 3), not 12 by 5.
- **Hover:** node controls track hover with `Pointer` in `mouseEvent` and read `pointer.inside(rect)` in `layout`. Clear `pointer.following` at the start of `layout` and request tooltips with `pointer.tooltip(ctx, anchor, content)`. Track regions only when they change the look or a tooltip exists, or plain mouse moves cause layouts.
- **Lazy tooltips:** a tooltip callback can return null while its content is still being prepared. The owner then calls `requestFrame()` and asks again on the next frame, because nothing else would lay it out again.
- **Editor caches:** `NodeFrame::measureLayout` is cached on `layoutRevision()`, the zoom ratio, the origin and the content size.
- **Snapping:** Box rects go through `Snap`.
- **Zoom:** inside the editor, `ctx.pixelRatio` already includes the zoom (see Coordinate spaces).

### Units

- **Styled config is logical.** Convert with `Px(ctx, logical)`. Every logical length a styled component hands a basic component goes through `Px` exactly once. Measured sizes, `frame()`, `clip()` and other pixel geometry pass as they are.
- **Basic config is framebuffer pixels.** Owners pass `Px(ctx, ...)` values, including scrollbar metrics: pass `.wheelStep = Px(ctx, kWheelStep)`, `.thickness = Px(ctx, kScrollbarThickness)`, `.margin = Px(ctx, kScrollbarMargin)` to `Scroller` instead of relying on its unscaled defaults.
- **Read the pixel ratio from the context**, never from a config field.
- **Persistent user state is logical.** A resized column, a dragged size or a stored height is saved in logical units and converted with `Px` when used, so it survives a pixel ratio change (`Table` column widths).
- **No raw pixel constants in styled components.** A constant like `kResizeGrab = 4` is logical and scaled at use, and a separator advance is `Hairline(ctx)`, not `1.0f`. The one exception is a radius that only saturates a shape into a circle (`BackgroundLayer` particles), where any value larger than the shape works.
- Viewport-relative limits use `LogicalViewportHeight(ctx)`.

#### Coordinate spaces

Three spaces exist, and components should only ever touch the first two:

| Space | What it is | Where it appears |
|---|---|---|
| **Logical** | Design units, what styled `Config` fields use | Component configs |
| **Framebuffer pixels** | Logical times `ctx.pixelRatio` | `frame()`, `clip()`, `measure` results, basic configs, events |
| **Display points** | Window display coordinates, logical times `ScalingFactor(ctx)` | Only at the window boundary: `Canvas`, the private `SurfaceView`, `Scale`, `DisplayMetrics::Snap`, `DisplayMetrics::LogicalSize`, `DisplayMetrics::FramebufferToDisplay` |

- `ctx.pixelRatio` is the UI scale setting (`ScalingFactor`) times the screen density (`FramebufferScale`). Use it through `Px`, never rebuild it from the two factors.
- **Inside the node editor, `ctx.pixelRatio` also includes the editor zoom.** That is what you want for node content. When something needs the real screen density there (antialiasing fringes, live surface sizes), compute it from `ScalingFactor(ctx) * FramebufferScale(ctx)` as `SurfaceImage` does, or use `Fringe(ctx)` for line antialiasing.
- Live module surfaces size their render targets with `ResolveSurfaceResize(ctx, logicalSize)`, which reports logical size, framebuffer size and scale together.
- Never convert a component length with `Scale` or `ScalingFactor`. Those are display-space tools for code that maps the root region onto the window, such as `Root::render` and `Canvas`.

### Shared helpers

Use these instead of writing local copies. Grep `src/render/sakura/metrics.hh`, `detail/helpers.hh` and `src/tools/text.hh` before adding any helper or constant.

| Helper | Use |
|---|---|
| `Px(ctx, logical)` | Logical to framebuffer pixels |
| `Hairline(ctx)` | One logical pixel line thickness, rounded to whole framebuffer pixels |
| `FrameHeightPx(ctx)` | Height of a standard control frame |
| `NodeFontOf(ctx)`, `NodeFrameHeight(ctx)` | Node control font size and frame height, in logical units |
| `FillLength`, `FitLength`, `FitExtent`, `ResolveLength` | The measure and size rules |
| `WithAlpha(color, alpha)` | Fading a color for disabled or animated state |
| `BlendOver(base, over)`, `RimColor(fill)` | Compositing a translucent color over an opaque one, and the tonal rim derived from a card fill |
| `WavePoints(left, center, width, period, amplitude, from, to)`, `WaveRowCapacity(ctx, period)` | Polyline points for a decorative wave culled to the visible x range, and the viewport-derived vertex budget for one wave row |
| `Fringe(ctx)` | Polyline antialiasing width at the real screen density |
| `Card` (`components/card.hh`) | The elevated card drawn under content: shadow, fill, border and a rim on the outer outline, with an opacity, split into base and frame layers around content |
| `SelectedOption`, `OptionSelected` (`detail/options.hh`) | Selection and callback forwarding for option lists such as combos |
| `LogicalViewportHeight(ctx)` | Window height in logical units |
| `kFramePaddingX`/`Y`, `kCellPaddingX`/`Y`, `kFrameRounding`, `kPanelRounding` (equal to `Dock::TileRounding`), `kPopupRounding`, `kWindowPadding`, `kItemSpacing`, `kDisabledAlpha`, `kShadowSoftness`, `kShadowDrop`, `kScrollbarThickness`, `kScrollbarMargin`, `kWheelStep`, `kNodeFont`, `kNodeFramePadX`/`Y`, `kNodeUnitInset` | Shared style constants |
| `Intersect`, `Inset`, `Inflate`, `Overlaps`, `Snap`, `RectToScissor` | Rect math |
| `DisplayMetrics` (`metrics.hh`) | Window-free display math on a `Render::WindowMetrics`: root region and clip, canvas framebuffer, logical size, snapping. The context functions wrap it. |
| `Jetstream::Text::JoinLines`, `SplitLines`, `TrimBlank`, `IsBlank` | Joining and splitting lines, trimming and blank checks |
| `Typography::FontSize`, `ChromeScale`, `ConsoleScale`, `CodeLineHeight`, `BodyLineHeight`, `TextPaddingRatio`, font names | Typography |

A constant only one component uses stays in that file's anonymous namespace with a `k` prefix. A constant two files need moves to `metrics.hh`.

### Style

- **No comments.** No explanatory or inline comments. Keep the namespace-closing and include-guard comments. Match the comment-free house style and explain decisions in the review or chat instead.
- **Naming:** PascalCase types and public static constants (`Stack::Spacing`), camelCase methods and fields, `k`-prefixed constants in anonymous namespaces.
- **Types:** use the project's (`F32`, `U64`, `Extent2D<F32>`, `Rect`, `ColorRGBA<F32>`), and `std::numeric_limits<F32>::infinity()` for unbounded measures.
- **Include order:** the component's own header, then other public Sakura headers, then other `jetstream` headers, then private `"../..."` headers, then the standard library.
- **Structure:** nested types in an ownership chain. Do not put loose free functions or helper structs in public headers, and do not add thin adapter or wrapper classes. A component that would just wrap another one with `component()` should be the component itself.
- **Visual parity:** when porting from ImGui, keep the look extremely similar (same metrics, paddings, colors and rounding) while staying inside the retained contract (SDF text, retained drawables, popups as retained layers). Do not add background blur.

## Tests

Every new or changed component ships with tests in the same change, under `tests/core/sakura/`. A component without tests is not done.

### Harness

Shared helpers live in `component_harness.hh` (namespace `SakuraTest`), `scene.hh`, `harness.hh`, `fonts.hh` and `typist.hh`:

| Helper | Use |
|---|---|
| `Probe(desired)` | A child with a fixed size. Records `laidFrame`, `laidClip`, `laidInherited`, `measures`, `layouts` and `events` (`count(type)`). Set `consume = false` when events must reach a parent. Change the size with `resize`, never by assigning `desired`. |
| `Flow(naturalWidth, lineHeight)` | A child whose height grows as its width shrinks. Use it for anything that caps widths. |
| `Host(component)` | Places one component. `measureOf`, `place` (which also advances requested frames and settles focus), `send`, `click`. |
| `LayerHost`, `LayerSlot` | Hosts layers, popups and anything that calls `RequestPopup`. `LayerSlot` holds one child (`hold`), sets popup requests (`request`), marks itself for layout (`relayout`) and runs an `onLayout` hook. |
| `Scene(size)` | A `MonoFontWindow` with a ready `ctx`. `context()` returns a copy with `DistinctPalette()`. Pass a size or a `Rect` for other screens. |
| `Frames(root, bounds, ctx)` | Mirrors the canvas cycle with one layout pass and no input dispatch, so send events yourself. Each `run` advances `ctx.frame` (and `ctx.time` by `timeStep`, never `ctx.deltaTime`), fires requested frames, lays out and paints. `settle(update, limit = 8)` (needs a clean frame after the first), `run(update)` returning `FrameStats` (`rebuilt`, `restructured`, `repainted`, `laidOut`, `clean()`), and the `rebuilds`, `restructures`, `repaints`, `layouts` counters. With `verify` on, every frame that ends with nothing dirty is followed by a forced full layout that must change nothing. Its default, `LiveVerification()`, makes Catch run each test twice, with and without that check. |
| `Frames(root, reference, bounds, ctx)` | Reference mode. `reference` is a second, identical component that receives the same updates and events. It is laid out fully every frame (`Access::invalidateSubtree`), the live tree never gets a forced layout, and their `Drawn()` snapshots (visible leaf configs, translations and inherited clips) must match. Use it for behavior tests, where a missing invalidation must show up as a wrong action or a different picture. |
| `RepaintOnly(stats)`, `Unpainted(stats)`, `Kept(stats)` | Repainted without a rebuild or restructure. Neither repainted, rebuilt nor restructured, whether or not a layout ran. Neither rebuilt nor restructured. |
| `DirtyFrames(frames, update)`, `Retains`, `QuietMoves` | Count dirty frames under identical updates, require none, or require mouse moves to stay clean. |
| `CheckHoverRepaintsOnce`, `CheckLeaveRepaintsOnce` | Hover enter and leave each repaint exactly once, then settle. |
| `Hover`, `Press`, `Release` | Mouse events on a `LayerHost` that also set `frames.ctx.mouse`, which dock drop targets and popup anchoring read. Use them instead of `send` for layers and popups. |
| `DistinctPalette()` | A palette with a distinct color for every theme key. Assign it to `ctx.palette` so color-key changes are visible to the leaf diff. |
| `MakeContext(size)`, `kInfinite`, `kScreen` | A context at pixel ratio 1, and common bounds. |
| `Mouse`, `Wheel`, `Tap`, `Type`, `ClickFocus`, `FocusOwner`, `Peek` | Events, key input, focus and frame or clip inspection. |
| `Find<T>(root)`, `Direct<T>(root)` | Visible components of a type anywhere in a subtree, or among direct children. |
| `Leaf`, `Row`, `Column`, `MakePane` | Dock tile builders. |
| `Place(child, target)` | Places one child at a fixed rect, with `place` and `send` for layout and events. Move it with `move`. Its `place` does not advance requested frames. |
| `Access::invalidate`, `Access::invalidateLayout`, `Access::advance` | Mark one component for layout, force a full layout, or fire requested frames up to a time. `Frames::run` and `Host::place` advance on their own. |
| `FakeWindow`, `FontWindow`, `MonoFontWindow` | Render windows. `FakeWindow` is a `RenderTest::Window` with a fake viewport, platform, clipboard and input queue. |
| `InputDriver` | Feeds `Render::InputQueue` events through `InputState`, the input bridge and the router across frames until no input is pending. |
| `Typist` | Types into a focused input through a real frame loop. |

Some fixtures are **file-local**, in an anonymous namespace:

- `retention_shell.cc`: `ShellContext`, the dock fixtures and `GraphNodes`.
- `node_editor.cc`: the `Graph` fixture (`step`, `press`, `move`, `release`, `drag`, `click`, `copy`) and `CheckPoint`, `CheckGeometry`.

When a new file needs a file-local helper, move it into `component_harness.hh` instead of copying it. Never define a local `Scene`, `Find` or palette.

Things the harness does not do for you:

- **Palette:** `MakeContext()` and `Scene::ctx` have an empty palette, so every color key resolves to the same fallback and a color-key change is invisible to the leaf diff. A retention test that changes colors uses `scene.context()` or sets `ctx.palette = DistinctPalette()`.
- **Fonts:** without a render window, `TextGrid` and `TextMarkdown` measure with deterministic fallback metrics, which is fine for layout math and goldens. `Text` and anything using `TextMetrics` measure 0 width without a window, so use a `Scene` whenever text width matters.
- **Environment:** `Frames` forces a full layout only when the palette changes. The canvas also does it for the render window, framebuffer size, scale and window focus, so a test that changes those calls `Access::invalidateLayout`.
- **Presentation hints:** tests that check live texture hints read the frame from `frames.ctx.frame` after a `run`, never from the render window's frame index directly.
- **Mutating state behind the component's back:** a test that changes a fixture field (a slot rect, a drag flag) must invalidate it (`Access::invalidate`, `move`, `resize`, `request`) or send the event that would, because nothing lays out on its own anymore. Hover is driven by sending `Move` events, not by setting `ctx.mouse`.
- **Counting callbacks:** the verification layout calls layout callbacks again. A test that counts them sets `frames.verify = false`.

### What to cover

| Case | What to assert |
|---|---|
| **Sizing** | Add the component to the sweep in `sizing.cc` (finite, never past `available`, under five space limits), and test `0`, a fixed value and `Fill` for every size field, single-axis fields included. |
| **Ordering** | The first `measure`, before any `place`, already returns the right size. |
| **Retention** | The cases in [Retention tests](#retention-tests). |
| **Interaction** | Clicks, hover, keys and focus. `Cancel` during a held press or drag, and release outside for actions that fire on release. |
| **Pixel ratio 2** | Copy the context, set `ctx.pixelRatio = 2.0f`, and check that every logical length scales (padding, margins, lines, wheel steps, stored sizes). |

Not every case applies to every kind of component:

| Kind | Examples | Applies | Does not apply |
|---|---|---|---|
| Basic drawable | `Box`, `Label`, `Polyline`, `Curves`, `Image` | Settles, repaint only for every field (clip, origin, translation, scale, capacity, font), visibility, resource for `Image` only | Sizing, ordering, hover, interaction, pixel ratio (owners pre-scale) |
| Basic text | `TextGrid`, `TextView`, `TextEditor`, `TextMarkdown` | Sizing, ordering, settles, repaint only, caret and clock, keys, focus, drag, wheel, viewport capacity | Hover once. Test `fontSize` scaling instead of pixel ratio |
| Styled control | `Button`, `Toggle`, `Combo`, pills | Everything | Structure, except for optional children (`PillField` mounts its editor on the first edit) |
| Passive container | `Panel`, `Stack`, `Grid`, `Overlay` | Sizing, ordering, settles, repaint only, visibility, structure, pixel ratio | Hover and quiet moves only where there is hover state |
| Layer or popup | `ModalLayer`, `FloatingLayer`, `Popup`, `Menu`, `Dock` | Settles, hover, reopening built content never rebuilds or restructures (first content restructures once), structure, interaction, pixel ratio | Sizing sweep and ordering (they fill `available` or measure to zero) |
| Animated | toasts, caret, background particles, drop previews | Repaints only while animating, stays clean while the clock is frozen or the animation holds, then settles (advance `frames.ctx.time`, or set `timeStep`, and set `ctx.deltaTime` for animations that integrate it) | |
| Node control | node inputs, fields, `NodeEditor` | Sweep, ordering, settles, repaint only, interaction, pixel ratio. Editor zoom is a ratio change plus anchor checks | Natural width (they fill the node). Hover once on the editor, use settle after hover |
| Not a component | `Dropdown` (a popup helper), `Canvas`, `Root` | Tested through their owners and `LayerSlot`, `Frames` stands in for the canvas | The per-component cases |

### Retention tests

Retention tests prove the idle contract. They run the component through `Frames`, which builds, lays out and paints like the canvas and counts layouts, rebuilds, restructures and repaints. The `update` lambda runs before every frame, exactly like the compositor re-sending configs each poll. In `retention.cc`:

```cpp
TEST_CASE("Chips settle and repaint when their label changes", "[core][sakura][retention]") {
    Scene scene;
    Sakura::Chip chip;
    Place place(chip, {10.0f, 10.0f, 120.0f, 30.0f});
    Frames frames(place, kScreen, scene.context());
    std::string label = "Live";
    const auto update = [&] {
        chip.update({.str = label});
    };
    REQUIRE(frames.settle(update));
    CHECK(Retains(frames, update));
    CHECK(QuietMoves(frames, update, {{20.0f, 20.0f}, {30.0f, 20.0f}}, [&](const MouseEvent& e) {
        return place.send(e);
    }));

    label = "Offline";
    CHECK(RepaintOnly(frames.run(update)));
    CHECK(Retains(frames, update));
    CHECK(frames.restructures == 0);
}
```

Layers, popups, the dock and the node editor do the same through a `LayerHost`, with `DirtyFrames(frames, update) == 0` and `Hover`, `Press`, `Release`.

The cases, wherever they apply:

- **Settles:** `frames.settle(update)` reaches a clean frame, and the tree stays clean for several frames under identical updates (`Retains` or `DirtyFrames == 0`). Clean means no layout either. This catches unconditional invalidation, configs that change every frame (vector contents rebuilt differently, NaN, time), children left dirty that the parent never places again, and animations that ask for every frame.
- **Stale layouts:** the verification layout fails a test whose skipped layouts left something different on screen. That is a missing invalidation in the component. Live verification runs on the tree it checks, so it refreshes callbacks, caches and popup requests and can hide a missing invalidation. A test that asserts actions, typed text or a callback swapped on a settled tree uses reference mode or `verify = false`.
- **Quiet moves:** mouse moves that change no state cause no work (`QuietMoves`).
- **Repaint only:** every visual config change (text, color key, value, selection) is `RepaintOnly`, and the tree settles again right after. A config change with no visible effect is `Unpainted`. Only a real resource change, such as an `Image` texture, may rebuild and gets a resource test instead.
- **Hover and press:** each transition repaints exactly once and then settles (`CheckHoverRepaintsOnce`, `CheckLeaveRepaintsOnce`). Those helpers only cover leaving from a hover state, so test `Cancel` during a press separately.
- **Visibility:** hiding and showing children is a repaint, not a rebuild. For the node editor, pan a node out of view and back.
- **Structure:** adding a brand-new child restructures exactly once and then settles. Assert `restructured` or the `restructures` count explicitly, not only that nothing rebuilt. Removing a child through `mountChildren` parks it, so removal and re-adding are repaints. Assert that instead of a restructure.
- **Resources:** a rebuild happens only for an `Image` texture change. `Box`, `Label`, `Polyline` and `Curves` never rebuild, whatever changes. **`Frames` cannot see what a drawable uploads**: it stubs `ctx.attach`, so drawables never attach. Test attached behavior with the device `Rig` in `geometry.cc`, which gives the context a real `Painter`. Check that a change leaves `Access::resourceDirty` false and the program count unchanged, and read what was written through `rig.step()`, `MeshView`, `StrokeView` and `InstanceFloats`. The rig skips when no Vulkan or WebGPU device is available.

A component that fails a retention test does extra work on idle frames (layout, paint, structure or resource) or leaves stale output, so treat the failure as a bug in the component, never in the test.

### Naming and running

- **Test names:** plain sentences describing the behavior (`"Tables measure rows at their capped width"`).
- **Tags:** start with `[core][sakura][<area>]`, with hyphenated areas (`[text-grid]`, `[node-editor]`) and sub-tags where they help (`[retention]`, `[cursor]`, `[columns]`). A file may keep its tags in one `kTags` constant.
- **File placement:** behavior tests go in the family file. Retention tests go in `retention.cc`, in `retention_shell.cc`, or in the family file with a `[retention]` sub-tag.
- **Size literals:** write `Sakura::Fill`, not `-1.0f`.

Build and verify:

```
ninja -C build
./build/tests/core/jetstream-core-sakura-tests "[<area>]"
meson test -C build --suite core
```

What not to run, and when not to commit, is in the `conventions` skill.

## Mistakes already made

Each of these existed in the tree and was removed. Do not reintroduce them.

| Do not | Do |
|---|---|
| `bool update` returning "changed" that nobody reads | `void update` |
| Push a child's config in `layout` and measure it in `measure` | Push it in `update` or a cached `sync(ctx)` |
| Return `available.x` from `measure` | `FillLength(available.x)` |
| Ignore `available` when returning a natural size | `FitExtent(natural, available)` |
| Cap a width and keep the height measured at the old width | Measure again at the capped width |
| Height from `Px(ctx, Typography::FontSize)` for text | `measureChild(text, ...).y` |
| `autoHeight`, `autoWidth`, `fill` booleans, `-1` default sentinels, `std::optional` sizes | `0` natural, `> 0` fixed, `Sakura::Fill` |
| Width `0` meaning fill | `Sakura::Fill`, and `0` means natural |
| A `pixelRatio` config field | `ctx.pixelRatio` |
| Raw pixel constants (`4.0f`, `1.0f`) in a styled component | Logical constants through `Px`, lines through `Hairline` |
| Storing dragged sizes in pixels | Store logical and scale at use |
| A local `Px`, `kFramePaddingX`, `Inset`, `JoinLines`, rounding or shadow constant | The shared helper |
| A `...View` wrapper exposing `component()` next to a config-only struct | One component that derives from `Component` |
| Two components that differ only by a background (`Markdown` and `MarkdownView`) | One component with an option |
| Calling a child's `measure` directly | `measureChild` |
| `mountChildren` or `addChild` inside `layout` | Mount every candidate in `update`, toggle visibility in `layout` |
| Adding a child hidden and showing it the same frame | Give it its real visibility when adding it |
| Marking `sync` stale on every `update` | Stale only when a field `sync` reads changed |
| Stepping an animation once per `layout` call | Animate from `ctx.time` or `ctx.deltaTime` |
| Hover read from the mouse in `layout` | `Move` and `Leave` events, `Pointer` for regions |
| Invalidating on every `Move` | Invalidate only when the hovered state changes |
| Requesting a frame on every layout of an animation that holds | `requestFrame(at)` for the next change |
| State changed in an event or child callback without `invalidate(Dirty::Layout)` | Invalidate the component that lays it out |
| Mutating `impl->config` outside `update` without invalidating | Invalidate, as `Menu` close does |
| `std::function` in a `Config` | `Callback` |
| Destroying components while the canvas dispatches an event | Record the destruction and apply it in the next `update` |
| Raw colors | Palette keys present in every theme |
| A `setChild` or `setContent` setter next to `update` | The child as a `Config` field |
| Copying a menu or grid config with fresh lambdas every frame | Gate the update on what it depends on |
| Owner callbacks fired every layout | Diff against the last reported value |
| An unconditional `invalidate` in `update` | Compare the config first |
| Render window or viewport calls in a component | `InputFrame` and the input bridge |

## Checklist

- [ ] Header in `components/`, source in `src/render/sakura/components/`, listed in meson and `base.hh`, with a guard that follows the path.
- [ ] `struct X : public Component` with a nested `Config` (`operator==`, `Callback` fields), a `void update` that compares and invalidates, and state in `Impl`.
- [ ] Units are logical (styled) or pixels (basic), and the rounding field is named to match.
- [ ] Sizes follow `0`/fixed/`Fill`, resolved with `ResolveLength`.
- [ ] `measure` is finite, capped, side-effect free, and correct before the first `layout`.
- [ ] No tree changes in `layout`, and no ungated heavy pushes or callbacks.
- [ ] Shared helpers reused, and no comments.
- [ ] Sizing, ordering, retention, interaction and pixel-ratio tests pass.
