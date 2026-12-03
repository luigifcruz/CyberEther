---
name: compositor
description: Add or change UI in CyberEther's default compositor (src/compositor/default) - the model (state and Mail messages), actions (handle(Mail) that mutate state), presenters (build() a view Config from state, emitting Mail from callbacks), views (Sakura trees configured by a Config), and support helpers. Covers the data flow, file pairs and names, what each layer may touch, mail registration, and tests. Load for any compositor screen, panel, setting or user action.
---

# Compositor

The default compositor is a one-way loop:

```
state ──> presenter.build() ──> View::Config ──> view.update() ──> Sakura tree
  ^                                                    │
  └── action.handle(Mail) <── enqueueMail(Mail) <── callback (onClick, onChange)
```

- **Model** holds the state and the message types. It has no logic beyond the data.
- **Presenters** read state and build a view's `Config`. They are `const`, so they never mutate anything. They may query core read-only (`Registry::ListAvailableBenchmarks`, as `presenters/modal/benchmark.cc` does) and format the answer, but the decision itself comes from core.
- **Views** own the Sakura components and only know their `Config`. They never touch state, core or mail.
- **Actions** are the only code that changes state or calls core with side effects, and they do it in response to `Mail`.
- **Support** holds non-UI helpers that more than one layer uses (docs index, terminal, history).

## Where it lives

| What | Path |
|---|---|
| State (`DefaultCompositorState` with one nested `<Area>State` per area) | `src/compositor/default/model/state.hh` |
| Messages (`Mail<Verb><Noun>` structs and the `Mail` variant list) | `src/compositor/default/model/messages.hh` |
| Callbacks given to presenters (`enqueueMail`, `notify`) | `src/compositor/default/model/callbacks.hh` |
| Actions | `src/compositor/default/actions/<area>.{hh,cc}`, member of `DefaultActions` in `actions/base.hh`, listed in `Over<...>` in `actions/base.cc` |
| Presenters | `src/compositor/default/presenters/<area>.{hh,cc}` (subfolders for `flowgraph/`, `settings/`, `modal/`, ...), with `PresenterContext` in `presenters/context.hh` |
| Views | `src/compositor/default/views/<area>.{hh,cc}`, same subfolders as presenters, shared pieces in `views/components/` |
| Support | `src/compositor/default/support/<topic>.{hh,cc}` |
| meson | `meson.build` in each folder |
| Tests | `tests/core/compositor/` |

## Shape

### Message (model)

```cpp
struct MailSetMapsHighResolution {
    bool value = true;
};

struct MailClearMapsCache {};
```

Add the type to the `Mail` variant list in `messages.hh`. `DefaultActions::Dispatch` checks at compile time that exactly one action handles it.

### Action

```cpp
struct MapsActions {
    DefaultCompositorState& state;
    DefaultCompositorCallbacks& callbacks;

    MapsActions(DefaultCompositorState& state,
                DefaultCompositorCallbacks& callbacks);
    Result handle(const MailSetMapsHighResolution& msg);
    Result handle(const MailClearMapsCache&);
    void reconcile();
};
```

```cpp
Result MapsActions::handle(const MailSetMapsHighResolution& msg) {
    state.maps.highResolution = msg.value;
    Tiles::SetEnabled(msg.value);

    JST_CHECK(PersistSettings([&](Settings& settings) {
        settings.maps.highResolution = msg.value;
    }));

    return Result::SUCCESS;
}
```

Long work runs in a `std::future` kept in state, and `reconcile()` picks it up on a later poll. Actions never block the UI thread.

### Presenter

```cpp
struct MapsSettingsPresenter {
    const PresenterContext& context;

    explicit MapsSettingsPresenter(const PresenterContext& context);
    MapsSettingsView::Config build() const;
};
```

```cpp
MapsSettingsView::Config MapsSettingsPresenter::build() const {
    const auto enqueue = context.callbacks.enqueueMail;
    const auto& maps = context.state.maps;

    return MapsSettingsView::Config{
        .highResolution = maps.highResolution,
        .clearing = maps.clearing,
        .onHighResolutionChange = [enqueue](bool value) {
            enqueue(MailSetMapsHighResolution{.value = value});
        },
        .onClearCache = [enqueue]() {
            enqueue(MailClearMapsCache{});
        },
    };
}
```

### View

```cpp
struct MapsSettingsView {
    struct Config {
        bool highResolution = true;
        bool clearing = false;
        Sakura::Callback<void(bool)> onHighResolutionChange;
        Sakura::Callback<void()> onClearCache;
    };

    void update(Config config);
    Sakura::Component& content();

 private:
    Config config;
    Sakura::Toggle highResolution;
    Sakura::Button clearCache;
};
```

The view's layout constants are `static constexpr` PascalCase members (`DocsView::ArticleWidth`, `DocsView::PaneId`), built from `Sakura::Spacing` and `Typography` where they apply.

## Names

| Thing | Form | Example |
|---|---|---|
| Area state | `DefaultCompositorState::<Area>State`, member `state.<area>` | `MapsState`, `state.maps` |
| Message | `Mail<Verb><Noun>` with a `value` field for a single payload | `MailSetMapsRendering` |
| Action | `<Area>Actions`, member `DefaultActions::<area>` | `MapsActions`, `maps` |
| Presenter | `<Area>Presenter` (`<Area>SettingsPresenter` under `settings/`) | `TerminalPresenter`, `MapsSettingsPresenter` |
| View | `<Area>View` (`<Area>SettingsView` under `settings/`) | `DocsView`, `MapsSettingsView` |
| View constants | PascalCase `static constexpr` | `ArticleWidth`, `SearchShortcut` |
| Callback fields | `on<Event>` | `onClearCache`, `onNavigate` |
| Handler parameter | `msg`, or unnamed when unused | `handle(const MailClearMapsCache&)` |
| Guards | `JETSTREAM_COMPOSITOR_IMPL_DEFAULT_<FOLDER>_<NAME>_HH` | `JETSTREAM_COMPOSITOR_IMPL_DEFAULT_PRESENTERS_SETTINGS_MAPS_HH` |

The file name and the area match across all four folders: `actions/maps.cc`, `presenters/settings/maps.cc`, `views/settings/maps.cc`.

Includes follow this order:
1. local `"..."`;
2. `"jetstream/..."`;
3. standard library.

## Rules

- **One-way data flow.** A view never reads state, and a presenter never mutates. Only an action calls core to change something (`Flowgraph`, `Instance`) for a user action. Presenters may only make read-only queries, and they never re-filter or re-order what core returns.
- **Views take only `Config`.** All data arrives in `update(Config)`. All output leaves through `Sakura::Callback` fields. Views follow the `sakura` skill rules (logical units, palette keys, no comments).
- **One handler per Mail type,** in the action that owns the area.
- **Rules shared with the agent tools live in core,** not in a presenter. A presenter formats what core decides. It does not decide which targets, defaults or names are valid.
- **Persist through `PersistSettings`** inside the action, never from a view or presenter.
- **Long work is async** (`std::future` in state, picked up by `reconcile()`), and it notifies through `callbacks.notify`.
- **UI text** is plain ASCII sentences: no semicolons, no em dashes, and settings named by their exact UI label.

## Mistakes already made

| Done | Do instead |
|---|---|
| The block picker presenter decided the default target (`IsPreferredTarget`, native first, generic first), while the agent tools used a different order | A `Registry` query used by both |
| The picker test used C++ identifiers as test names, `kType` naming, no `[core]` tag, and a different include order | Sentence names, `[core][compositor][picker]`, sibling includes |

## Checklist

- [ ] Mail struct added to `messages.hh` and its variant list, with exactly one handler.
- [ ] Action mutates state and calls core. The presenter is `const`, makes only read-only queries and builds the `Config`. The view only knows its `Config`.
- [ ] File names match across `actions/`, `presenters/` and `views/`, and are listed in meson.
- [ ] No rule that the agent tools also need lives in the compositor.
- [ ] Tests in `tests/core/compositor/` with `[core][compositor]` tags.
