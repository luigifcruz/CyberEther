#include "timing.hh"
#include "editor/base.hh"

#include "jetstream/render/sakura/typography.hh"
#include "jetstream/render/tools/icons_lucide.hh"

#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <utility>

namespace Jetstream {

void FlowgraphTiming::Fields::update(const std::vector<Reading>& data) {
    using namespace Sakura;
    using Text = Sakura::Text;

    Stack::Config rows{.spacing = Spacing::XSmall};
    while (fields.size() < data.size()) {
        fields.push_back(std::make_unique<Field>());
    }
    for (U64 i = 0; i < data.size(); ++i) {
        auto& field = *fields[i];
        field.label.update({.str = data[i].label, .font = Text::Font::Sans, .tone = Text::Tone::Secondary,
                            .scale = Typography::Scale::Small});
        field.value.update({.str = data[i].value, .align = Text::Align::Right,
                            .scale = Typography::Scale::Small});
        field.row.update({.axis = Stack::Axis::Horizontal,
                          .items = {{.child = &field.label}, {.child = &field.value, .grow = 1.0f}}});
        rows.items.push_back({.child = &field.row});
    }
    list.update(std::move(rows));
}

void FlowgraphTiming::NodeView::update(const Node& node) {
    using namespace Sakura;
    using Text = Sakura::Text;

    NodeContentStack::Config stack{.id = node.id};
    if (!node.readings.empty()) {
        fields.update(node.readings);
        stack.items.push_back({.child = &fields.list, .gap = Spacing::Medium});
    }
    if (node.expanded && node.tree.rows && !node.tree.rows->empty()) {
        auto config = node.tree;
        config.maxHeight = TreeMaxHeight;
        tree.update(std::move(config));
        stack.items.push_back({.child = &tree});
    }
    if (!node.note.empty()) {
        note.update({.str = node.note, .font = Text::Font::Sans, .tone = Text::Tone::Secondary,
                     .wrapped = true, .scale = Typography::Scale::Small});
        stack.items.push_back({.child = &note});
    }
    content.update(std::move(stack));
}

std::vector<FlowgraphTiming::Slot> FlowgraphTiming::arrange(std::vector<Sakura::NodeEditor::Node>& nodes) {
    std::vector<std::vector<U64>> members(config.segments.size());
    for (U64 i = 0; i < nodes.size(); ++i) {
        members[config.nodes[i].segment].push_back(i);
    }
    const auto heightOf = [&](U64 index) {
        const auto& size = views.at(nodes[index].id).geometry.dimensions;
        return size.y > 0.0f ? std::ceil(size.y) : CollapsedNodeHeight;
    };
    std::vector<F32> heights;
    for (const auto& stages : members) {
        heights.push_back(SegmentGap + stages.size() * (CollapsedNodeHeight + RowGap));
    }
    const F32 limit = heights.empty() ? 0.0f : std::max(viewportHeight, std::ranges::max(heights));

    std::vector<Slot> slots(nodes.size());
    F32 filled = 0.0f;
    F32 top = 0.0f;
    U64 column = 0;
    U64 row = 0;
    for (U64 segment = 0; segment < members.size(); ++segment) {
        if (viewportWidth >= WideWidth && segment && filled + heights[segment] > limit) {
            filled = 0.0f;
            top = 0.0f;
            row = 0;
            ++column;
        }
        filled += heights[segment];
        for (U64 i = 0; i < members[segment].size(); ++i) {
            const auto index = members[segment][i];
            auto& view = views.at(nodes[index].id);
            view.badged |= i && std::ranges::any_of(config.links, [&](const auto& link) {
                return link.from == members[segment][i - 1] && link.to == index && !link.icon.empty();
            });
            if (i && view.badged) {
                top += BadgeGap - RowGap;
            }
            nodes[index].dimensions = {NodeWidth, 0.0f};
            nodes[index].gridPosition = Extent2D<F32>{column * (NodeWidth + NodeFramePadding + ColumnGap), top};
            slots[index] = {.column = column, .row = row++};
            top += heightOf(index) + RowGap;
        }
        top += SegmentGap - RowGap;
    }
    return slots;
}

void FlowgraphTiming::revealDetails(const std::string& id, Rect bounds, F32 previousHeight, F32 bottom) {
    if (reveal != id || bounds.height <= previousHeight) {
        return;
    }
    reveal.clear();
    const F32 margin = (bottom + FlowgraphEditor::PillGap) / (FlowgraphEditor::ZoomScale * editor.zoom());
    if (bounds.bottom() > viewport.bottom() - margin) {
        bounds.y += std::max(0.0f, (bounds.height - viewport.height) / 2 + margin);
        revealBounds = bounds;
    }
}

void FlowgraphTiming::updateEditor(Sakura::Padding framePadding) {
    using namespace Sakura;

    if (revealBounds) {
        editor.center(*revealBounds);
        revealBounds.reset();
    }

    NodeEditor::Config graph{
        .id = config.id + ":editor",
        .frameOnOpen = true,
        .fitOnOpen = true,
        .framePadding = framePadding,
        .overlay = &controls,
        .scale = FlowgraphEditor::ZoomScale,
        .locked = true,
        .onViewportGridChange = [this](Rect bounds) {
            viewport = bounds;
            viewportWidth = bounds.width * editor.zoom();
            viewportHeight = bounds.height * editor.zoom();
        },
    };
    if (!config.search.empty() && config.onSearchChange) {
        graph.onEscapeShortcut = [this] { config.onSearchChange(""); };
    }

    const std::unordered_set<std::string> matches(config.matches.begin(), config.matches.end());
    const auto emphasis = [&](const std::string& id) {
        if (config.search.empty()) {
            return NodeEditor::Emphasis::Normal;
        }
        return matches.contains(id) ? NodeEditor::Emphasis::Highlighted : NodeEditor::Emphasis::Dimmed;
    };
    for (const auto& segment : config.segments) {
        graph.groups.push_back({.title = segment.title, .subtitle = segment.subtitle, .value = segment.value,
                                .colorKey = segment.colorKey,
                                .valueColorKey = segment.saturated ? SaturatedColor : "text_primary"});
    }

    std::unordered_set<std::string> live;
    for (const auto& node : config.nodes) {
        live.insert(node.id);
        auto& view = views[node.id];
        view.update(node);
        auto& group = graph.groups[node.segment];
        group.nodes.push_back(node.id);
        graph.nodes.push_back({
            .id = node.id,
            .title = node.title,
            .value = node.value,
            .meter = node.meter,
            .meterColorKey = group.colorKey,
            .colorKey = "node_outline_pending",
            .emphasis = emphasis(node.id),
            .collapsible = static_cast<bool>(config.onToggle),
            .collapsed = !node.expanded,
            .onToggleCollapse = [this, id = node.id, expanded = node.expanded] {
                reveal = expanded ? "" : id;
                config.onToggle(id);
            },
            .verticalPins = true,
            .content = &view.content,
            .resize = NodeEditor::ResizeAxes::None,
            .onGeometryChange = [this, &view, id = node.id, bottom = framePadding.bottom](const NodeEditor::Geometry& geometry) {
                const Rect bounds{geometry.gridPosition.x, geometry.gridPosition.y, geometry.dimensions.x, geometry.dimensions.y};
                revealDetails(id, bounds, view.geometry.dimensions.y, bottom);
                view.geometry = geometry;
            },
        });
    }

    updateLinks(graph, arrange(graph.nodes));
    editor.update(std::move(graph));
    std::erase_if(views, [&](const auto& item) { return !live.contains(item.first); });
}

void FlowgraphTiming::updateLinks(Sakura::NodeEditor::Config& graph, const std::vector<Slot>& slots) {
    using namespace Sakura;

    std::vector<U64> bypasses(config.segments.size());
    bool popup = false;
    for (const auto& link : config.links) {
        auto& from = graph.nodes[link.from];
        auto& to = graph.nodes[link.to];
        const auto& start = slots[link.from];
        const auto& end = slots[link.to];
        auto source = NodeEditor::Pin::Side::Default;
        auto target = NodeEditor::Pin::Side::Default;
        if (start.column != end.column) {
            source = start.column < end.column ? NodeEditor::Pin::Side::Right : NodeEditor::Pin::Side::Left;
            target = start.column < end.column ? NodeEditor::Pin::Side::Left : NodeEditor::Pin::Side::Right;
        } else if (start.row + 1 != end.row) {
            source = bypasses[start.column]++ % 2 ? NodeEditor::Pin::Side::Right : NodeEditor::Pin::Side::Left;
            target = source;
        }
        from.pins.push_back({.id = link.id, .side = source});
        to.pins.push_back({.id = link.id, .isInput = true, .side = target});
        auto& wire = graph.links.emplace_back(NodeEditor::Link{
            .id = link.id,
            .start = {.nodeId = from.id, .pinId = link.id},
            .end = {.nodeId = to.id, .pinId = link.id, .isInput = true},
            .colorKey = "node_outline_pending",
            .label = link.label,
            .icon = link.icon,
            .iconColorKey = "banner_warning_text",
            .dimmed = std::max(start.column, end.column) - std::min(start.column, end.column) > 1 ||
                      (from.emphasis == NodeEditor::Emphasis::Dimmed && to.emphasis == NodeEditor::Emphasis::Dimmed),
        });
        if (link.readings) {
            wire.onClick = [this, id = link.id] { activeLink = id; };
            if (activeLink == link.id) {
                updateLinkPopup(link);
                wire.popup = &linkPopup;
                wire.onDismiss = [this] { activeLink.clear(); };
                popup = true;
            }
        }
    }
    if (!popup) {
        activeLink.clear();
    }
}

void FlowgraphTiming::updateLinkPopup(const Link& link) {
    using namespace Sakura;
    using Text = Sakura::Text;

    linkFields.update(link.readings());
    Stack::Config details{.items = {{.child = &linkFields.list}}};
    if (!link.note.empty()) {
        linkNote.update({.str = link.note, .font = Text::Font::Sans, .tone = Text::Tone::Secondary,
                         .wrapped = true, .scale = Typography::Scale::Small});
        details.items.push_back({.child = &linkNote});
    }
    linkDetails.update(std::move(details));
    linkPopup.update({.content = &linkDetails, .size = {LinkDetailsWidth, 0.0f}, .border = false,
                      .colorKey = "transparent"});
}

void FlowgraphTiming::update(Config config) {
    const bool reset = config.session != this->config.session;
    if (!reset && !config.search.empty() && this->config.search.empty() && !views.empty() && !viewport.empty()) {
        editor.stopFraming();
    }
    this->config = std::move(config);
    if (reset) {
        editor.update({});
        editor.reframe();
        views.clear();
        activeLink.clear();
        reveal.clear();
        revealBounds.reset();
    }
    updateEditor(updateControls());
}

Sakura::Padding FlowgraphTiming::updateControls() {
    using namespace Sakura;
    using Text = Sakura::Text;

    constexpr F32 margin = FlowgraphEditor::PillMargin;
    constexpr F32 gap = FlowgraphEditor::PillGap;
    constexpr F32 height = FlowgraphEditor::PillHeight;
    const F32 width = std::round(viewportWidth * FlowgraphEditor::ZoomScale);
    const F32 canvasHeight = std::round(viewportHeight * FlowgraphEditor::ZoomScale);
    const F32 available = std::max(1.0f, width - 2 * margin);
    const bool narrow = available < SearchWidth + height + FlowgraphEditor::ZoomPillWidth + 2 * gap;
    const auto& data = config;
    const Padding padding{.top = margin + SummaryHeight, .bottom = margin + height};
    Overlay::Config overlay;

    const bool expanded = !data.totals.empty();
    const bool open = expanded || !data.unlisted.empty();
    const F32 headerHeight = SummaryHeight - 2 * SummaryBorder;
    const F32 rounding = SummaryHeight / 2 - SummaryBorder;
    const F32 inset = Spacing::Large - SummaryBorder;
    cycle.update({.str = data.cycle, .font = Text::Font::Bold, .colorKey = data.saturated ? SaturatedColor : "",
                  .scale = Typography::Scale::Heading});
    headlineLead.update({});
    headlineTail.update({});
    Stack::Config reading{.axis = Stack::Axis::Horizontal, .spacing = 0.0f,
                          .items = {{.child = &headlineLead, .size = inset}, {.child = &cycle}}};
    if (open) {
        unit.update({.str = data.unit, .font = Text::Font::Sans, .tone = Text::Tone::Secondary,
                     .scale = Typography::Scale::Small});
        unitGap.update({});
        reading.items.push_back({.child = &unitGap, .size = Spacing::Medium});
        reading.items.push_back({.child = &unit, .grow = 1.0f, .shrink = 1.0f});
    }
    reading.items.push_back({.child = &headlineTail, .size = inset});
    headline.update(std::move(reading));
    header.update({.content = &headline, .size = {Fill, headerHeight}, .rounding = rounding,
                   .corners = static_cast<U8>(open ? Box::TopLeft | Box::TopRight : Box::AllCorners), .border = false,
                   .colorKey = "transparent", .hoveredColorKey = "card_surface",
                   .onClick = [this] { config.onToggle("session"); }});

    if (open) {
        Stack::Config items;
        if (expanded) {
            totals.update(data.totals);
            items.items.push_back({.child = &totals.list});
        }
        if (!data.unlisted.empty()) {
            unlisted.update({.str = data.unlisted, .font = Text::Font::Sans, .tone = Text::Tone::Warning, .wrapped = true,
                             .scale = Typography::Scale::Small});
            items.items.push_back({.child = &unlisted});
        }
        details.update(std::move(items));
        const F32 room = canvasHeight - padding.top - padding.bottom - gap;
        scroll.update({.id = data.id, .content = &details, .height = 0.0f,
                       .maxHeight = std::max(1.0f, room - 2 * Spacing::Large), .alwaysScrollbar = false, .border = false});
        body.update({.content = &scroll, .padding = inset, .border = false, .colorKey = "transparent"});
        divider.update({.spacing = 0.0f});
        expansion.update({.spacing = 0.0f, .items = {{.child = &divider}, {.child = &body}}});
    }
    unfold.update({.child = &expansion, .shown = open, .upward = true});
    sections.update({.spacing = 0.0f, .items = {{.child = &header}, {.child = &unfold}}});
    summary.update({.content = &sections, .size = {open ? std::min(available, SummaryOpenWidth) : 0.0f, 0.0f},
                    .padding = SummaryBorder, .rounding = SummaryHeight / 2, .borderWidth = SummaryBorder,
                    .shadow = true, .colorKey = "popup_bg", .widthTransition = SummaryTransition});
    overlay.items.push_back({.child = &summary, .anchor = Anchor::TopLeft, .offset = {margin, margin}});

    search.update({.icon = ICON_LC_SEARCH, .value = data.search, .hint = narrow ? "Find" : "Find a stage",
                   .submit = TextInput::Submit::OnEdit, .clearOnCancel = true, .onChange = data.onSearchChange});
    toolsSpacer.update({});
    Stack::Config row{.axis = Stack::Axis::Horizontal, .spacing = gap, .centerCross = false,
                      .items = {{.child = &toolsSpacer, .grow = 1.0f},
                                {.child = &search, .size = SearchWidth, .shrink = 1.0f}}};
    if (data.nodes.empty()) {
        empty.update({.str = data.empty, .font = Text::Font::Sans, .tone = Text::Tone::Secondary, .wrapped = true});
        overlay.items.push_back({.child = &empty, .anchor = Anchor::Center});
    } else {
        zoom.update(FlowgraphEditor::ZoomControls(editor));
        copy.update({.icon = ICON_LC_COPY, .tooltip = "Copy as text", .size = {height, height}, .onClick = data.onCopy});
        row.items.push_back({.child = &copy});
        row.items.push_back({.child = &zoom});
    }
    tools.update(std::move(row));
    overlay.items.push_back({.child = &tools, .anchor = Anchor::BottomRight, .offset = {-margin, -margin},
                             .size = {available, height}});
    controls.update(std::move(overlay));
    return padding;
}

Sakura::Component& FlowgraphTiming::component() {
    return editor;
}

const std::string& FlowgraphTiming::id() const {
    return config.id;
}

Sakura::Callback<void()> FlowgraphTiming::closeCallback() const {
    return config.onClose;
}

}  // namespace Jetstream
