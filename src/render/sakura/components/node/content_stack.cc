#include <jetstream/render/sakura/components/node/content_stack.hh>

#include <jetstream/render/sakura/components/box.hh>

#include "../../detail/helpers.hh"
#include "../../metrics.hh"
#include "pointer.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace Jetstream::Sakura {

struct NodeContentStack::Impl {
    struct Split {
        U64 lower;
        Rect gap;
        F32 upperHeight;
    };

    struct Drag {
        U64 lower;
        F32 startY;
        F32 startHeight;
        F32 height;
        bool released = false;
        std::optional<F64> releasedTotal;
    };

    Config config;
    std::unique_ptr<Box> handles;
    std::vector<Split> splits;
    Pointer pointer;
    std::optional<Drag> drag;

    static bool Resizable(const Item& item) {
        return item.flex && item.flex->resizable;
    }

    static bool HasSplit(const Config& config, U64 lower) {
        return lower > 0 && lower < config.items.size() &&
               Resizable(config.items[lower - 1]) && Resizable(config.items[lower]);
    }

    const Split* splitAt(const Extent2D<F32>& point) const {
        for (const auto& split : splits) {
            if (split.gap.contains(point)) {
                return &split;
            }
        }
        return nullptr;
    }

    const Split* hoveredSplit() const {
        return pointer.position ? splitAt(*pointer.position) : nullptr;
    }

    static F32 FloorToF32(const F64 value) {
        F32 result = static_cast<F32>(std::min(value, static_cast<F64>(std::numeric_limits<F32>::max())));
        if (static_cast<F64>(result) > value) {
            result = std::nextafter(result, 0.0f);
        }
        return std::max(0.0f, result);
    }

    bool active(const Item& item) const {
        return item.child && item.child->visible();
    }

    static F32 Gap(const Context& ctx, F32 logical) {
        return logical > 0.0f ? std::max(1.0f, std::round(Px(ctx, logical))) : 0.0f;
    }

    F32 gapBefore(const Context& ctx, const Item& item) const {
        return Gap(ctx, item.gap.value_or(Spacing));
    }

    struct Arrangement {
        std::vector<F32> heights;
        std::vector<std::optional<F32>> allocations;
        F32 fixed = 0.0f;
        F32 flexibleMinimum = 0.0f;
        F32 total = 0.0f;
    };

    Arrangement arrange(NodeContentStack& self, const Context& ctx, F32 width, std::optional<F32> height) {
        Arrangement result;
        const auto& items = config.items;
        result.heights.assign(items.size(), 0.0f);
        result.allocations.assign(items.size(), std::nullopt);

        F64 minimumFlexible = 0.0;
        F64 basisFlexible = 0.0;
        F64 totalGrow = 0.0;
        U64 flexibleCount = 0;
        bool first = true;
        for (U64 i = 0; i < items.size(); ++i) {
            const auto& item = items[i];
            if (!active(item)) {
                continue;
            }
            if (!first) {
                result.fixed += gapBefore(ctx, item);
            }
            first = false;
            result.fixed += Gap(ctx, item.trailingGap);
            if (item.flex.has_value() && height.has_value()) {
                const auto& flex = *item.flex;
                const F32 minimum = Px(ctx, flex.minimum);
                minimumFlexible += minimum;
                basisFlexible += Px(ctx, std::max(flex.minimum, flex.basis.value_or(flex.minimum)));
                totalGrow += flex.grow;
                ++flexibleCount;
                continue;
            }
            if (item.flex.has_value()) {
                result.flexibleMinimum += Px(ctx, item.flex->minimum);
            }
            result.heights[i] = self.measureChild(*item.child, ctx, {width, std::numeric_limits<F32>::infinity()}).y;
            if (item.flex.has_value()) {
                result.heights[i] = std::max(result.heights[i], Px(ctx, item.flex->minimum));
            }
            result.fixed += result.heights[i];
        }
        result.flexibleMinimum += static_cast<F32>(minimumFlexible);

        if (height.has_value() && flexibleCount > 0) {
            const F64 available = std::max(0.0f, *height - result.fixed);
            const F64 growHeight = std::max(0.0, available - basisFlexible);
            const F64 growUnit = totalGrow > 0.0 ? growHeight / totalGrow : 0.0;
            const F64 minimumScale = minimumFlexible > 0.0 ? std::min(1.0, available / minimumFlexible) : 1.0;
            const F64 basisScale = basisFlexible > minimumFlexible
                ? std::clamp((available - minimumFlexible) / (basisFlexible - minimumFlexible), 0.0, 1.0)
                : 1.0;
            U64 lastFlexible = 0;
            for (U64 i = 0; i < items.size(); ++i) {
                if (active(items[i]) && items[i].flex.has_value()) {
                    lastFlexible = i;
                }
            }
            const bool fillAvailable = available <= basisFlexible || totalGrow > 0.0;
            F64 remaining = available;
            for (U64 i = 0; i < items.size(); ++i) {
                const auto& item = items[i];
                if (!active(item) || !item.flex.has_value()) {
                    continue;
                }
                const auto& flex = *item.flex;
                const F64 minimum = Px(ctx, flex.minimum);
                const F64 basis = Px(ctx, std::max(flex.minimum, flex.basis.value_or(flex.minimum)));
                F64 h = minimum * minimumScale;
                if (available >= minimumFlexible) {
                    h = minimum + (basis - minimum) * basisScale;
                }
                if (available >= basisFlexible) {
                    h = basis + growUnit * static_cast<F64>(flex.grow);
                }
                const F64 bounded = fillAvailable && i == lastFlexible ? remaining : std::min(remaining, h);
                const F32 allocated = std::max(FloorToF32(bounded), static_cast<F32>(minimum));
                result.heights[i] = allocated;
                result.allocations[i] = allocated;
                remaining = std::max(0.0, remaining - static_cast<F64>(allocated));
            }
        }

        result.total = 0.0f;
        first = true;
        for (U64 i = 0; i < items.size(); ++i) {
            if (!active(items[i])) {
                continue;
            }
            if (!first) {
                result.total += gapBefore(ctx, items[i]);
            }
            first = false;
            result.total += result.heights[i] + Gap(ctx, items[i].trailingGap);
        }
        return result;
    }
};

NodeContentStack::NodeContentStack() {
    this->impl = std::make_unique<Impl>();
}

NodeContentStack::~NodeContentStack() = default;

void NodeContentStack::update(Config config) {
    if (config != impl->config) {
        if (impl->drag && impl->drag->releasedTotal) {
            impl->drag.reset();
        }
        invalidate(Dirty::Layout);
    }
    std::vector<Component*> active;
    active.reserve(config.items.size() + 1);
    bool hasSplits = false;
    for (U64 i = 0; i < config.items.size(); ++i) {
        active.push_back(config.items[i].child);
        hasSplits = hasSplits || Impl::HasSplit(config, i);
    }
    if (impl->drag) {
        const U64 lower = impl->drag->lower;
        if (!Impl::HasSplit(config, lower) || config.id != impl->config.id ||
            config.items[lower].child != impl->config.items[lower].child ||
            config.items[lower - 1].child != impl->config.items[lower - 1].child) {
            impl->drag.reset();
        }
    }
    if (hasSplits) {
        if (!impl->handles) {
            impl->handles = std::make_unique<Box>();
        }
        active.push_back(impl->handles.get());
    } else {
        impl->pointer = {};
        impl->splits.clear();
    }
    mountChildren(active);
    impl->config = std::move(config);
}

bool NodeContentStack::empty() const {
    for (const auto& item : impl->config.items) {
        if (impl->active(item)) {
            return false;
        }
    }
    return true;
}

F32 NodeContentStack::leadingGap() const {
    for (const auto& item : impl->config.items) {
        if (impl->active(item)) {
            return item.gap.value_or(Spacing);
        }
    }
    return Spacing;
}

bool NodeContentStack::hasFlexible() const {
    for (const auto& item : impl->config.items) {
        if (impl->active(item) && item.flex.has_value()) {
            return true;
        }
    }
    return false;
}

NodeContentStack::Metrics NodeContentStack::metrics(const Context& ctx, F32 width) {
    const auto constrained = impl->arrange(*this, ctx, width, 0.0f);
    F32 flexibleBasis = 0.0f;
    for (const auto& item : impl->config.items) {
        if (impl->active(item) && item.flex.has_value()) {
            const auto& flex = *item.flex;
            flexibleBasis += Px(ctx, std::max(flex.minimum, flex.basis.value_or(flex.minimum)));
        }
    }
    return {
        .natural = hasFlexible() ? impl->arrange(*this, ctx, width, std::nullopt).total : constrained.total,
        .fixed = constrained.fixed,
        .minimum = constrained.fixed + constrained.flexibleMinimum,
        .flexibleBasis = flexibleBasis,
    };
}

Extent2D<F32> NodeContentStack::measure(const Context& ctx, Extent2D<F32> available) {
    const auto arrangement = impl->arrange(*this, ctx, available.x, std::nullopt);
    return {FillLength(available.x), FitLength(arrangement.total, available.y)};
}

void NodeContentStack::layout(const Context& ctx) {
    const Rect bounds = frame();
    auto arrangement = impl->arrange(*this, ctx, bounds.width, hasFlexible() ? std::optional<F32>(bounds.height)
                                                                             : std::nullopt);
    F32 y = bounds.y;
    bool first = true;
    const auto& items = impl->config.items;
    if (impl->drag) {
        const U64 lower = impl->drag->lower;
        auto& upperHeight = arrangement.heights[lower - 1];
        auto& lowerHeight = arrangement.heights[lower];
        const F64 total = static_cast<F64>(upperHeight) + lowerHeight;
        if (!impl->active(items[lower - 1]) || !impl->active(items[lower]) ||
            (impl->drag->releasedTotal && *impl->drag->releasedTotal != total)) {
            impl->drag.reset();
        } else {
            const F32 minimum = Px(ctx, items[lower - 1].flex->minimum);
            const F32 maximum = std::max(minimum, Impl::FloorToF32(total - Px(ctx, items[lower].flex->minimum)));
            const F32 height = std::clamp(impl->drag->height, minimum, maximum);
            if (height != upperHeight) {
                upperHeight = height;
                lowerHeight = static_cast<F32>(total - upperHeight);
                if (impl->drag->released) {
                    impl->drag->releasedTotal = total;
                }
            } else if (impl->drag->released) {
                impl->drag.reset();
            }
        }
    }

    const F32 splitterLine = Px(ctx, kSplitterLine);
    const F32 radius = Px(ctx, kFrameRounding);
    impl->splits.clear();
    std::vector<Box::Instance> handles;
    for (U64 i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        if (!impl->active(item)) {
            continue;
        }
        if (!first) {
            const F32 gap = impl->gapBefore(ctx, item);
            if (Impl::HasSplit(impl->config, i) && impl->active(items[i - 1]) && gap > 0.0f) {
                const Rect area{bounds.x, y, bounds.width, gap};
                impl->splits.push_back({i, area, arrangement.heights[i - 1]});
                const bool hot = impl->drag && !impl->drag->released
                    ? impl->drag->lower == i
                    : impl->pointer.inside(area);
                const F32 height = std::min(gap, splitterLine);
                handles.push_back({
                    .rect = Snap({bounds.x + radius, y + std::floor((gap - height) * 0.5f),
                                  std::max(0.0f, bounds.width - 2.0f * radius), height}),
                    .visible = hot,
                    .backgroundColor = ctx.color("separator_hovered"),
                });
            }
            y += gap;
        }
        first = false;
        layoutChild(ctx, *item.child, {bounds.x, y, bounds.width, arrangement.heights[i]});
        y += arrangement.heights[i] + impl->Gap(ctx, item.trailingGap);
    }
    if (impl->handles && hasChild(*impl->handles)) {
        impl->handles->update({
            .instances = std::move(handles),
            .cornerRadius = splitterLine * 0.5f,
        });
        layoutChild(ctx, *impl->handles, bounds);
    }
}

bool NodeContentStack::mouseEvent(const MouseEvent& event) {
    if (!impl->splits.empty()) {
        const auto* previous = impl->hoveredSplit();
        impl->pointer.track(event, Intersect(frame(), clip()), {});
        if (previous != impl->hoveredSplit()) {
            invalidate(Dirty::Layout);
        }
    }
    if (event.type == MouseEventType::Cancel || event.type == MouseEventType::Leave) {
        if (impl->drag) {
            impl->drag.reset();
            invalidate(Dirty::Layout);
        }
    } else if (event.type == MouseEventType::Click && event.button == MouseButton::Left) {
        if (const auto* split = impl->splitAt(event.position)) {
            impl->drag = Impl::Drag{split->lower, event.position.y, split->upperHeight, split->upperHeight};
            invalidate(Dirty::Layout);
            return true;
        }
    } else if (event.type == MouseEventType::Move && impl->drag && !impl->drag->released) {
        auto& drag = *impl->drag;
        const F32 height = drag.startHeight + (event.position.y - drag.startY);
        if (height != drag.height) {
            drag.height = height;
            invalidate(Dirty::Layout);
        }
        requestCursor(SurfaceCursor::ResizeNS);
        return true;
    } else if (event.type == MouseEventType::Release && event.button == MouseButton::Left &&
               impl->drag && !impl->drag->released) {
        auto& drag = *impl->drag;
        drag.height = drag.startHeight + (event.position.y - drag.startY);
        drag.released = true;
        impl->pointer.position = event.position;
        invalidate(Dirty::Layout);
        return true;
    }
    return mouseEventChildren(event);
}

std::optional<SurfaceCursor> NodeContentStack::cursorAt(const Extent2D<F32>& point) const {
    if (frame().contains(point) && impl->splitAt(point)) {
        return SurfaceCursor::ResizeNS;
    }
    return std::nullopt;
}

}  // namespace Jetstream::Sakura
