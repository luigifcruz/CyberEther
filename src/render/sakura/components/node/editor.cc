#include <jetstream/render/sakura/components/node/editor.hh>

#include <jetstream/render/sakura/components/box.hh>
#include <jetstream/render/sakura/components/curves.hh>
#include <jetstream/render/sakura/components/label.hh>
#include <jetstream/render/sakura/components/polyline.hh>
#include <jetstream/render/sakura/components/text_grid.hh>
#include <jetstream/render/tools/icons_fa.hh>
#include <jetstream/render/tools/icons_lucide.hh>

#include "../../detail/access.hh"
#include "../../detail/helpers.hh"
#include "../../detail/text_metrics.hh"
#include "../../metrics.hh"
#include "pointer.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace Jetstream::Sakura {

namespace {

constexpr F32 kMarqueeFill = 0.06f;
constexpr F32 kMarqueeBorder = 0.45f;
constexpr F32 kPadding = 8.0f;
constexpr F32 kPinRadius = 4.0f;
constexpr U64 kPinSegments = 16;
constexpr F32 kGridSpacing = 23.0f;
constexpr F32 kFrameMargin = 24.0f;
constexpr F32 kBorderThickness = 2.0f;
constexpr F32 kSelectedLighten = 0.25f;
constexpr F32 kDimOpacity = 0.45f;
constexpr F32 kLineTint = 0.58f;
constexpr F32 kCornerRounding = 12.0f;
constexpr F32 kEditorRounding = 10.0f;
constexpr F32 kLinkThickness = 1.5f;
constexpr F32 kLabelPadding = 6.0f;
constexpr F32 kLabelHeight = 20.0f;
constexpr F32 kLabelFont = 13.0f;
constexpr F32 kLabelIcon = 14.0f;
constexpr F32 kLabelGap = 3.0f;
constexpr U64 kLabelSegments = 16;
constexpr U64 kCrossingSteps = 32;
constexpr U64 kCrossingRefinements = 12;
constexpr F32 kMidpointWeight = 0.75f;
constexpr F32 kGroupPadding = 16.0f;
constexpr F32 kGroupHeader = 28.0f;
constexpr F32 kGroupTint = 0.06f;
constexpr F32 kLabelTint = 0.10f;
constexpr F32 kLinkSegmentsPerLength = 0.2f;
constexpr U64 kLinkCapacity = 4096;
constexpr U64 kLinkMaxSegments = 256;
constexpr U64 kGridCapacity = 16384;
constexpr U64 kGripCapacity = 64;
constexpr U64 kChaseCapacity = 2560;
constexpr U64 kTextCapacity = 16;
constexpr F32 kZoomMin = 0.5f;
constexpr F32 kZoomMax = 2.0f;
constexpr F32 kZoomStep = 0.05f;
constexpr F32 kMinimumOpeningZoom = 0.75f;
constexpr F32 kLinkHoverDistance = 10.0f;
constexpr F32 kPinHoverRadius = 10.0f;
constexpr F32 kTitleFont = Typography::FontSize * 1.15f;
constexpr F32 kSubtitleFont = Typography::FontSize * 0.75f;
constexpr F32 kSubtitlePull = 14.0f;
constexpr F32 kSubtitleTop = kTitleFont + 2.0f * kPadding - kSubtitlePull;
constexpr F32 kTitleGap = 8.0f;
constexpr F32 kMeterTint = 0.22f;
constexpr F32 kMeterMinWidth = 2.0f;
constexpr F32 kHeaderIconInset = 3.0f;
constexpr F32 kLoadingMinHeight = 96.0f;
constexpr F32 kAutoPanSpeed = 1000.0f;
constexpr F32 kButtonDragTolerance = 3.0f;
constexpr F32 Pi = std::numbers::pi_v<F32>;

using NodeState = NodeEditor::NodeState;
using ResizeAxes = NodeEditor::ResizeAxes;

enum class HeaderButton : U8 {
    None,
    Chevron,
    Detach,
    Diagnostic,
};

bool HasAxis(ResizeAxes axes, ResizeAxes axis) {
    return (static_cast<U8>(axes) & static_cast<U8>(axis)) != 0;
}

bool Moved(Extent2D<F32> from, Extent2D<F32> to) {
    return std::abs(from.x - to.x) > 0.5f || std::abs(from.y - to.y) > 0.5f;
}

bool AnyModifier(const KeyModifiers& modifiers) {
    return modifiers.control || modifiers.shift || modifiers.alt || modifiers.super;
}

const char* StateColorKey(NodeState state) {
    switch (state) {
        case NodeState::Error:
            return "node_outline_error";
        case NodeState::Pending:
        case NodeState::Loading:
            return "node_outline_pending";
        case NodeState::Frozen:
            return "node_outline_frozen";
        default:
            return "node_outline";
    }
}

ColorRGBA<F32> Lighten(ColorRGBA<F32> color, F32 amount, F32 limit) {
    color.r = std::min(color.r + amount, limit);
    color.g = std::min(color.g + amount, limit);
    color.b = std::min(color.b + amount, limit);
    return color;
}

ColorRGBA<F32> Doubled(ColorRGBA<F32> color) {
    color.r = std::min(color.r * 2.0f, 1.0f);
    color.g = std::min(color.g * 2.0f, 1.0f);
    color.b = std::min(color.b * 2.0f, 1.0f);
    return color;
}

F32 Length(Extent2D<F32> v) {
    return std::sqrt(v.x * v.x + v.y * v.y);
}

Extent2D<F32> ClosestPointOnSegment(Extent2D<F32> a, Extent2D<F32> b, Extent2D<F32> p) {
    const Extent2D<F32> ab = {b.x - a.x, b.y - a.y};
    const F32 lengthSquared = ab.x * ab.x + ab.y * ab.y;
    if (lengthSquared <= 0.0f) {
        return a;
    }
    const F32 t = std::clamp(((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / lengthSquared, 0.0f, 1.0f);
    return {a.x + ab.x * t, a.y + ab.y * t};
}

struct Bezier {
    Extent2D<F32> p0;
    Extent2D<F32> p1;
    Extent2D<F32> p2;
    Extent2D<F32> p3;
    U64 segments = 1;
};

Bezier LinkBezier(Extent2D<F32> start, Extent2D<F32> end, bool startIsInput, F32 segmentsPerLength) {
    if (startIsInput) {
        std::swap(start, end);
    }
    const F32 length = Length({end.x - start.x, end.y - start.y});
    const Extent2D<F32> offset = {0.25f * length, 0.0f};
    return {
        .p0 = start,
        .p1 = {start.x + offset.x, start.y},
        .p2 = {end.x - offset.x, end.y},
        .p3 = end,
        .segments = static_cast<U64>(std::max(static_cast<I64>(length * segmentsPerLength), static_cast<I64>(1))),
    };
}

F32 DistanceToBezier(const Bezier& curve, Extent2D<F32> point) {
    const auto points = Polyline::Bezier(curve.p0, curve.p1, curve.p2, curve.p3, curve.segments);
    F32 best = std::numeric_limits<F32>::max();
    for (U64 i = 1; i < points.size(); ++i) {
        const auto closest = ClosestPointOnSegment(points[i - 1], points[i], point);
        best = std::min(best, Length({closest.x - point.x, closest.y - point.y}));
    }
    return best;
}

Extent2D<F32> PointOnBezier(const Bezier& curve, F32 t) {
    return Polyline::BezierPoint(curve.p0, curve.p1, curve.p2, curve.p3, t);
}

Bezier BezierSlice(const Bezier& curve, F32 from, F32 to) {
    const auto handle = [&](F32 t, F32 length) {
        const F32 u = 1.0f - t;
        const auto slope = [&](F32 a, F32 b, F32 c, F32 d) {
            return u * u * (b - a) + 2.0f * u * t * (c - b) + t * t * (d - c);
        };
        const auto point = PointOnBezier(curve, t);
        return Extent2D<F32>{point.x + length * slope(curve.p0.x, curve.p1.x, curve.p2.x, curve.p3.x),
                             point.y + length * slope(curve.p0.y, curve.p1.y, curve.p2.y, curve.p3.y)};
    };
    return {
        .p0 = PointOnBezier(curve, from),
        .p1 = handle(from, to - from),
        .p2 = handle(to, from - to),
        .p3 = PointOnBezier(curve, to),
        .segments = std::max<U64>(1, static_cast<U64>(std::ceil(curve.segments * (to - from)))),
    };
}

F32 BezierExit(const Bezier& curve, const Rect& rect, F32 from, F32 to) {
    const auto inside = [&](F32 step) {
        return rect.contains(PointOnBezier(curve, std::lerp(from, to, step)));
    };
    for (U64 i = 1; i <= kCrossingSteps; ++i) {
        F32 outer = static_cast<F32>(i) / kCrossingSteps;
        if (inside(outer)) {
            continue;
        }
        F32 inner = static_cast<F32>(i - 1) / kCrossingSteps;
        for (U64 round = 0; round < kCrossingRefinements; ++round) {
            const F32 middle = std::midpoint(inner, outer);
            (inside(middle) ? inner : outer) = middle;
        }
        return std::lerp(from, to, outer);
    }
    return to;
}

Rect BezierBounds(const Bezier& curve, F32 expand) {
    F32 minX = std::min({curve.p0.x, curve.p1.x, curve.p2.x, curve.p3.x});
    F32 minY = std::min({curve.p0.y, curve.p1.y, curve.p2.y, curve.p3.y});
    F32 maxX = std::max({curve.p0.x, curve.p1.x, curve.p2.x, curve.p3.x});
    F32 maxY = std::max({curve.p0.y, curve.p1.y, curve.p2.y, curve.p3.y});
    return {minX - expand, minY - expand, (maxX - minX) + 2.0f * expand, (maxY - minY) + 2.0f * expand};
}

Extent2D<F32> GridToPx(const Rect& viewport, Extent2D<F32> offset, F32 ratio, Extent2D<F32> grid) {
    return {viewport.x + grid.x * ratio + offset.x, viewport.y + grid.y * ratio + offset.y};
}

Extent2D<F32> PointOnRoundedRect(const Rect& rect, F32 radius, F32 distance) {
    const F32 width = rect.width;
    const F32 height = rect.height;
    const F32 r = std::clamp(radius, 0.0f, std::min(width, height) * 0.5f);
    const F32 straightWidth = std::max(0.0f, width - 2.0f * r);
    const F32 straightHeight = std::max(0.0f, height - 2.0f * r);
    const F32 arcLength = Pi * r * 0.5f;
    const F32 perimeter = 2.0f * (straightWidth + straightHeight) + 2.0f * Pi * r;
    if (perimeter <= 0.0f) {
        return {rect.x, rect.y};
    }
    F32 d = std::fmod(distance, perimeter);
    if (d < 0.0f) {
        d += perimeter;
    }
    const auto arc = [r](Extent2D<F32> center, F32 start, F32 along) {
        const F32 angle = start + (r > 0.0f ? along / r : 0.0f);
        return Extent2D<F32>{center.x + std::cos(angle) * r, center.y + std::sin(angle) * r};
    };
    const F32 minX = rect.x;
    const F32 minY = rect.y;
    const F32 maxX = rect.right();
    const F32 maxY = rect.bottom();
    if (d <= straightWidth) {
        return {minX + r + d, minY};
    }
    d -= straightWidth;
    if (d <= arcLength) {
        return arc({maxX - r, minY + r}, -Pi * 0.5f, d);
    }
    d -= arcLength;
    if (d <= straightHeight) {
        return {maxX, minY + r + d};
    }
    d -= straightHeight;
    if (d <= arcLength) {
        return arc({maxX - r, maxY - r}, 0.0f, d);
    }
    d -= arcLength;
    if (d <= straightWidth) {
        return {maxX - r - d, maxY};
    }
    d -= straightWidth;
    if (d <= arcLength) {
        return arc({minX + r, maxY - r}, Pi * 0.5f, d);
    }
    d -= arcLength;
    if (d <= straightHeight) {
        return {minX, maxY - r - d};
    }
    d -= straightHeight;
    return arc({minX + r, minY + r}, Pi, d);
}

F32 RoundedRectPerimeter(const Rect& rect, F32 radius) {
    const F32 r = std::clamp(radius, 0.0f, std::min(rect.width, rect.height) * 0.5f);
    return 2.0f * (std::max(0.0f, rect.width - 2.0f * r) + std::max(0.0f, rect.height - 2.0f * r)) +
           2.0f * Pi * r;
}

}  // namespace

struct NodeFrame : public Component {
    struct PinLayout {
        Rect label;
        Extent2D<F32> center;
    };

    NodeEditor::Node spec;
    NodeContentStack* content = nullptr;

    Extent2D<F32> origin = {0.0f, 0.0f};
    Extent2D<F32> contentSize = {0.0f, 0.0f};
    Extent2D<F32> requested = {0.0f, 0.0f};
    bool hasRequested = false;
    std::optional<Extent2D<F32>> appliedGridPosition;

    Rect rect;
    F32 contentWidth = 0.0f;
    F32 contentTop = 0.0f;
    F32 contentHeight = 0.0f;
    F32 fixedHeight = 0.0f;
    F32 minimumHeight = 0.0f;
    bool hasContent = false;
    std::string displayTitle;
    F32 titleX = 0.0f;
    F32 subtitleX = 0.0f;
    F32 titleFont = kTitleFont;
    Rect valueRect;
    Rect chevronRect;
    Rect detachRect;
    Rect skullRect;
    std::vector<PinLayout> pins;
    std::optional<NodeEditor::Geometry> lastGeometry;

    Box chrome;
    Box meter;
    Box outline;
    Polyline shapes;
    Polyline grip;
    Label header;
    Label texts;
    Label icons;
    Label actions;
    Box loadingBorder;
    Polyline chase;
    Box badge;
    Label badgeText;
    Box dimmer;
    TextMetrics metrics;
    bool loadingShown = false;
    struct Measured {
        U64 revision = 0;
        U64 epoch = 0;
        U64 fonts = 0;
        F32 ratio = 0.0f;
        Extent2D<F32> origin = {0.0f, 0.0f};
        Extent2D<F32> contentSize = {0.0f, 0.0f};

        bool operator==(const Measured&) const = default;
    };
    std::optional<Measured> measured;
    bool built = false;
    Callback<void()> onBuilt;

    NodeFrame() {
        rebuildChildren();
    }

    Result build(Context&) override {
        if (!std::exchange(built, true) && onBuilt) {
            onBuilt();
        }
        return Result::SUCCESS;
    }

    void rebuildChildren() {
        std::vector<Component*> order = {&chrome, &meter, &outline, &shapes};
        if (content) {
            order.push_back(content);
        }
        order.insert(order.end(), {&grip, &header, &texts, &icons, &actions, &loadingBorder, &chase, &badge, &badgeText, &dimmer});
        setChildren(order);
        showLoading(loadingShown);
    }

    void showLoading(const bool visible) {
        for (Component* part : {static_cast<Component*>(&loadingBorder), static_cast<Component*>(&chase),
                                static_cast<Component*>(&badge), static_cast<Component*>(&badgeText)}) {
            part->setVisible(visible);
        }
    }

    void apply(NodeEditor::Node next) {
        const Extent2D<F32> previousOrigin = origin;
        const Extent2D<F32> previousSize = contentSize;
        const bool changed = next != spec;
        if (next.content != content || (content && !hasChild(*content))) {
            content = next.content;
            rebuildChildren();
        }
        const bool loading = next.state == NodeState::Loading;
        dimmer.setVisible(next.emphasis == NodeEditor::Emphasis::Dimmed);
        if (loading != loadingShown) {
            loadingShown = loading;
            showLoading(loading);
        }

        const bool resizeX = HasAxis(next.resize, ResizeAxes::X);
        const bool resizeY = HasAxis(next.resize, ResizeAxes::Y);
        Extent2D<F32> wanted = next.dimensions;
        if (next.state == NodeState::Loading) {
            wanted.y = std::max(wanted.y, kLoadingMinHeight);
        }
        if (!hasRequested || wanted.x != requested.x || wanted.y != requested.y) {
            contentSize = wanted;
        }
        if (wanted.x <= 0.0f && !resizeX) {
            contentSize.x = 0.0f;
        }
        if (wanted.y <= 0.0f && !resizeY) {
            contentSize.y = 0.0f;
        }
        requested = wanted;
        hasRequested = true;

        if (next.gridPosition.has_value()) {
            if (!appliedGridPosition.has_value() ||
                appliedGridPosition->x != next.gridPosition->x ||
                appliedGridPosition->y != next.gridPosition->y) {
                origin = *next.gridPosition;
                appliedGridPosition = next.gridPosition;
            }
        } else {
            appliedGridPosition.reset();
        }

        spec = std::move(next);
        if (changed || origin != previousOrigin || contentSize != previousSize) {
            invalidate(Dirty::Layout);
        }
    }

    F32 effectiveMinimumHeight() const {
        return std::max(spec.minimumDimensions.y, minimumHeight);
    }

    void measureLayout(const Context& ctx) {
        const Measured key = {
            .revision = layoutRevision(),
            .epoch = Access::layoutEpoch(),
            .fonts = ctx.render ? ctx.render->fontRevision() : 0,
            .ratio = ctx.pixelRatio,
            .origin = origin,
            .contentSize = contentSize,
        };
        if (measured == key) {
            return;
        }
        invalidate(Dirty::Layout);
        metrics.setWindow(ctx.render);
        const F32 r = std::max(1e-3f, ctx.pixelRatio);

        const F32 width = std::max(spec.minimumDimensions.x, contentSize.x > 0.0f ? contentSize.x : spec.dimensions.x);
        contentWidth = width;
        F32 widest = width;

        F32 cursor = 0.0f;
        F32 lastBottom = 0.0f;
        bool any = false;

        displayTitle.clear();
        titleFont = spec.value.empty() ? kTitleFont : kNodeFont;
        valueRect = {};
        chevronRect = {};
        detachRect = {};
        skullRect = {};
        if (spec.header) {
            const bool hasDiagnostic = spec.state != NodeState::Normal && !spec.diagnostic.empty();
            const bool hasChevron = spec.collapsible && spec.onToggleCollapse;
            const bool hasDetach = static_cast<bool>(spec.onDetach);
            const F32 iconWidth = kNodeFont;
            const U64 iconCount = (hasChevron ? 1 : 0) + (hasDetach ? 1 : 0) + (hasDiagnostic ? 1 : 0);
            const F32 reserved = static_cast<F32>(iconCount) * (iconWidth + kTitleGap) + (iconCount > 0 ? kHeaderIconInset : 0.0f);
            if (!spec.value.empty()) {
                const F32 valueWidth = metrics.measure(Typography::MonoFont, spec.value, kNodeFont * r) / r;
                valueRect = {std::max(0.0f, width - reserved - valueWidth), 0.0f, valueWidth, kNodeFont};
            }
            const F32 titleAvail = std::max(0.0f, spec.value.empty() ? width - reserved : valueRect.x - kTitleGap);
            const F32 centerSafe = std::max(0.0f, width - 2.0f * reserved);
            const F32 titleWidth = metrics.measure(Typography::DisplaySemiboldFont, spec.title, titleFont * r) / r;
            displayTitle = spec.title;
            F32 zone = width;
            if (titleWidth > (spec.value.empty() ? centerSafe : titleAvail)) {
                if (titleWidth > titleAvail) {
                    displayTitle = metrics.ellipsize(Typography::DisplaySemiboldFont, spec.title, titleFont * r, titleAvail * r);
                }
                zone = titleAvail;
            }
            const F32 displayWidth = metrics.measure(Typography::DisplaySemiboldFont, displayTitle, titleFont * r) / r;
            titleX = spec.value.empty() ? std::max(0.0f, (zone - displayWidth) * 0.5f) : 0.0f;

            const F32 iconY = (titleFont - iconWidth) * 0.5f;
            F32 iconX = width - iconWidth - kHeaderIconInset;
            if (hasChevron) {
                chevronRect = {iconX, iconY, iconWidth, iconWidth};
                iconX -= iconWidth + kTitleGap;
            }
            if (hasDetach) {
                detachRect = {iconX, iconY, iconWidth, iconWidth};
                iconX -= iconWidth + kTitleGap;
            }
            if (hasDiagnostic) {
                skullRect = {iconX, iconY, iconWidth, iconWidth};
            }

            if (!spec.subtitle.empty()) {
                const F32 subtitleWidth = metrics.measure(Typography::DisplaySemiboldFont, spec.subtitle, kSubtitleFont * r) / r;
                subtitleX = std::max(0.0f, (width - subtitleWidth) * 0.5f);
                widest = std::max(widest, subtitleWidth);
            }
            lastBottom = spec.subtitle.empty() ? titleFont : kSubtitleTop + kSubtitleFont;
            cursor = lastBottom + NodeContentStack::Spacing;
            any = true;
        }

        pins.assign(spec.pins.size(), {});
        U64 inputs = 0;
        U64 outputs = 0;
        for (U64 i = 0; i < spec.pins.size(); ++i) {
            const auto& pin = spec.pins[i];
            if (spec.verticalPins) {
                if (pin.side == NodeEditor::Pin::Side::Default) {
                    ++(pin.isInput ? inputs : outputs);
                }
                continue;
            }
            const F32 top = any ? cursor : 0.0f;
            const F32 labelWidth = metrics.measure(Typography::MonoFont, pin.label, kNodeFont * r) / r;
            widest = std::max(widest, labelWidth);
            const F32 x = pin.isInput ? 0.0f : std::max(0.0f, width - labelWidth);
            pins[i].label = {x, top, labelWidth, kNodeFont};
            lastBottom = top + kNodeFont;
            cursor = lastBottom + NodeContentStack::Spacing;
            any = true;
        }

        hasContent = content && !content->empty();
        contentTop = hasContent ? (any ? lastBottom + content->leadingGap() : 0.0f) : lastBottom;
        F32 naturalHeight = lastBottom;
        fixedHeight = lastBottom;
        minimumHeight = lastBottom;
        contentHeight = 0.0f;
        F32 restoredHeight = naturalHeight;
        if (hasContent) {
            const auto measured = content->metrics(ctx, width * r);
            fixedHeight = contentTop + measured.fixed / r;
            minimumHeight = contentTop + measured.minimum / r;
            naturalHeight = contentTop + measured.natural / r;
            contentHeight = measured.natural / r;
            restoredHeight = fixedHeight + std::max(spec.minimumDimensions.y, measured.flexibleBasis / r);
        }

        if (HasAxis(spec.resize, ResizeAxes::Y) && spec.state != NodeState::Loading) {
            const F32 seeded = contentSize.y > 0.0f ? contentSize.y : restoredHeight;
            contentSize.y = std::max(seeded, effectiveMinimumHeight());
        }

        F32 height = naturalHeight;
        if (contentSize.y > 0.0f) {
            const F32 floor = (hasContent && content->hasFlexible()) ? minimumHeight : naturalHeight;
            height = std::max(contentSize.y, floor);
            if (hasContent) {
                contentHeight = std::max(0.0f, height - contentTop);
            }
        }
        if (spec.state == NodeState::Loading) {
            height = std::max(height, kLoadingMinHeight);
        }

        rect = {origin.x, origin.y, widest + 2.0f * kPadding, height + 2.0f * kPadding};

        U64 input = 0;
        U64 output = 0;
        for (U64 i = 0; i < pins.size(); ++i) {
            const auto& pin = spec.pins[i];
            if (spec.verticalPins) {
                if (pin.side != NodeEditor::Pin::Side::Default) {
                    const F32 middle = spec.header ? kPadding + titleFont * 0.5f : rect.height * 0.5f;
                    pins[i].center = {pin.side == NodeEditor::Pin::Side::Left ? rect.x : rect.right(), rect.y + middle};
                } else {
                    const auto count = pin.isInput ? inputs : outputs;
                    const auto slot = pin.isInput ? ++input : ++output;
                    pins[i].center = {rect.x + rect.width * slot / (count + 1), pin.isInput ? rect.y : rect.bottom()};
                }
                continue;
            }
            const F32 cy = origin.y + kPadding + pins[i].label.y + kNodeFont * 0.5f;
            pins[i].center = {pin.isInput ? rect.x : rect.right(), cy};
        }
        measured = Measured{
            .revision = layoutRevision(),
            .epoch = Access::layoutEpoch(),
            .fonts = ctx.render ? ctx.render->fontRevision() : 0,
            .ratio = ctx.pixelRatio,
            .origin = origin,
            .contentSize = contentSize,
        };
    }

    NodeEditor::Geometry geometry() const {
        return {
            .gridPosition = origin,
            .contentDimensions = {contentSize.x > 0.0f ? contentSize.x : contentWidth,
                                  contentSize.y > 0.0f ? contentSize.y : rect.height - 2.0f * kPadding},
            .dimensions = {rect.width, rect.height},
            .minimumHeight = effectiveMinimumHeight(),
            .onscreen = visible(),
        };
    }

    Rect headerGridRect(const Rect& local) const {
        return {origin.x + kPadding + local.x, origin.y + kPadding + local.y, local.width, local.height};
    }

    Rect skullGridRect() const {
        return headerGridRect(skullRect);
    }

    HeaderButton headerButtonAt(const Extent2D<F32>& mouse, bool wholeRow = false) const {
        if (chevronRect.width > 0.0f && headerGridRect(chevronRect).contains(mouse.x, mouse.y)) {
            return HeaderButton::Chevron;
        }
        if (detachRect.width > 0.0f && headerGridRect(detachRect).contains(mouse.x, mouse.y)) {
            return HeaderButton::Detach;
        }
        if (skullRect.width > 0.0f && spec.onDiagnosticClick && headerGridRect(skullRect).contains(mouse.x, mouse.y)) {
            return HeaderButton::Diagnostic;
        }
        if (wholeRow && chevronRect.width > 0.0f && mouse.y < origin.y + 2.0f * kPadding + titleFont) {
            return HeaderButton::Chevron;
        }
        return HeaderButton::None;
    }

    void pressHeaderButton(HeaderButton button) const {
        if (button == HeaderButton::Chevron && spec.onToggleCollapse) {
            spec.onToggleCollapse();
        }
        if (button == HeaderButton::Detach && spec.onDetach) {
            spec.onDetach();
        }
        if (button == HeaderButton::Diagnostic && spec.onDiagnosticClick) {
            spec.onDiagnosticClick();
        }
    }

    Rect reach(const Rect& nodePx, F32 r) const {
        const F32 side = (kPinRadius + kBorderThickness) * r;
        const F32 margin = spec.verticalPins ? side : kBorderThickness * r;
        return {nodePx.x - side, nodePx.y - margin, nodePx.width + 2.0f * side, nodePx.height + 2.0f * margin};
    }

    Rect gripHandle() const {
        const F32 size = kNodeFont * 0.9f;
        return {rect.right() - size, rect.bottom() - size, size, size};
    }

    struct Frame {
        Extent2D<F32> origin;
        F32 r = 1.0f;
        F32 scaling = 1.0f;
        F32 fringe = 1.0f;
        Rect viewport;
        bool gripHovered = false;
        bool gripActive = false;
        HeaderButton hoveredButton = HeaderButton::None;
        bool selected = false;

        bool operator==(const Frame&) const = default;
    };

    Extent2D<F32> toPx(const Frame& f, Extent2D<F32> grid) const {
        return {f.origin.x + grid.x * f.r, f.origin.y + grid.y * f.r};
    }

    Rect toPx(const Frame& f, const Rect& grid) const {
        const auto p = toPx(f, Extent2D<F32>{grid.x, grid.y});
        return {p.x, p.y, grid.width * f.r, grid.height * f.r};
    }

    void draw(const Context& ctx, const Frame& f) {
        const F32 r = f.r;
        const Rect nodePx = toPx(f, rect);
        bodyRect = nodePx;
        const Rect clipRect = f.viewport;
        const bool tinted = !spec.colorKey.empty() && spec.state == NodeState::Normal;
        const auto stateColor = ctx.color(tinted ? spec.colorKey : StateColorKey(spec.state));
        const bool highlighted = spec.emphasis == NodeEditor::Emphasis::Highlighted;
        const auto background = ctx.color("node_background");
        const auto line = tinted ? MixColor(background, stateColor, kLineTint) : stateColor;
        auto border = f.selected ? stateColor : spec.value.empty() ? line : ctx.color("border");
        if (highlighted && !f.selected) {
            border = ctx.color("info_blue");
        } else if (f.selected && !tinted) {
            border = Lighten(border, kSelectedLighten, 1.0f);
        }
        const auto pin = !tinted && spec.state == NodeState::Normal ? ctx.color("node_pin") : line;
        const auto pinColor = dimmer.visible() ? WithAlpha(pin, 1.0f - kDimOpacity) : pin;
        const F32 halfBorder = kBorderThickness * 0.5f * r;
        const F32 half = halfBorder - 0.5f * r / f.scaling;
        const bool metered = !spec.value.empty();
        const Rect shell = metered ? Snap(nodePx) : Inflate(nodePx, half);
        const F32 radius = kCornerRounding * r + (metered ? 0.0f : halfBorder);
        const F32 stroke = std::max(1.0f, std::round(highlighted || f.selected ? kBorderThickness * r : halfBorder));
        const Rect fill = Inset(shell, stroke * 0.5f);

        chrome.update({
            .instances = {{.rect = metered ? fill : shell, .backgroundColor = background}},
            .clip = clipRect,
            .cornerRadius = metered ? radius - stroke * 0.5f : radius,
            .borderWidth = metered ? 0.0f : kBorderThickness * r,
            .borderColor = border,
        });
        outline.setVisible(metered);
        outline.update({
            .instances = {{.rect = shell, .backgroundColor = WithAlpha(background, 0.0f)}},
            .clip = clipRect,
            .cornerRadius = radius,
            .borderWidth = stroke,
            .borderColor = BlendOver(background, border),
        });
        if (dimmer.visible()) {
            dimmer.update({
                .instances = {{.rect = shell, .backgroundColor = WithAlpha(background, kDimOpacity)}},
                .clip = clipRect,
                .cornerRadius = radius,
            });
            layoutChild(ctx, dimmer, clipRect);
        }

        const Extent2D<F32> gridOrigin = f.origin;
        std::vector<Polyline::Instance> shapeInstances;
        for (U64 i = 0; i < pins.size(); ++i) {
            const auto& pin = pins[i];
            if (std::ranges::any_of(pins.begin(), pins.begin() + i, [&](const auto& drawn) { return drawn.center == pin.center; })) {
                continue;
            }
            shapeInstances.push_back({
                .points = Polyline::Circle(pin.center, kPinRadius, kPinSegments),
                .color = pinColor,
                .filled = true,
            });
        }
        std::vector<Polyline::Instance> gripInstances;
        if (spec.resize != ResizeAxes::None) {
            const auto gripBase = ctx.color(f.gripActive ? "resize_grip_active"
                                            : f.gripHovered ? "resize_grip_hovered"
                                                            : "resize_grip");
            const auto gripColor = Doubled(gripBase);
            const F32 margin = kPadding * 0.5f;
            const F32 size = kNodeFont * 0.60f;
            const F32 step = size * 0.35f;
            const Extent2D<F32> corner = {rect.right() - margin, rect.bottom() - margin};
            for (int line = 0; line < 2; ++line) {
                const F32 length = size - static_cast<F32>(line) * step;
                gripInstances.push_back({
                    .points = {{corner.x - length, corner.y}, {corner.x, corner.y - length}},
                    .color = gripColor,
                    .thickness = 1.5f,
                });
            }
        }
        shapes.update({
            .instances = std::move(shapeInstances),
            .clip = clipRect,
            .origin = gridOrigin,
            .scale = r,
            .fringe = f.fringe,
        });
        grip.update({
            .instances = std::move(gripInstances),
            .clip = clipRect,
            .origin = gridOrigin,
            .scale = r,
            .fringe = f.fringe,
            .capacity = kGripCapacity,
        });

        const Extent2D<F32> top = toPx(f, Extent2D<F32>{origin.x + kPadding, origin.y + kPadding});
        std::vector<Label::Instance> headerInstances;
        std::vector<Label::Instance> textInstances;
        if (spec.header) {
            headerInstances.push_back({
                .rect = {top.x + titleX * r, top.y, std::max(0.0f, contentWidth - titleX) * r, titleFont * r},
                .str = displayTitle,
                .color = ctx.color("text_primary"),
                .fontSize = titleFont * r,
                .alignment = {0, 1},
            });
            if (!spec.subtitle.empty()) {
                headerInstances.push_back({
                    .rect = {top.x + subtitleX * r, top.y + kSubtitleTop * r,
                             std::max(1.0f, rect.width - 2.0f * kPadding - subtitleX) * r, kSubtitleFont * r},
                    .str = spec.subtitle,
                    .color = ctx.color("text_secondary"),
                    .fontSize = kSubtitleFont * r,
                    .alignment = {0, 1},
                });
            }
        }
        if (spec.header && !spec.value.empty()) {
            textInstances.push_back({
                .rect = {top.x + valueRect.x * r, top.y, valueRect.width * r, valueRect.height * r},
                .str = spec.value,
                .color = ctx.color("text_primary"),
                .fontSize = kNodeFont * r,
                .alignment = {0, 1},
            });
        }
        const F32 filled = fill.width * std::clamp(spec.meter, 0.0f, 1.0f);
        meter.update({
            .instances = {{.rect = fill, .visible = spec.header && filled >= kMeterMinWidth * r,
                           .backgroundColor = WithAlpha(ctx.color(spec.meterColorKey), kMeterTint)}},
            .clip = Intersect(clipRect, {fill.x, fill.y, filled, (2.0f * kPadding + titleFont) * r}),
            .cornerRadius = radius - stroke * 0.5f,
        });
        for (U64 i = 0; !spec.verticalPins && i < pins.size(); ++i) {
            const auto& label = pins[i].label;
            textInstances.push_back({
                .rect = {top.x + label.x * r, top.y + label.y * r, std::max(1.0f, label.width) * r, kNodeFont * r},
                .str = spec.pins[i].label,
                .color = ctx.color("text_primary"),
                .fontSize = kNodeFont * r,
                .alignment = {0, 1},
            });
        }
        header.update({
            .instances = std::move(headerInstances),
            .clip = clipRect,
            .fontName = Typography::DisplaySemiboldFont,
            .maxCharacters = 128,
            .capacity = 2,
        });
        texts.update({
            .instances = std::move(textInstances),
            .clip = clipRect,
            .fontName = Typography::MonoFont,
            .maxCharacters = 128,
            .capacity = std::max<U64>({kTextCapacity, pins.size() + 1, texts.config().capacity}),
        });

        std::vector<Label::Instance> iconInstances;
        if (chevronRect.width > 0.0f) {
            iconInstances.push_back({
                .rect = {top.x + chevronRect.x * r, top.y + chevronRect.y * r, chevronRect.width * r, chevronRect.height * r},
                .str = spec.collapsed ? ICON_FA_CHEVRON_RIGHT : ICON_FA_CHEVRON_DOWN,
                .color = ctx.color(f.hoveredButton == HeaderButton::Chevron ? "text_primary" : "text_secondary"),
                .fontSize = kNodeFont * r,
                .alignment = {1, 1},
            });
        }
        if (skullRect.width > 0.0f) {
            const auto skullColor = f.hoveredButton == HeaderButton::Diagnostic
                ? Lighten(stateColor, 0.22f, 1.0f)
                : stateColor;
            iconInstances.push_back({
                .rect = {top.x + skullRect.x * r, top.y + skullRect.y * r, skullRect.width * r, skullRect.height * r},
                .str = ICON_FA_SKULL,
                .color = skullColor,
                .fontSize = kNodeFont * r,
                .alignment = {1, 1},
            });
        }
        icons.update({
            .instances = std::move(iconInstances),
            .clip = clipRect,
            .fontName = Typography::NodeIconFont,
            .maxCharacters = 4,
            .capacity = 2,
        });

        std::vector<Label::Instance> actionInstances;
        if (detachRect.width > 0.0f) {
            actionInstances.push_back({
                .rect = {top.x + detachRect.x * r, top.y + detachRect.y * r, detachRect.width * r, detachRect.height * r},
                .str = ICON_LC_EXTERNAL_LINK,
                .color = ctx.color(f.hoveredButton == HeaderButton::Detach ? "text_primary" : "text_secondary"),
                .fontSize = kNodeFont * r,
                .alignment = {1, 1},
            });
        }
        actions.update({
            .instances = std::move(actionInstances),
            .clip = clipRect,
            .fontName = Typography::IconFont,
            .maxCharacters = 4,
            .capacity = 1,
        });

        drawLoading(ctx, f, nodePx);

        for (Component* part : {static_cast<Component*>(&chrome), static_cast<Component*>(&meter),
                                static_cast<Component*>(&outline), static_cast<Component*>(&shapes),
                                static_cast<Component*>(&grip), static_cast<Component*>(&header),
                                static_cast<Component*>(&texts), static_cast<Component*>(&icons),
                                static_cast<Component*>(&actions)}) {
            layoutChild(ctx, *part, f.viewport);
        }
        if (loadingShown) {
            for (Component* part : {static_cast<Component*>(&loadingBorder), static_cast<Component*>(&chase),
                                    static_cast<Component*>(&badge), static_cast<Component*>(&badgeText)}) {
                layoutChild(ctx, *part, f.viewport);
            }
        }

        if (hasContent) {
            const Rect contentRect = toPx(f, Rect{origin.x + kPadding, origin.y + kPadding + contentTop,
                                                  contentWidth, contentHeight});
            layoutChild(ctx, *content, contentRect, bodyRect);
        } else if (content) {
            layoutChild(ctx, *content, Rect{});
        }
    }

    I64 tooltipIndexAt(Extent2D<F32> gridPoint) const {
        const Extent2D<F32> top = {origin.x + kPadding, origin.y + kPadding};
        for (U64 i = 0; i < pins.size() && i < spec.pins.size(); ++i) {
            const Rect label = {top.x + pins[i].label.x, top.y + pins[i].label.y, pins[i].label.width, kNodeFont};
            if (spec.pins[i].tooltip && label.contains(gridPoint.x, gridPoint.y)) {
                return static_cast<I64>(i);
            }
        }
        const Rect skull = {top.x + skullRect.x, top.y + skullRect.y, skullRect.width, skullRect.height};
        if (skullRect.width > 0.0f && !spec.diagnosticPopup && spec.diagnosticTooltip && skull.contains(gridPoint.x, gridPoint.y)) {
            return static_cast<I64>(pins.size());
        }
        return -1;
    }

    std::optional<std::pair<Rect, Component*>> tooltipAt(Extent2D<F32> gridPoint) const {
        const Extent2D<F32> top = {origin.x + kPadding, origin.y + kPadding};
        for (U64 i = 0; i < pins.size() && i < spec.pins.size(); ++i) {
            const Rect label = {top.x + pins[i].label.x, top.y + pins[i].label.y, pins[i].label.width, kNodeFont};
            if (spec.pins[i].tooltip && label.contains(gridPoint.x, gridPoint.y)) {
                return std::make_pair(label, spec.pins[i].tooltip());
            }
        }
        const Rect skull = {top.x + skullRect.x, top.y + skullRect.y, skullRect.width, skullRect.height};
        if (skullRect.width > 0.0f && !spec.diagnosticPopup && spec.diagnosticTooltip && skull.contains(gridPoint.x, gridPoint.y)) {
            return std::make_pair(skull, spec.diagnosticTooltip());
        }
        return std::nullopt;
    }

    void drawLoading(const Context& ctx, const Frame& f, const Rect& nodePx) {
        const bool loading = spec.state == NodeState::Loading;
        const F32 r = f.r;
        const F32 unit = r / f.scaling;
        const auto pending = ctx.color("node_outline_pending");
        const auto highlight = Lighten(pending, 0.22f, 0.92f);

        if (!loading) {
            return;
        }
        requestFrame();

        const F32 thickness = kBorderThickness * r;
        const F32 inset = std::max(thickness * 0.5f, r);
        const Rect path = {nodePx.x + inset, nodePx.y + inset,
                           std::max(0.0f, nodePx.width - 2.0f * inset), std::max(0.0f, nodePx.height - 2.0f * inset)};
        const F32 radius = std::max(0.0f, kCornerRounding * r - inset);
        const F32 perimeter = RoundedRectPerimeter(path, radius);
        const F32 time = static_cast<F32>(ctx.time);
        const F32 pulse = 0.55f + std::sin(time * 7.0f) * 0.25f;
        const F32 halfStroke = 0.5f * unit;

        loadingBorder.update({
            .instances = {{
                .rect = {path.x - thickness * 0.5f + halfStroke, path.y - thickness * 0.5f + halfStroke,
                         path.width + thickness - 2.0f * halfStroke, path.height + thickness - 2.0f * halfStroke},
                .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f},
            }},
            .clip = f.viewport,
            .cornerRadius = radius + thickness * 0.5f,
            .borderWidth = thickness,
            .borderColor = WithAlpha(highlight, pulse * 0.45f),
        });

        std::vector<Polyline::Instance> segments;
        const F32 visibleThickness = thickness + 0.75f * r;
        const F32 glowThickness = visibleThickness + 4.0f * r;
        const F32 chaseLength = std::min(perimeter * 0.42f, 360.0f * r);
        if (perimeter > 0.0f && chaseLength > 0.0f && path.width > 0.0f && path.height > 0.0f) {
            const F32 step = std::max(2.0f * r, chaseLength / 88.0f);
            const F32 head = std::fmod(time * 320.0f * r, perimeter);
            for (F32 offset = 0.0f; offset < chaseLength; offset += step) {
                const F32 nextOffset = std::min(offset + step, chaseLength);
                const auto p0 = PointOnRoundedRect(path, radius, head - offset);
                const auto p1 = PointOnRoundedRect(path, radius, head - nextOffset);
                const F32 dx = p1.x - p0.x;
                const F32 dy = p1.y - p0.y;
                if (dx * dx + dy * dy > step * step * 4.0f) {
                    continue;
                }
                const F32 t = 1.0f - offset / chaseLength;
                const F32 alpha = t * t;
                segments.push_back({.points = {p0, p1}, .color = WithAlpha(pending, alpha * 0.45f),
                                    .thickness = glowThickness});
                segments.push_back({.points = {p0, p1}, .color = WithAlpha(pending, alpha * 0.95f),
                                    .thickness = visibleThickness});
                segments.push_back({.points = {p0, p1}, .color = WithAlpha(highlight, alpha * 0.85f),
                                    .thickness = thickness});
            }
        }
        chase.update({
            .instances = std::move(segments),
            .clip = f.viewport,
            .fringe = f.fringe,
            .capacity = kChaseCapacity,
        });

        const char* label = "LOADING";
        const F32 fontSize = Typography::FontSize * r;
        const F32 textWidth = metrics.measure(Typography::MonoBoldFont, label, fontSize);
        const F32 padX = 10.0f * r;
        const F32 padY = 5.0f * r;
        const Extent2D<F32> badgeSize = {textWidth + padX * 2.0f, fontSize + padY * 2.0f};
        const F32 clearance = 48.0f * r;
        const F32 margin = 8.0f * r;
        const F32 centered = nodePx.y + (nodePx.height - badgeSize.y) * 0.5f + 12.0f * r;
        const F32 maxY = nodePx.bottom() - badgeSize.y - margin;
        const F32 badgeY = maxY >= nodePx.y + clearance ? std::clamp(centered, nodePx.y + clearance, maxY) : centered;
        const Rect badgeRect = {nodePx.x + (nodePx.width - badgeSize.x) * 0.5f, badgeY, badgeSize.x, badgeSize.y};

        badge.update({
            .instances = {{.rect = badgeRect, .backgroundColor = WithAlpha(pending, 0.16f)}},
            .clip = f.viewport,
            .cornerRadius = 8.0f * r,
        });
        badgeText.update({
            .instances = {{
                .rect = {badgeRect.x + padX, badgeRect.y + padY, textWidth, fontSize},
                .str = label,
                .color = pending,
                .fontSize = fontSize,
                .alignment = {0, 1},
            }},
            .clip = f.viewport,
            .fontName = Typography::MonoBoldFont,
            .maxCharacters = 16,
        });
    }

    Frame current;
    Rect bodyRect;

    void place(const Frame& next) {
        if (next != current) {
            current = next;
            invalidate(Dirty::Layout);
        }
    }

    void layout(const Context& ctx) override {
        draw(ctx, current);
    }

    std::optional<SurfaceCursor> cursorAt(const Extent2D<F32>& point) const override {
        if (bodyRect.contains(point.x, point.y)) {
            return SurfaceCursor::Default;
        }
        return std::nullopt;
    }

    bool dispatch(const MouseEvent& event) {
        if (!hasContent || !content) {
            return false;
        }
        return mouseEventChildren(fromParent(event));
    }
};

struct GraphRoot : public Component {
    enum class Interaction : U8 {
        None,
        Pan,
        Node,
        Resize,
        LinkCreation,
        Content,
        Box,
    };

    NodeEditor::Config config;
    std::unordered_map<std::string, std::unique_ptr<NodeFrame>> frames;
    std::vector<std::string> depth;
    std::vector<std::string> selection;
    std::optional<std::vector<std::string>> reportedSelection;
    std::optional<std::vector<std::string>> pendingSelection;
    bool locateSelection = false;
    bool configured = false;

    Polyline grid;
    Box backgrounds;
    Label groupTitles;
    Label groupSubtitles;
    Label groupValues;
    std::vector<Rect> groupBounds;
    Curves underpasses;
    Curves links;
    Box tags;
    Label tagText;
    Label tagIcons;
    TextMetrics metrics;
    Box marquee;
    Curves wire;

    Extent2D<F32> pan = {0.0f, 0.0f};
    bool framed = false;
    std::optional<Rect> framedBounds;
    Rect framedViewport;
    F32 framedRatio = 0.0f;
    F32 ratio = 1.0f;
    F32 scaling = 1.0f;
    F32 fringe = 1.0f;
    F32 zoom = 1.0f;
    Rect viewport;
    std::optional<Extent2D<F32>> mousePx;
    bool tooltipFollowing = false;

    Interaction interaction = Interaction::None;
    bool middlePressed = false;
    std::string interactionNode;
    U8 contentButtons = 0;
    Extent2D<F32> dragStartMouse = {0.0f, 0.0f};
    Extent2D<F32> panStart = {0.0f, 0.0f};
    std::vector<std::pair<std::string, Extent2D<F32>>> dragOrigins;
    Extent2D<F32> boxStart = {0.0f, 0.0f};
    std::vector<std::string> boxBase;
    Extent2D<F32> resizeStartContent = {0.0f, 0.0f};
    Extent2D<F32> resizeStartSize = {0.0f, 0.0f};
    bool arranged = false;
    NodeEditor::PinRef linkStart;
    HeaderButton armedButton = HeaderButton::None;
    Extent2D<F32> buttonPressMouse = {0.0f, 0.0f};
    bool childOrderDirty = true;

    std::string hoveredNode;
    std::optional<NodeEditor::PinRef> hoveredPin;
    std::string hoveredLink;
    std::string clickedWire;
    Extent2D<F32> wirePoint;
    std::string resizeHoverNode;
    HeaderButton hoveredButton = HeaderButton::None;
    std::string moveTarget;

    struct LinkGeometry {
        std::string id;
        Bezier curve;
        Rect tag;
        U64 index;
        F32 leave = 1.0f;
        F32 enter = 1.0f;
        std::optional<U64> startGroup;
        std::optional<U64> endGroup;
        bool unresolved = false;
        NodeEditor::PinRef start;
        NodeEditor::PinRef end;
        NodeOverlay tooltip;
    };
    std::vector<LinkGeometry> linkGeometry;
    std::unordered_set<std::string> shownLinks;
    std::unordered_set<std::string> dismissedLinks;
    std::vector<Rect> occupied;

    GraphRoot() {
        setClipsChildren(true);
    }

    Extent2D<F32> toGrid(Extent2D<F32> px) const {
        const auto offset = panOffset();
        return {(px.x - viewport.x - offset.x) / ratio, (px.y - viewport.y - offset.y) / ratio};
    }

    Extent2D<F32> panOffset() const {
        return {std::round(pan.x * ratio), std::round(pan.y * ratio)};
    }

    Extent2D<F32> toPx(Extent2D<F32> gridPoint) const {
        return GridToPx(viewport, panOffset(), ratio, gridPoint);
    }

    NodeFrame* frameFor(const std::string& id) {
        const auto it = frames.find(id);
        return it == frames.end() ? nullptr : it->second.get();
    }

    const NodeFrame* frameFor(const std::string& id) const {
        const auto it = frames.find(id);
        return it == frames.end() ? nullptr : it->second.get();
    }

    const NodeFrame::PinLayout* pinLayout(const NodeEditor::PinRef& ref, NodeFrame** owner = nullptr) {
        auto* frame = frameFor(ref.nodeId);
        if (!frame) {
            return nullptr;
        }
        for (U64 i = 0; i < frame->spec.pins.size(); ++i) {
            const auto& pin = frame->spec.pins[i];
            if (pin.id == ref.pinId && pin.isInput == ref.isInput && i < frame->pins.size()) {
                if (owner) {
                    *owner = frame;
                }
                return &frame->pins[i];
            }
        }
        return nullptr;
    }

    void apply(NodeEditor::Config next) {
        if ((configured || next.locateSelection) && next.selectionRequest != config.selectionRequest) {
            pendingSelection = next.selection;
        }
        configured = true;
        if (next.view != config.view && next.view &&
            std::isfinite(next.view->pan.x) && std::isfinite(next.view->pan.y) &&
            std::isfinite(next.view->zoom) && next.view->zoom > 0.0f) {
            pan = next.view->pan;
            zoom = std::clamp(next.view->zoom, kZoomMin, kZoomMax);
            framed = true;
        }
        std::unordered_set<std::string> present;
        for (auto& node : next.nodes) {
            present.insert(node.id);
            auto& frame = frames[node.id];
            if (!frame) {
                frame = std::make_unique<NodeFrame>();
                frame->onBuilt = [this]() {
                    invalidate(Dirty::Layout);
                };
                depth.push_back(node.id);
                childOrderDirty = true;
            }
            frame->apply(std::move(node));
        }
        for (auto it = frames.begin(); it != frames.end();) {
            if (!present.contains(it->first)) {
                const std::string id = it->first;
                it = frames.erase(it);
                depth.erase(std::remove(depth.begin(), depth.end(), id), depth.end());
                selection.erase(std::remove(selection.begin(), selection.end(), id), selection.end());
                boxBase.erase(std::remove(boxBase.begin(), boxBase.end(), id), boxBase.end());
                if (interactionNode == id) {
                    interaction = Interaction::None;
                    interactionNode.clear();
                }
                childOrderDirty = true;
            } else {
                ++it;
            }
        }
        if (linkStart.nodeId.size() && !frames.contains(linkStart.nodeId) &&
            interaction == Interaction::LinkCreation) {
            interaction = Interaction::None;
        }
        childOrderDirty |= next.groups.empty() != config.groups.empty();
        next.nodes.clear();
        if (next != config || childOrderDirty) {
            invalidate(Dirty::Layout);
        }
        config = std::move(next);
        if (!clickedWire.empty()) {
            const auto* link = linkSpec(clickedWire);
            if (!link || !link->popup) {
                clickedWire.clear();
            }
        }
        rebuildOrder();
        applyPendingSelection();
        reportSelection();
    }

    void setSelection(std::vector<std::string> ids) {
        pendingSelection.reset();
        locateSelection = false;
        if (interaction == Interaction::Box) {
            interaction = Interaction::None;
            boxBase.clear();
        }
        selection = std::move(ids);
        raise(selection);
        invalidate(Dirty::Layout);
        reportSelection();
    }

    void applyPendingSelection() {
        if (!pendingSelection.has_value()) {
            return;
        }
        const bool present = std::all_of(pendingSelection->begin(), pendingSelection->end(), [this](const auto& id) {
            return frames.contains(id);
        });
        if (present) {
            setSelection(std::move(*pendingSelection));
            locateSelection = config.locateSelection && selection.size() == 1;
        }
    }

    void reportSelection() {
        if (!config.onSelectionChange || reportedSelection == selection) {
            return;
        }
        reportedSelection = selection;
        config.onSelectionChange(selection);
    }

    void rebuildOrder() {
        if (!childOrderDirty) {
            return;
        }
        childOrderDirty = false;
        std::vector<Component*> order = {&grid};
        if (!config.groups.empty()) {
            order.push_back(&underpasses);
            order.push_back(&backgrounds);
        }
        order.push_back(&links);
        if (!config.groups.empty()) {
            order.push_back(&groupTitles);
            order.push_back(&groupSubtitles);
            order.push_back(&groupValues);
        }
        order.push_back(&tags);
        order.push_back(&tagText);
        order.push_back(&tagIcons);
        for (const auto& id : depth) {
            if (auto* frame = frameFor(id)) {
                order.push_back(frame);
            }
        }
        order.push_back(&marquee);
        order.push_back(&wire);
        setChildren(order);
    }

    void raise(const std::vector<std::string>& ids) {
        bool changed = false;
        for (const auto& id : ids) {
            const auto it = std::find(depth.begin(), depth.end(), id);
            if (it == depth.end() || it + 1 == depth.end()) {
                continue;
            }
            depth.erase(it);
            depth.push_back(id);
            changed = true;
        }
        if (changed) {
            childOrderDirty = true;
            rebuildOrder();
        }
    }

    bool selected(const std::string& id) const {
        return std::find(selection.begin(), selection.end(), id) != selection.end();
    }

    std::string topmostNodeAt(Extent2D<F32> gridPoint) const {
        for (auto it = depth.rbegin(); it != depth.rend(); ++it) {
            const auto found = frames.find(*it);
            if (found != frames.end() && found->second->rect.contains(gridPoint)) {
                return *it;
            }
        }
        return {};
    }

    bool pinOccluded(const std::string& nodeId, Extent2D<F32> point) const {
        bool above = false;
        for (const auto& id : depth) {
            if (id == nodeId) {
                above = true;
                continue;
            }
            if (!above) {
                continue;
            }
            const auto found = frames.find(id);
            if (found != frames.end() && found->second->rect.contains(point)) {
                return true;
            }
        }
        return false;
    }

    std::optional<NodeEditor::PinRef> pinAt(Extent2D<F32> mouse) const {
        std::optional<NodeEditor::PinRef> found;
        if (config.locked) {
            return found;
        }
        F32 bestPin = (kPinHoverRadius / scaling) * (kPinHoverRadius / scaling);
        for (const auto& id : depth) {
            const auto* frame = frameFor(id);
            for (U64 i = 0; i < frame->pins.size() && i < frame->spec.pins.size(); ++i) {
                const auto& center = frame->pins[i].center;
                const F32 dx = center.x - mouse.x;
                const F32 dy = center.y - mouse.y;
                const F32 distance = dx * dx + dy * dy;
                if (distance < bestPin && !pinOccluded(id, center) && !pinOccluded(id, mouse)) {
                    bestPin = distance;
                    found = NodeEditor::PinRef{
                        .nodeId = id,
                        .pinId = frame->spec.pins[i].id,
                        .isInput = frame->spec.pins[i].isInput,
                    };
                }
            }
        }
        return found;
    }

    std::optional<SurfaceCursor> cursorOverChildren(const Extent2D<F32>& point) const override {
        if (!viewport.contains(point.x, point.y)) {
            return std::nullopt;
        }
        if (interaction != Interaction::None && interaction != Interaction::LinkCreation) {
            return std::nullopt;
        }
        const auto mouse = toGrid(point);
        const std::string topmost = topmostNodeAt(mouse);
        if (topmost.empty()) {
            if (const auto* link = linkSpec(hoveredLink); link && link->onClick) {
                return SurfaceCursor::Hand;
            }
            return std::nullopt;
        }
        const auto* frame = frameFor(topmost);
        if (frame->spec.resize != ResizeAxes::None && frame->gripHandle().contains(mouse.x, mouse.y)) {
            return SurfaceCursor::ResizeNWSE;
        }
        if (frame->headerButtonAt(mouse, config.locked) != HeaderButton::None && !pinAt(mouse).has_value()) {
            return SurfaceCursor::Hand;
        }
        return std::nullopt;
    }

    void resolveHover() {
        hoveredNode.clear();
        hoveredPin.reset();
        hoveredLink.clear();
        resizeHoverNode.clear();
        hoveredButton = HeaderButton::None;

        if (!mousePx.has_value() || !viewport.contains(mousePx->x, mousePx->y)) {
            return;
        }
        if (interaction != Interaction::None && interaction != Interaction::LinkCreation) {
            return;
        }
        const auto mouse = toGrid(*mousePx);

        hoveredPin = pinAt(mouse);

        const std::string topmost = topmostNodeAt(mouse);
        if (!topmost.empty()) {
            const auto* frame = frameFor(topmost);
            if (frame->spec.resize != ResizeAxes::None && frame->gripHandle().contains(mouse.x, mouse.y)) {
                resizeHoverNode = topmost;
            }
        }

        if (!hoveredPin.has_value()) {
            hoveredNode = topmost;
            if (!hoveredNode.empty()) {
                const auto* frame = frameFor(hoveredNode);
                hoveredButton = frame->headerButtonAt(mouse, config.locked);
            }
        }

        if (hoveredNode.empty()) {
            F32 bestLink = std::numeric_limits<F32>::max();
            const F32 hoverDistance = kLinkHoverDistance / scaling;
            for (const auto& link : linkGeometry) {
                if (hoveredPin.has_value()) {
                    if (link.start == *hoveredPin || link.end == *hoveredPin) {
                        hoveredLink = link.id;
                        break;
                    }
                    continue;
                }
                if (!link.tag.empty() && link.tag.contains(mousePx->x, mousePx->y)) {
                    hoveredLink = link.id;
                    break;
                }
                if (!BezierBounds(link.curve, hoverDistance).contains(mouse.x, mouse.y) || obscured(link, mouse)) {
                    continue;
                }
                const F32 distance = DistanceToBezier(link.curve, mouse);
                if (distance < hoverDistance && distance < bestLink) {
                    bestLink = distance;
                    hoveredLink = link.id;
                }
            }
        }
    }

    bool shouldSnap(const NodeEditor::PinRef& target) const {
        if (target.nodeId == linkStart.nodeId || target.isInput == linkStart.isInput) {
            return false;
        }
        for (const auto& link : config.links) {
            if ((link.start == linkStart && link.end == target) || (link.start == target && link.end == linkStart)) {
                return false;
            }
        }
        return true;
    }

    void zoomTo(F32 next, std::optional<Extent2D<F32>> origin = {}) {
        framed = true;
        next = std::clamp(next, kZoomMin, kZoomMax);
        if (next == zoom) {
            return;
        }
        const F32 nextRatio = ratio / zoom * next;
        if (viewport.width > 0.0f && viewport.height > 0.0f) {
            const Extent2D<F32> center = origin.value_or(
                Extent2D<F32>{viewport.x + viewport.width * 0.5f, viewport.y + viewport.height * 0.5f});
            const Extent2D<F32> anchor = {(center.x - viewport.x) / ratio - pan.x, (center.y - viewport.y) / ratio - pan.y};
            pan = {(center.x - viewport.x) / nextRatio - anchor.x, (center.y - viewport.y) / nextRatio - anchor.y};
        }
        ratio = nextRatio;
        zoom = next;
        invalidate(Dirty::Layout);
    }

    void measureGroups() {
        groupBounds.clear();
        for (const auto& group : config.groups) {
            auto& bounds = groupBounds.emplace_back();
            for (const auto& id : group.nodes) {
                const auto* node = frameFor(id);
                if (!node) {
                    continue;
                }
                bounds = bounds.empty() ? node->rect : Union(bounds, node->rect);
            }
            if (bounds.empty()) {
                continue;
            }
            bounds = Inflate(bounds, kGroupPadding);
            bounds.y -= kGroupHeader;
            bounds.height += kGroupHeader;
        }
    }

    std::optional<U64> groupOf(const std::string& id) const {
        for (U64 i = 0; i < config.groups.size(); ++i) {
            const auto& nodes = config.groups[i].nodes;
            if (std::ranges::find(nodes, id) != nodes.end()) {
                return i;
            }
        }
        return {};
    }

    bool obscured(const LinkGeometry& link, Extent2D<F32> point) const {
        if (link.leave >= link.enter) {
            return false;
        }
        for (U64 i = 0; i < groupBounds.size(); ++i) {
            if (i != link.startGroup && i != link.endGroup && groupBounds[i].contains(point)) {
                return true;
            }
        }
        return false;
    }

    std::optional<Rect> contentBounds() const {
        std::optional<Rect> bounds;
        for (const auto& id : depth) {
            const Rect& rect = frameFor(id)->rect;
            if (rect.width <= 0.0f || rect.height <= 0.0f) {
                return {};
            }
            bounds = bounds.has_value() ? Union(*bounds, rect) : rect;
        }
        for (const auto& rect : groupBounds) {
            if (!rect.empty()) {
                bounds = bounds ? Union(*bounds, rect) : rect;
            }
        }
        return bounds;
    }

    F32 gridRatio(const Context& ctx) const {
        return std::max(1e-3f, ctx.pixelRatio) * zoom * std::max(1e-3f, config.scale);
    }

    void frameContent(const Context& ctx) {
        if (framed || !config.frameOnOpen || depth.empty() || viewport.empty()) {
            return;
        }
        auto bounds = contentBounds();
        if (!bounds) {
            return;
        }
        const auto& padding = config.framePadding;
        const Rect area{Px(ctx, padding.left), Px(ctx, padding.top),
                        std::max(0.0f, viewport.width - Px(ctx, padding.left + padding.right)),
                        std::max(0.0f, viewport.height - Px(ctx, padding.top + padding.bottom))};
        if (bounds == framedBounds && area == framedViewport && ratio == framedRatio) {
            return;
        }
        if (config.fitOnOpen) {
            const F32 fit = std::min(area.width / (bounds->width + 2 * kFrameMargin),
                                     area.height / (bounds->height + 2 * kFrameMargin)) * zoom / ratio;
            const F32 next = std::clamp(std::floor(fit / kZoomStep) * kZoomStep, kMinimumOpeningZoom, 1.0f);
            if (next < zoom || (next > zoom && fit >= next + kZoomStep / 2)) {
                zoom = next;
                ratio = gridRatio(ctx);
                measureNodes(ctx);
                bounds = contentBounds();
                if (!bounds) {
                    return;
                }
            }
        }
        const auto place = [&](F32 start, F32 extent, F32 available) {
            const F32 room = available / ratio;
            const F32 margin = config.fitOnOpen ? 0.0f : kFrameMargin;
            return extent + 2.0f * margin <= room ? (room - extent) * 0.5f - start : kFrameMargin - start;
        };
        pan = {area.x / ratio + place(bounds->x, bounds->width, area.width),
               area.y / ratio + place(bounds->y, bounds->height, area.height)};
        framedBounds = bounds;
        framedViewport = area;
        framedRatio = ratio;
    }

    void reframe() {
        zoomTo(1.0f);
        framed = false;
        framedBounds.reset();
        invalidate(Dirty::Layout);
    }

    void center(Rect rect) {
        pan = {(viewport.width / ratio - rect.width) / 2 - rect.x,
               (viewport.height / ratio - rect.height) / 2 - rect.y};
        framed = true;
        locateSelection = false;
    }

    void requestCenter(Rect rect) {
        center(rect);
        invalidate(Dirty::Layout);
    }

    void zoomStep(int direction) {
        const F32 index = zoom / kZoomStep;
        const F32 next = direction > 0 ? std::floor(index + 1e-3f) + 1.0f : std::ceil(index - 1e-3f) - 1.0f;
        zoomTo(next * kZoomStep);
    }

    void autoPan(const Context& ctx) {
        if (!mousePx.has_value()) {
            return;
        }
        const bool panning = interaction == Interaction::LinkCreation || interaction == Interaction::Node ||
                             interaction == Interaction::Box;
        if (!panning || viewport.contains(mousePx->x, mousePx->y)) {
            return;
        }
        const Extent2D<F32> center = {viewport.x + viewport.width * 0.5f, viewport.y + viewport.height * 0.5f};
        Extent2D<F32> direction = {center.x - mousePx->x, center.y - mousePx->y};
        const F32 length = Length(direction);
        if (length <= 0.0f) {
            return;
        }
        direction = {direction.x / length, direction.y / length};
        requestFrame();
        const F32 delta = ctx.deltaTime * kAutoPanSpeed / scaling;
        pan.x += direction.x * delta;
        pan.y += direction.y * delta;
    }

    void updateDrags() {
        if (!mousePx.has_value()) {
            return;
        }
        if (interaction == Interaction::Pan) {
            pan = {panStart.x + (mousePx->x - dragStartMouse.x) / ratio,
                   panStart.y + (mousePx->y - dragStartMouse.y) / ratio};
            return;
        }
        const auto mouse = toGrid(*mousePx);
        if (interaction == Interaction::Node) {
            const Extent2D<F32> delta = {mouse.x - dragStartMouse.x, mouse.y - dragStartMouse.y};
            for (const auto& [id, origin] : dragOrigins) {
                if (auto* frame = frameFor(id)) {
                    frame->origin = {origin.x + delta.x, origin.y + delta.y};
                }
            }
        } else if (interaction == Interaction::Box) {
            selectInBox(mouse);
        } else if (interaction == Interaction::Resize) {
            if (auto* frame = frameFor(interactionNode)) {
                const Extent2D<F32> delta = {mouse.x - dragStartMouse.x, mouse.y - dragStartMouse.y};
                if (HasAxis(frame->spec.resize, ResizeAxes::X)) {
                    frame->contentSize.x = std::max(frame->spec.minimumDimensions.x, resizeStartContent.x + delta.x);
                }
                if (HasAxis(frame->spec.resize, ResizeAxes::Y)) {
                    frame->contentSize.y = std::max(frame->effectiveMinimumHeight(), resizeStartContent.y + delta.y);
                }
                requestCursor(SurfaceCursor::ResizeNWSE);
            }
        }
    }

    void measureNodes(const Context& ctx) {
        Context measureCtx = ctx;
        measureCtx.pixelRatio = ratio;
        measureCtx.interfaceScale = ratio / PointRatio(ctx);
        measureCtx.fontSize = kNodeFont;
        measureCtx.backdropColorKey = "node_background";
        for (const auto& id : depth) {
            frameFor(id)->measureLayout(measureCtx);
        }
        measureGroups();
    }

    Rect linkTag(const Bezier& curve, F32 width) const {
        const auto bounds = [&](Extent2D<F32> point) {
            const auto center = toPx(point);
            return Rect{center.x - width * ratio / 2, center.y - kLabelHeight * ratio / 2,
                        width * ratio, kLabelHeight * ratio};
        };
        const auto clear = [&](Rect tag) {
            const auto area = Inflate(tag, kPinRadius * ratio);
            return std::ranges::none_of(occupied, [&](const Rect& rect) { return Overlaps(rect, area); });
        };
        const Rect tag = bounds(PointOnBezier(curve, 0.5f));
        if (!Overlaps(tag, viewport) || clear(tag)) {
            return tag;
        }
        const auto points = Polyline::Bezier(curve.p0, curve.p1, curve.p2, curve.p3, kLabelSegments);
        const auto middle = kLabelSegments / 2;
        for (U64 step = 1; step < middle; ++step) {
            for (const auto index : {middle + step, middle - step}) {
                const auto candidate = bounds(points[index]);
                if (clear(candidate)) {
                    return candidate;
                }
            }
        }
        return tag;
    }

    void layout(const Context& ctx) override {
        viewport = frame();
        ratio = gridRatio(ctx);
        scaling = std::max(1e-3f, ScalingFactor(ctx));
        fringe = std::max(1e-3f, ctx.pixelRatio) / scaling;

        autoPan(ctx);
        updateDrags();
        reportSelection();
        measureNodes(ctx);
        frameContent(ctx);
        if (locateSelection && !viewport.empty() && selection.size() == 1) {
            center(frameFor(selection.front())->rect);
        }

        occupied.clear();
        for (const auto& rect : groupBounds) {
            if (rect.empty()) {
                continue;
            }
            const auto corner = toPx({rect.x, rect.y});
            occupied.push_back({corner.x, corner.y, rect.width * ratio, kGroupHeader * ratio});
        }
        for (const auto& id : depth) {
            auto* node = frameFor(id);
            const auto p = toPx(Extent2D<F32>{node->rect.x, node->rect.y});
            const Rect rect{p.x, p.y, node->rect.width * ratio, node->rect.height * ratio};
            const bool onscreen = id == interactionNode ||
                                  (interaction == Interaction::LinkCreation && id == linkStart.nodeId) ||
                                  Overlaps(node->reach(rect, ratio), viewport);
            if (onscreen && !config.groups.empty()) {
                occupied.push_back(rect);
            }
            if (node->visible() != onscreen) {
                node->setVisible(onscreen);
            }
        }

        linkGeometry.clear();
        std::unordered_set<std::string> shown;
        metrics.setWindow(ctx.render);
        for (U64 index = 0; index < config.links.size(); ++index) {
            const auto& link = config.links[index];
            NodeFrame* startFrame = nullptr;
            NodeFrame* endFrame = nullptr;
            const auto* start = pinLayout(link.start, &startFrame);
            const auto* end = pinLayout(link.end, &endFrame);
            if (!start || !end) {
                continue;
            }
            const bool pending = (startFrame->visible() && !startFrame->built) ||
                                 (endFrame->visible() && !endFrame->built);
            if (pending && !shownLinks.contains(link.id)) {
                continue;
            }
            shown.insert(link.id);
            F32 tagWidth = link.icon.empty() ? 0.0f : kLabelHeight;
            if (!link.label.empty()) {
                const F32 prefix = link.icon.empty() ? 0.0f : kLabelIcon + kLabelGap;
                tagWidth = metrics.measure(Typography::BodyBoldFont, link.label, kLabelFont * ratio) / ratio +
                           prefix + 2 * kLabelPadding;
            }
            auto curve = LinkBezier(start->center, end->center, link.start.isInput, kLinkSegmentsPerLength);
            if (startFrame->spec.verticalPins && endFrame->spec.verticalPins) {
                const auto tangent = [&](const NodeFrame& frame, Extent2D<F32> point, F32 offset) {
                    if (point.x == frame.rect.x || point.x == frame.rect.right()) {
                        const F32 direction = point.x == frame.rect.x ? -1.0f : 1.0f;
                        const F32 span = direction * (point.x == curve.p0.x ? curve.p3.x - curve.p0.x : curve.p0.x - curve.p3.x);
                        const F32 reach = tagWidth ? (tagWidth / 2 + kPinRadius) / kMidpointWeight : kGroupPadding;
                        return Extent2D<F32>{point.x + direction * std::max({kGroupPadding, reach, span / 2}), point.y};
                    }
                    return Extent2D<F32>{point.x, point.y + offset};
                };
                const F32 offset = std::min(curve.p1.x - curve.p0.x, std::abs(curve.p3.y - curve.p0.y) / 2);
                curve.p1 = tangent(*startFrame, curve.p0, offset);
                curve.p2 = tangent(*endFrame, curve.p3, -offset);
            }
            Rect tag;
            if (tagWidth) {
                tag = linkTag(curve, tagWidth);
                if (Overlaps(tag, viewport)) {
                    occupied.push_back(tag);
                }
            }
            auto startGroup = groupOf(link.start.nodeId);
            auto endGroup = groupOf(link.end.nodeId);
            if (link.start.isInput) {
                std::swap(startGroup, endGroup);
            }
            const bool crossing = startGroup != endGroup;
            const F32 leave = !crossing ? 1.0f : startGroup ? BezierExit(curve, groupBounds[*startGroup], 0.0f, 1.0f) : 0.0f;
            const F32 enter = !crossing || !endGroup ? 1.0f : BezierExit(curve, groupBounds[*endGroup], 1.0f, leave);
            linkGeometry.push_back({
                .id = link.id,
                .curve = curve,
                .tag = tag,
                .index = index,
                .leave = leave,
                .enter = enter,
                .startGroup = startGroup,
                .endGroup = endGroup,
                .unresolved = link.unresolved,
                .start = link.start,
                .end = link.end,
                .tooltip = link.tooltip,
            });
        }

        shownLinks = std::move(shown);

        drawGrid(ctx);
        drawGroups(ctx);
        resolveHover();
        drawLinks(ctx);

        const Extent2D<F32> offset = panOffset();
        const Rect localViewport = {viewport.x - offset.x, viewport.y - offset.y, viewport.width, viewport.height};

        Context nodeCtx = ctx.translated(offset);
        nodeCtx.pixelRatio = ratio;
        nodeCtx.interfaceScale = ratio / PointRatio(ctx);
        nodeCtx.fontSize = kNodeFont;
        nodeCtx.backdropColorKey = "node_background";
        for (U64 i = 0; i < depth.size(); ++i) {
            auto* frame = frameFor(depth[i]);
            if (!frame->visible()) {
                continue;
            }
            frame->place({
                .origin = {viewport.x, viewport.y},
                .r = ratio,
                .scaling = scaling,
                .fringe = fringe,
                .viewport = localViewport,
                .gripHovered = resizeHoverNode == depth[i],
                .gripActive = interaction == Interaction::Resize && interactionNode == depth[i],
                .hoveredButton = hoveredNode == depth[i] ? hoveredButton : HeaderButton::None,
                .selected = selected(depth[i]),
            });
            layoutChild(nodeCtx, *frame, localViewport);
        }

        drawInteraction(ctx);
        requestEditorCursor();
        emitGeometry();
        if (std::exchange(arranged, false) && config.onNodesArranged) {
            config.onNodesArranged();
        }

        requestDiagnosticPopups(ctx);
        requestLinkPopups(ctx);
        requestTooltips(ctx);
    }

    void requestLinkPopups(const Context& ctx) {
        std::unordered_set<std::string> dismissed;
        for (const auto& link : config.links) {
            if (!link.popup) {
                continue;
            }
            const auto found = std::ranges::find(linkGeometry, link.id, &LinkGeometry::id);
            Rect anchor;
            if (found != linkGeometry.end()) {
                anchor = found->tag;
                if (clickedWire == link.id) {
                    const auto point = toPx(wirePoint);
                    anchor = {point.x, point.y, Hairline(ctx), Hairline(ctx)};
                }
            }
            if (anchor.empty() || !Overlaps(anchor, viewport)) {
                if (link.onDismiss && !dismissedLinks.contains(link.id)) {
                    link.onDismiss();
                }
                dismissed.insert(link.id);
                continue;
            }
            RequestPopup(ctx, {
                .content = link.popup,
                .anchor = anchor,
                .placement = PopupPlacement::BelowCenter,
                .panel = true,
                .padding = kItemSpacing,
                .onDismiss = link.onDismiss,
            });
        }
        dismissedLinks = std::move(dismissed);
    }

    void requestDiagnosticPopups(const Context& ctx) {
        for (const auto& id : depth) {
            const auto* frame = frameFor(id);
            if (!frame || !frame->spec.diagnosticPopup || frame->skullRect.width <= 0.0f) {
                continue;
            }
            const Rect skull = frame->skullGridRect();
            const auto corner = toPx(Extent2D<F32>{skull.x, skull.y});
            const Rect anchor = {corner.x, corner.y, skull.width * ratio, skull.height * ratio};
            if (!frame->visible() || !Overlaps(anchor, viewport)) {
                if (frame->spec.onDiagnosticDismiss) {
                    frame->spec.onDiagnosticDismiss();
                }
                continue;
            }
            Component* popup = frame->spec.diagnosticPopup();
            if (!popup) {
                requestFrame();
                continue;
            }
            RequestPopup(ctx, {
                .content = popup,
                .anchor = anchor,
                .placement = PopupPlacement::BelowEnd,
                .panel = true,
                .maxWidth = TooltipWidth,
                .interactive = true,
                .delayed = false,
                .onDismiss = frame->spec.onDiagnosticDismiss,
                .passthrough = anchor,
            });
        }
    }

    void requestTooltips(const Context& ctx) {
        tooltipFollowing = false;
        if (interaction != Interaction::None || !mousePx.has_value() || !viewport.contains(mousePx->x, mousePx->y)) {
            return;
        }
        const auto mouse = toGrid(*mousePx);
        if (const auto* frame = frameFor(topmostNodeAt(mouse))) {
            if (const auto found = frame->tooltipAt(mouse)) {
                const auto corner = toPx(Extent2D<F32>{found->first.x, found->first.y});
                const Rect anchor = {corner.x, corner.y, found->first.width * ratio, found->first.height * ratio};
                requestTooltip(ctx, anchor, found->second);
            }
            return;
        }
        if (hoveredLink.empty() || hoveredPin.has_value()) {
            return;
        }
        for (const auto& link : linkGeometry) {
            if (link.id == hoveredLink && !link.unresolved && link.tooltip && !config.links[link.index].popup) {
                requestTooltip(ctx, {mousePx->x, mousePx->y, 1.0f, 1.0f}, link.tooltip());
                break;
            }
        }
    }

    void requestTooltip(const Context& ctx, const Rect& anchor, Component* content) {
        tooltipFollowing = true;
        if (!content) {
            requestFrame();
            return;
        }
        RequestPopup(ctx, TooltipRequest(ctx, anchor, content));
    }

    void drawGrid(const Context& ctx) {
        const F32 spacing = kGridSpacing;
        const F32 width = viewport.width / ratio;
        const F32 height = viewport.height / ratio;
        const Extent2D<F32> origin = {viewport.x + panOffset().x, viewport.y + panOffset().y};
        const F32 pixels = std::max(1.0f, std::round(ratio / scaling));
        const F32 center = std::fmod(pixels, 2.0f) * 0.5f;
        const F32 thickness = pixels / ratio;
        const auto snap = [&](F32 grid, F32 base) {
            return (std::round(base + grid * ratio) + center - base) / ratio;
        };
        const auto color = ctx.color("grid_line");
        const F32 firstX = (std::floor(-pan.x / spacing) - 1.0f) * spacing;
        const F32 lastX = (std::ceil((width - pan.x) / spacing) + 1.0f) * spacing;
        const F32 firstY = (std::floor(-pan.y / spacing) - 1.0f) * spacing;
        const F32 lastY = (std::ceil((height - pan.y) / spacing) + 1.0f) * spacing;
        std::vector<Polyline::Instance> lines;
        for (F32 x = firstX; x <= lastX; x += spacing) {
            const F32 at = snap(x, origin.x);
            lines.push_back({
                .points = {{at, firstY}, {at, lastY}},
                .color = color,
                .thickness = thickness,
            });
        }
        for (F32 y = firstY; y <= lastY; y += spacing) {
            const F32 at = snap(y, origin.y);
            lines.push_back({
                .points = {{firstX, at}, {lastX, at}},
                .color = color,
                .thickness = thickness,
            });
        }
        grid.update({
            .instances = std::move(lines),
            .clip = viewport,
            .origin = origin,
            .scale = ratio,
            .fringe = fringe,
            .capacity = kGridCapacity,
        });
        layoutChild(ctx, grid, viewport);
    }

    Curves::Instance curveInstance(const Bezier& curve, ColorRGBA<F32> color) const {
        return {
            .p0 = curve.p0,
            .p1 = curve.p1,
            .p2 = curve.p2,
            .p3 = curve.p3,
            .color = color,
            .thickness = kLinkThickness * ratio,
            .segments = curve.segments,
        };
    }

    Extent2D<F32> curveOrigin() const {
        const auto offset = panOffset();
        return {viewport.x + offset.x, viewport.y + offset.y};
    }

    void drawGroups(const Context& ctx) {
        if (config.groups.empty()) {
            return;
        }
        std::vector<Box::Instance> fills;
        std::vector<Label::Instance> titles;
        std::vector<Label::Instance> subtitles;
        std::vector<Label::Instance> values;
        const auto canvas = ctx.color("background");
        const F32 chevron = metrics.measure(Typography::NodeIconFont, ICON_FA_CHEVRON_RIGHT, kNodeFont * ratio);
        const F32 trailing = kHeaderIconInset * ratio + (kNodeFont * ratio - chevron) * 0.5f;
        for (U64 i = 0; i < config.groups.size(); ++i) {
            const auto& group = config.groups[i];
            const auto& rect = groupBounds[i];
            if (rect.empty()) {
                continue;
            }
            const auto corner = toPx({rect.x, rect.y});
            const Rect bounds = Snap({corner.x, corner.y, rect.width * ratio, rect.height * ratio});
            const auto color = ctx.color(group.colorKey);
            fills.push_back({.rect = bounds, .backgroundColor = BlendOver(canvas, WithAlpha(color, kGroupTint))});
            const F32 inset = (kGroupPadding + kPadding) * ratio;
            const Rect header{bounds.x + inset, bounds.y, std::max(0.0f, bounds.width - 2 * inset - trailing),
                              (kGroupHeader + kGroupPadding) * ratio};
            F32 room = header.width;
            if (!group.value.empty()) {
                room -= metrics.measure(Typography::MonoFont, group.value, kNodeFont * ratio) + kTitleGap * ratio;
                values.push_back({
                    .rect = header,
                    .str = group.value,
                    .color = ctx.color(group.valueColorKey),
                    .fontSize = kNodeFont * ratio,
                    .alignment = {2, 1},
                });
            }
            const auto title = metrics.ellipsize(Typography::DisplaySemiboldFont, group.title, kTitleFont * ratio,
                                                 std::max(0.0f, room));
            titles.push_back({
                .rect = header,
                .str = title,
                .color = color,
                .fontSize = kTitleFont * ratio,
                .alignment = {0, 1},
            });
            const F32 lead = metrics.measure(Typography::DisplaySemiboldFont, title, kTitleFont * ratio) + kTitleGap * ratio;
            if (!group.subtitle.empty() && room > lead) {
                subtitles.push_back({
                    .rect = {header.x + lead, header.y, room - lead, header.height},
                    .str = metrics.ellipsize(Typography::BodyFont, group.subtitle, kNodeFont * ratio, room - lead),
                    .color = ctx.color("text_secondary"),
                    .fontSize = kNodeFont * ratio,
                    .alignment = {0, 1},
                });
            }
        }
        backgrounds.update({.instances = std::move(fills), .clip = viewport, .cornerRadius = kCornerRounding * ratio,
                            .borderWidth = Hairline(ctx), .borderColor = ctx.color("border")});
        groupTitles.update({.instances = std::move(titles), .clip = viewport, .fontName = Typography::DisplaySemiboldFont});
        groupSubtitles.update({.instances = std::move(subtitles), .clip = viewport, .fontName = Typography::BodyFont});
        groupValues.update({.instances = std::move(values), .clip = viewport, .fontName = Typography::MonoFont});
        layoutChild(ctx, backgrounds, viewport);
        layoutChild(ctx, groupTitles, viewport);
        layoutChild(ctx, groupSubtitles, viewport);
        layoutChild(ctx, groupValues, viewport);
    }

    void drawLinks(const Context& ctx) {
        const auto linkColor = ctx.color("node_link");
        const auto pendingColor = ctx.color("node_outline_pending");
        const auto background = ctx.color("node_background");
        const auto badge = BlendOver(background, ctx.color(kPillFill));
        const auto textColor = ctx.color("pill_text");
        std::vector<Curves::Instance> wires;
        std::vector<Curves::Instance> hidden;
        std::vector<Box::Instance> fills;
        std::vector<Label::Instance> labels;
        std::vector<Label::Instance> icons;
        wires.reserve(linkGeometry.size());
        for (const auto& link : linkGeometry) {
            const auto& spec = config.links[link.index];
            const auto base = spec.colorKey.empty() ? linkColor : ctx.color(spec.colorKey);
            const bool hovered = spec.popup || (spec.onClick && link.id == hoveredLink);
            const auto alpha = spec.dimmed && !hovered ? 1.0f - kDimOpacity : 1.0f;
            const auto color = spec.colorKey.empty() || hovered ? base : MixColor(background, base, kLineTint);
            const auto wireColor = link.unresolved ? pendingColor : WithAlpha(color, alpha);
            if (link.leave >= link.enter) {
                wires.push_back(curveInstance(link.curve, wireColor));
            } else {
                hidden.push_back(curveInstance(BezierSlice(link.curve, link.leave, link.enter), wireColor));
                if (link.leave > 0.0f) {
                    wires.push_back(curveInstance(BezierSlice(link.curve, 0.0f, link.leave), wireColor));
                }
                if (link.enter < 1.0f) {
                    wires.push_back(curveInstance(BezierSlice(link.curve, link.enter, 1.0f), wireColor));
                }
            }
            if (!link.tag.empty()) {
                const auto fill = hovered ? BlendOver(badge, WithAlpha(base, kLabelTint)) : badge;
                fills.push_back({.rect = link.tag, .backgroundColor = fill});
                const auto& icon = spec.icon;
                const bool text = !spec.label.empty();
                Rect label = link.tag;
                if (!icon.empty()) {
                    Rect glyph = link.tag;
                    if (text) {
                        glyph.x += kLabelPadding * ratio;
                        glyph.width = kLabelIcon * ratio;
                        label.x = glyph.right() + kLabelGap * ratio;
                        label.width = link.tag.right() - kLabelPadding * ratio - label.x;
                    }
                    icons.push_back({.rect = glyph, .str = icon, .color = WithAlpha(ctx.color(spec.iconColorKey), alpha),
                                     .fontSize = kLabelIcon * ratio, .alignment = {1, 1}});
                }
                if (text) {
                    labels.push_back({.rect = label, .str = spec.label, .color = WithAlpha(textColor, alpha),
                                      .fontSize = kLabelFont * ratio, .alignment = {1, 1}});
                }
            }
        }
        if (!config.groups.empty()) {
            underpasses.setVisible(!hidden.empty());
            underpasses.update({
                .instances = std::move(hidden),
                .origin = curveOrigin(),
                .scale = ratio,
                .clip = viewport,
                .fringe = fringe,
                .capacity = kLinkCapacity,
                .maxSegments = kLinkMaxSegments,
            });
            layoutChild(ctx, underpasses, viewport);
        }
        links.update({
            .instances = std::move(wires),
            .origin = curveOrigin(),
            .scale = ratio,
            .clip = viewport,
            .fringe = fringe,
            .capacity = kLinkCapacity,
            .maxSegments = kLinkMaxSegments,
        });
        layoutChild(ctx, links, viewport);
        tags.update({
            .instances = std::move(fills),
            .clip = viewport,
            .cornerRadius = kLabelHeight * ratio / 2,
            .borderWidth = ratio,
            .borderColor = ctx.color("border"),
            .strokeFringe = true,
        });
        layoutChild(ctx, tags, viewport);
        tagText.update({.instances = std::move(labels), .clip = viewport, .fontName = Typography::BodyBoldFont});
        tagIcons.update({.instances = std::move(icons), .clip = viewport, .fontName = Typography::IconFont,
                         .maxCharacters = 4});
        layoutChild(ctx, tagText, viewport);
        layoutChild(ctx, tagIcons, viewport);
    }

    void drawMarquee(const Context& ctx) {
        std::vector<Box::Instance> instances;
        if (interaction == Interaction::Box && mousePx.has_value()) {
            const Rect box = boxRect(toGrid(*mousePx));
            const auto corner = toPx(Extent2D<F32>{box.x, box.y});
            instances.push_back({
                .rect = {corner.x, corner.y, box.width * ratio, box.height * ratio},
                .backgroundColor = WithAlpha(ctx.color("text_primary"), kMarqueeFill),
            });
        }
        marquee.update({
            .instances = std::move(instances),
            .clip = viewport,
            .borderWidth = Hairline(ctx),
            .borderColor = WithAlpha(ctx.color("text_primary"), kMarqueeBorder),
        });
        layoutChild(ctx, marquee, viewport);
    }

    void drawInteraction(const Context& ctx) {
        drawMarquee(ctx);
        std::vector<Curves::Instance> instances;
        if (interaction == Interaction::LinkCreation && mousePx.has_value()) {
            if (const auto* start = pinLayout(linkStart)) {
                Extent2D<F32> end = toGrid(*mousePx);
                if (hoveredPin.has_value() && shouldSnap(*hoveredPin)) {
                    if (const auto* target = pinLayout(*hoveredPin)) {
                        end = target->center;
                    }
                }
                auto curve = LinkBezier(start->center, end, linkStart.isInput, kLinkSegmentsPerLength);
                curve.segments = std::min<U64>(curve.segments, kLinkMaxSegments);
                instances.push_back(curveInstance(curve, ctx.color("node_link")));
            }
        }
        wire.update({
            .instances = std::move(instances),
            .origin = curveOrigin(),
            .scale = ratio,
            .clip = viewport,
            .fringe = fringe,
            .capacity = 1,
            .maxSegments = kLinkMaxSegments,
        });
        layoutChild(ctx, wire, viewport);
    }

    void emitGeometry() {
        for (const auto& id : depth) {
            auto* frame = frameFor(id);
            if (!frame->spec.onGeometryChange) {
                continue;
            }
            const auto geometry = frame->geometry();
            bool changed = !frame->lastGeometry.has_value();
            if (!changed) {
                const auto& last = *frame->lastGeometry;
                const auto near = [](F32 a, F32 b) {
                    return std::abs(a - b) <= 0.5f;
                };
                changed = !(near(last.gridPosition.x, geometry.gridPosition.x) &&
                            near(last.gridPosition.y, geometry.gridPosition.y) &&
                            near(last.contentDimensions.x, geometry.contentDimensions.x) &&
                            near(last.contentDimensions.y, geometry.contentDimensions.y) &&
                            near(last.dimensions.x, geometry.dimensions.x) &&
                            near(last.dimensions.y, geometry.dimensions.y) &&
                            near(last.minimumHeight, geometry.minimumHeight) &&
                            last.onscreen == geometry.onscreen);
            }
            if (changed) {
                frame->lastGeometry = geometry;
                frame->spec.onGeometryChange(geometry);
            }
        }
    }

    bool interactionArranged() const {
        if (interaction == Interaction::Node) {
            return std::any_of(dragOrigins.begin(), dragOrigins.end(), [this](const auto& entry) {
                const auto* frame = frameFor(entry.first);
                return frame && Moved(entry.second, frame->origin);
            });
        }
        if (interaction == Interaction::Resize) {
            const auto* frame = frameFor(interactionNode);
            return frame && Moved(resizeStartSize, frame->contentSize);
        }
        return false;
    }

    const NodeEditor::Link* linkSpec(const std::string& id) const {
        for (const auto& link : config.links) {
            if (link.id == id) {
                return &link;
            }
        }
        return nullptr;
    }

    void beginNodeDrag(const std::string& id) {
        if (!selected(id)) {
            selection = {id};
        }
        interaction = Interaction::Node;
        interactionNode = id;
        dragStartMouse = toGrid(*mousePx);
        dragOrigins.clear();
        for (const auto& selectedId : selection) {
            if (const auto* frame = frameFor(selectedId)) {
                dragOrigins.emplace_back(selectedId, frame->origin);
            }
        }
        raise(selection);
    }

    void toggleSelection(const std::string& id) {
        if (selected(id)) {
            selection.erase(std::remove(selection.begin(), selection.end(), id), selection.end());
            return;
        }
        selection.push_back(id);
        beginNodeDrag(id);
    }

    Rect boxRect(Extent2D<F32> corner) const {
        return {std::min(boxStart.x, corner.x), std::min(boxStart.y, corner.y), std::abs(corner.x - boxStart.x),
                std::abs(corner.y - boxStart.y)};
    }

    void selectInBox(Extent2D<F32> corner) {
        const Rect box = boxRect(corner);
        selection = boxBase;
        for (const auto& id : depth) {
            const auto* frame = frameFor(id);
            if (frame && !selected(id) && Overlaps(frame->rect, box)) {
                selection.push_back(id);
            }
        }
    }

    void requestEditorCursor() {
        if (interaction == Interaction::Resize) {
            requestCursor(SurfaceCursor::ResizeNWSE);
        }
    }

    struct HoverKey {
        std::string node;
        std::optional<NodeEditor::PinRef> pin;
        std::string link;
        std::string resize;
        HeaderButton button = HeaderButton::None;
        std::string tooltip;

        bool operator==(const HoverKey&) const = default;
    };

    HoverKey hoverKey() {
        resolveHover();
        HoverKey key = {
            .node = hoveredNode,
            .pin = hoveredPin,
            .link = hoveredLink,
            .resize = resizeHoverNode,
            .button = hoveredButton,
        };
        if (interaction == Interaction::None && mousePx.has_value() && viewport.contains(mousePx->x, mousePx->y)) {
            const auto mouse = toGrid(*mousePx);
            const std::string topmost = topmostNodeAt(mouse);
            if (const auto* frame = frameFor(topmost)) {
                key.tooltip = jst::fmt::format("{}:{}", topmost, frame->tooltipIndexAt(mouse));
            }
        }
        return key;
    }

    bool mouseEvent(const MouseEvent& event) override {
        if (config.overlay && interaction == Interaction::None && !middlePressed &&
            event.type != MouseEventType::Leave && event.type != MouseEventType::Cancel &&
            Access::pointerTarget(*config.overlay, event.position)) {
            if (mousePx) {
                MouseEvent leave = event;
                leave.type = MouseEventType::Leave;
                dispatchMouse(leave);
                invalidate(Dirty::Layout);
            }
            return event.type == MouseEventType::Click || event.type == MouseEventType::Scroll ||
                   event.type == MouseEventType::Zoom;
        }
        if (event.type == MouseEventType::Click || event.type == MouseEventType::Scroll) {
            framed = true;
        }
        if (event.type == MouseEventType::Click) {
            pendingSelection.reset();
        }
        const HoverKey before = hoverKey();
        const auto previous = mousePx;
        const bool handled = dispatchMouse(event);
        if (event.type != MouseEventType::Move || hoverKey() != before ||
            ((interaction != Interaction::None || tooltipFollowing) && mousePx != previous)) {
            invalidate(Dirty::Layout);
        }
        reportSelection();
        return handled;
    }

    bool dispatchMouse(const MouseEvent& event) {
        if (event.type == MouseEventType::Leave || event.type == MouseEventType::Cancel) {
            mousePx.reset();
        } else {
            mousePx = Extent2D<F32>{event.position.x, event.position.y};
        }

        switch (event.type) {
            case MouseEventType::Move: {
                if (interaction == Interaction::Content) {
                    if (auto* frame = frameFor(interactionNode)) {
                        frame->dispatch(event);
                    }
                    return true;
                }
                if (interaction == Interaction::None) {
                    const std::string topmost = topmostNodeAt(toGrid(*mousePx));
                    if (topmost != moveTarget) {
                        if (auto* previous = frameFor(moveTarget)) {
                            MouseEvent leave = event;
                            leave.type = MouseEventType::Leave;
                            previous->dispatch(leave);
                        }
                        moveTarget = topmost;
                    }
                    if (auto* frame = frameFor(topmost)) {
                        frame->dispatch(event);
                    }
                    requestEditorCursor();
                    return false;
                }
                if (armedButton != HeaderButton::None &&
                    (std::abs(mousePx->x - buttonPressMouse.x) / ratio >= kButtonDragTolerance ||
                     std::abs(mousePx->y - buttonPressMouse.y) / ratio >= kButtonDragTolerance)) {
                    armedButton = HeaderButton::None;
                }
                requestEditorCursor();
                return true;
            }
            case MouseEventType::Scroll: {
                const auto mouse = toGrid(*mousePx);
                const std::string topmost = topmostNodeAt(mouse);
                if (!topmost.empty()) {
                    return frameFor(topmost)->dispatch(event);
                }
                return false;
            }
            case MouseEventType::Zoom: {
                if (!std::isfinite(event.zoom) || event.zoom <= 0.0f) {
                    return false;
                }
                if (auto* frame = frameFor(topmostNodeAt(toGrid(*mousePx))); frame && frame->dispatch(event)) {
                    return true;
                }
                zoomTo(zoom * event.zoom, event.position);
                return true;
            }
            case MouseEventType::Leave: {
                moveTarget.clear();
                armedButton = HeaderButton::None;
                for (const auto& id : depth) {
                    frameFor(id)->dispatch(event);
                }
                return false;
            }
            case MouseEventType::Release: {
                return release(event);
            }
            case MouseEventType::Cancel: {
                cancelInteraction();
                for (const auto& id : depth) {
                    frameFor(id)->dispatch(event);
                }
                return false;
            }
            case MouseEventType::Click: {
                if (event.button == MouseButton::Right) {
                    return rightClick(event);
                }
                if (event.button == MouseButton::Middle) {
                    middlePressed = true;
                    return true;
                }
                return leftClick(event);
            }
            default:
                return false;
        }
    }

    static U8 ButtonBit(MouseButton button) {
        return static_cast<U8>(1u << static_cast<U8>(button));
    }

    bool captureContent(const MouseEvent& event) {
        if (auto* frame = frameFor(interactionNode)) {
            frame->dispatch(event);
        }
        contentButtons |= ButtonBit(event.button);
        return true;
    }

    bool rightClick(const MouseEvent& event) {
        if (interaction == Interaction::Content) {
            return captureContent(event);
        }
        const auto mouse = toGrid(*mousePx);
        const std::string topmost = topmostNodeAt(mouse);
        if (!topmost.empty()) {
            auto* frame = frameFor(topmost);
            if (frame && frame->dispatch(event)) {
                if (interaction == Interaction::None) {
                    interaction = Interaction::Content;
                    interactionNode = topmost;
                    contentButtons = ButtonBit(MouseButton::Right);
                }
            } else if (frame && frame->spec.onContextMenu) {
                frame->spec.onContextMenu();
            }
            return true;
        }
        if (config.onEditorContextMenu) {
            config.onEditorContextMenu(mouse);
        }
        return true;
    }

    bool leftClick(const MouseEvent& event) {
        if (interaction == Interaction::Content) {
            return captureContent(event);
        }
        if (interaction != Interaction::None) {
            return true;
        }
        resolveHover();
        const auto mouse = toGrid(*mousePx);
        const bool doubleClick = event.clicks >= 2;

        if (!resizeHoverNode.empty()) {
            auto* frame = frameFor(resizeHoverNode);
            interaction = Interaction::Resize;
            interactionNode = resizeHoverNode;
            dragStartMouse = mouse;
            resizeStartContent = {frame->rect.width - 2.0f * kPadding, frame->rect.height - 2.0f * kPadding};
            resizeStartSize = frame->contentSize;
            return true;
        }

        if (!hoveredLink.empty()) {
            const auto* link = linkSpec(hoveredLink);
            if (link && link->onClick) {
                const auto found = std::ranges::find(linkGeometry, link->id, &LinkGeometry::id);
                clickedWire = found != linkGeometry.end() && found->tag.contains(mousePx->x, mousePx->y) ? "" : link->id;
                wirePoint = mouse;
                link->onClick();
                return true;
            }
            if (link && hoveredPin.has_value()) {
                const auto* frame = frameFor(hoveredPin->nodeId);
                bool detach = false;
                if (frame) {
                    for (const auto& pin : frame->spec.pins) {
                        if (pin.id == hoveredPin->pinId && pin.isInput == hoveredPin->isInput) {
                            detach = pin.enableDetach;
                        }
                    }
                }
                if (detach) {
                    if (config.onLinkDestroyed) {
                        config.onLinkDestroyed(link->id);
                    }
                } else if (config.onLinkCreated) {
                    interaction = Interaction::LinkCreation;
                    linkStart = *hoveredPin;
                }
            }
            if (!hoveredPin.has_value()) {
                selection.clear();
            }
            if (doubleClick && hoveredNode.empty() && config.onEditorDoubleClick) {
                config.onEditorDoubleClick(mouse);
            }
            return true;
        }

        if (hoveredPin.has_value()) {
            if (config.onLinkCreated) {
                interaction = Interaction::LinkCreation;
                linkStart = *hoveredPin;
            }
            return true;
        }

        if (!hoveredNode.empty()) {
            auto* frame = frameFor(hoveredNode);
            if (frame->dispatch(event)) {
                interaction = Interaction::Content;
                interactionNode = hoveredNode;
                contentButtons = ButtonBit(MouseButton::Left);
                if (!config.locked) {
                    selection = {hoveredNode};
                    raise(selection);
                }
                return true;
            }
            if (!config.locked && (event.modifiers.shift || event.modifiers.control || event.modifiers.super)) {
                toggleSelection(hoveredNode);
                return true;
            }
            armedButton = hoveredButton;
            buttonPressMouse = *mousePx;
            if (!config.locked) {
                beginNodeDrag(hoveredNode);
                return true;
            }
            interactionNode = hoveredNode;
        }

        if (doubleClick && config.onEditorDoubleClick) {
            config.onEditorDoubleClick(mouse);
        }
        if (event.modifiers.shift && !config.locked) {
            interaction = Interaction::Box;
            boxStart = mouse;
            boxBase = selection;
            return true;
        }
        selection.clear();
        interaction = Interaction::Pan;
        dragStartMouse = *mousePx;
        panStart = pan;
        return true;
    }

    void cancelInteraction() {
        middlePressed = false;
        arranged = arranged || interactionArranged();
        if (interaction == Interaction::Content) {
            if (auto* frame = frameFor(interactionNode)) {
                MouseEvent cancel{};
                cancel.type = MouseEventType::Cancel;
                frame->dispatch(cancel);
            }
        }
        interaction = Interaction::None;
        interactionNode.clear();
        contentButtons = 0;
        dragOrigins.clear();
        armedButton = HeaderButton::None;
    }

    bool release(const MouseEvent& event) {
        if (event.button == MouseButton::Middle) {
            return std::exchange(middlePressed, false);
        }
        if (interaction == Interaction::Content && (contentButtons & ButtonBit(event.button)) != 0) {
            if (auto* frame = frameFor(interactionNode)) {
                frame->dispatch(event);
            }
            contentButtons &= static_cast<U8>(~ButtonBit(event.button));
            if (contentButtons == 0) {
                interaction = Interaction::None;
                interactionNode.clear();
            }
            return true;
        }
        if (event.button != MouseButton::Left || interaction == Interaction::Content) {
            for (const auto& id : depth) {
                frameFor(id)->dispatch(event);
            }
            return false;
        }

        switch (interaction) {
            case Interaction::LinkCreation: {
                resolveHover();
                if (hoveredPin.has_value() && shouldSnap(*hoveredPin) && config.onLinkCreated) {
                    config.onLinkCreated(linkStart, *hoveredPin);
                }
                break;
            }
            case Interaction::Box:
                selectInBox(toGrid(*mousePx));
                break;
            case Interaction::Pan:
            case Interaction::Node: {
                auto* frame = frameFor(interactionNode);
                if (armedButton != HeaderButton::None && mousePx.has_value() && frame) {
                    const F32 dx = std::abs(mousePx->x - buttonPressMouse.x) / ratio;
                    const F32 dy = std::abs(mousePx->y - buttonPressMouse.y) / ratio;
                    if (frame->headerButtonAt(toGrid(*mousePx), config.locked) == armedButton && dx < kButtonDragTolerance &&
                        dy < kButtonDragTolerance) {
                        frame->pressHeaderButton(armedButton);
                    }
                }
                break;
            }
            default:
                break;
        }
        armedButton = HeaderButton::None;
        arranged = arranged || interactionArranged();
        for (const auto& id : depth) {
            frameFor(id)->dispatch(event);
        }
        interactionNode.clear();
        dragOrigins.clear();
        return std::exchange(interaction, Interaction::None) != Interaction::None;
    }
};

struct NodeEditor::Impl {
    GraphRoot root;
    bool shown = false;
    Box background;
    Polyline corners;
    Box border;
    Rect bounds;
    std::optional<Rect> reportedViewport;
    std::optional<View> reportedView;

    Extent2D<F32> pointer() const {
        const auto& mouse = root.mousePx;
        const bool pointed = mouse.has_value() && bounds.contains(mouse->x, mouse->y);
        const Extent2D<F32> point = pointed ? *mouse
                                            : Extent2D<F32>{bounds.x + bounds.width * 0.5f,
                                                            bounds.y + bounds.height * 0.5f};
        return root.toGrid(point);
    }
};

NodeEditor::NodeEditor() {
    this->impl = std::make_unique<Impl>();
    setClipsChildren(true);
    addChild(impl->background);
    addChild(impl->root);
    addChild(impl->corners);
    addChild(impl->border);
}

NodeEditor::~NodeEditor() = default;

void NodeEditor::update(Config config) {
    if (config.overlay != impl->root.config.overlay || (config.overlay && !hasChild(*config.overlay))) {
        std::vector<Component*> order = {&impl->background, &impl->root, &impl->corners, &impl->border};
        if (config.overlay) {
            order.push_back(config.overlay);
        }
        setChildren(order);
    }
    impl->root.apply(std::move(config));
}

Extent2D<F32> NodeEditor::measure(const Context&, Extent2D<F32> available) {
    return {FillLength(available.x), FillLength(available.y)};
}

void NodeEditor::layout(const Context& ctx) {
    auto& root = impl->root;
    const auto& config = root.config;
    const Rect bounds = frame();
    const F32 radius = kEditorRounding * ctx.pixelRatio;

    impl->background.update({
        .instances = {{.rect = bounds, .visible = !bounds.empty(), .backgroundColor = ctx.color("background")}},
        .cornerRadius = radius,
    });
    layoutChild(ctx, impl->background, bounds);
    layoutChild(ctx, root, bounds);
    const auto backdrop = ctx.color(ctx.backdropColorKey.empty() ? "background" : ctx.backdropColorKey);
    impl->corners.update({
        .instances = Polyline::CornerMasks(bounds, radius, backdrop, backdrop),
        .clip = bounds,
        .capacity = 256,
    });
    layoutChild(ctx, impl->corners, bounds);
    impl->border.update({
        .instances = {{.rect = bounds, .visible = !bounds.empty(), .backgroundColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
        .cornerRadius = radius,
        .borderWidth = Hairline(ctx),
        .borderColor = ctx.color("border"),
        .strokeFringe = true,
    });
    layoutChild(ctx, impl->border, bounds);
    if (config.overlay) {
        layoutChild(ctx, *config.overlay, bounds);
    }

    if (config.onViewportGridChange && !bounds.empty()) {
        const auto origin = root.toGrid({bounds.x, bounds.y});
        const auto end = root.toGrid({bounds.right(), bounds.bottom()});
        const Rect viewport = {origin.x, origin.y, end.x - origin.x, end.y - origin.y};
        if (impl->reportedViewport != viewport) {
            impl->reportedViewport = viewport;
            config.onViewportGridChange(viewport);
        }
    }

    if (root.framed && config.onViewChange && !bounds.empty()) {
        const View view{.pan = root.pan, .zoom = root.zoom};
        if (impl->reportedView != view) {
            impl->reportedView = view;
            config.onViewChange(view);
        }
    }

    impl->bounds = bounds;
}

bool NodeEditor::keyEvent(const KeyEvent& event) {
    auto& root = impl->root;
    const auto& config = root.config;
    if (event.type != KeyEventType::Press || textEditorFocused()) {
        return false;
    }
    const bool initial = !event.repeat;
    if (event.key == KeyCode::Delete || event.key == KeyCode::Backspace) {
        if (!initial || AnyModifier(event.modifiers) || root.selection.empty() || !config.onDeleteShortcut) {
            return false;
        }
        config.onDeleteShortcut(root.selection);
        return true;
    }
    if (event.key == KeyCode::Escape) {
        if (initial && !AnyModifier(event.modifiers) && config.onEscapeShortcut) {
            config.onEscapeShortcut();
            return true;
        }
        if (!initial || AnyModifier(event.modifiers) ||
            (root.selection.empty() && root.interaction != GraphRoot::Interaction::Box)) {
            return false;
        }
        root.setSelection({});
        return true;
    }
    if (!(event.modifiers.control || event.modifiers.super)) {
        return false;
    }
    const auto shortcut = [&](const Callback<void(const std::vector<std::string>&)>& callback) {
        if (!initial || root.selection.empty() || !callback) {
            return false;
        }
        callback(root.selection);
        return true;
    };
    switch (event.key) {
        case KeyCode::C:
            return shortcut(config.onCopyShortcut);
        case KeyCode::X:
            return shortcut(config.onCutShortcut);
        case KeyCode::D:
            return shortcut(config.onDuplicateShortcut);
        case KeyCode::A:
            if (!initial || root.depth.empty() || config.locked) {
                return false;
            }
            root.setSelection(root.depth);
            return true;
        case KeyCode::B:
            if (!initial || root.selection.empty() || !config.onFreezeShortcut) {
                return false;
            }
            config.onFreezeShortcut(root.selection);
            return true;
        case KeyCode::V: {
            if (!initial || !config.onPasteShortcut) {
                return false;
            }
            config.onPasteShortcut(impl->pointer());
            return true;
        }
        case KeyCode::Equal:
        case KeyCode::KeypadAdd:
            root.zoomStep(1);
            return true;
        case KeyCode::Minus:
        case KeyCode::KeypadSubtract:
            root.zoomStep(-1);
            return true;
        case KeyCode::Digit0:
        case KeyCode::Keypad0:
            if (!initial) {
                return false;
            }
            root.zoomTo(1.0f);
            return true;
        default:
            return false;
    }
}

bool NodeEditor::fileDrop(const std::vector<std::string>& paths) {
    const auto& config = impl->root.config;
    if (!config.onFileDrop) {
        return false;
    }
    config.onFileDrop(paths, impl->pointer());
    return true;
}

bool NodeEditor::focusesOnClick() const {
    return true;
}

bool NodeEditor::occludes(const Extent2D<F32>& point) const {
    return frame().contains(point.x, point.y);
}

F32 NodeEditor::zoom() const {
    return impl->root.zoom;
}

bool NodeEditor::canZoom(int direction) const {
    const F32 zoom = impl->root.zoom;
    return direction > 0 ? zoom < kZoomMax - 1e-3f : zoom > kZoomMin + 1e-3f;
}

void NodeEditor::zoomStep(int direction) {
    impl->root.zoomStep(direction);
}

void NodeEditor::zoomReset() {
    impl->root.zoomTo(1.0f);
}

void NodeEditor::reframe() {
    impl->root.reframe();
}

void NodeEditor::center(Rect gridBounds) {
    impl->root.requestCenter(gridBounds);
}

void NodeEditor::stopFraming() {
    impl->root.framed = true;
}

bool NodeEditor::shown() const {
    return impl->shown;
}

void NodeEditor::wentOnscreen(U64) {
    impl->shown = true;
}

void NodeEditor::wentOffscreen(U64) {
    impl->shown = false;
}

}  // namespace Jetstream::Sakura
