#include "jetstream/render/components/annotations.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include "jetstream/render/base.hh"
#include "jetstream/render/components/text.hh"
#include "resources/shaders/annotations_shaders.hh"

namespace Jetstream::Render::Components {

namespace {

using Point = Annotations::Point;
using Screen = Annotations::Screen;

constexpr F64 kRadians = std::numbers::pi / 180.0;
constexpr F64 kEarthRadius = 6371008.8;
constexpr U64 kCurveSegments = 128;
constexpr F32 kMaxJoinSlope = 3.0f;
constexpr U64 kTextCapacity = 64;
constexpr F32 kLabelScale = 0.90f;
constexpr F32 kLabelGap = 30.0f;
constexpr F32 kViewportPadding = 6.0f;
constexpr F32 kLabelPadding = 2.5f;
constexpr F32 kLabelSeparation = 5.0f;
constexpr F32 kLeaderOpacity = 0.60f;
constexpr F32 kLeaderWidth = 1.5f;
constexpr F32 kShadowOffset = 1.25f;
constexpr F32 kShadowOpacity = 0.95f;

Point Rotate(Point p, F64 angle) {
    const auto c = std::cos(angle);
    const auto s = std::sin(angle);
    return {c * p.x - s * p.y, s * p.x + c * p.y};
}

Point GeographicOffset(Point origin, Point offset) {
    const F64 bearing = std::atan2(offset.x, -offset.y);
    const F64 distance = std::hypot(offset.x, offset.y) / kEarthRadius;
    const F64 lat = origin.y * kRadians;
    // Resolve the destination vector in the origin's meridian plane.
    // This keeps the bearing even when cos(lat) vanishes at a pole.
    const F64 east = std::sin(distance) * std::sin(bearing);
    const F64 north = std::sin(distance) * std::cos(bearing);
    const F64 radial = std::cos(distance);
    const F64 horizontal = std::cos(lat) * radial - std::sin(lat) * north;
    const F64 vertical = std::sin(lat) * radial + std::cos(lat) * north;
    const F64 next = std::atan2(vertical, std::hypot(horizontal, east));
    const F64 delta = std::atan2(east, horizontal);

    return {std::remainder(origin.x + delta / kRadians, 360.0), next / kRadians};
}

}  // namespace

std::vector<Annotations::Point> Annotations::Outline(const Entry& entry, Space space) {
    if (entry.kind == Kind::Marker) {
        return {};
    }
    if ((entry.kind == Kind::Circle || entry.kind == Kind::Ellipse) &&
        (entry.width <= 0 || entry.height <= 0)) {
        return {};
    }
    if (entry.kind == Kind::Polyline || entry.kind == Kind::Polygon) {
        auto points = entry.points;
        if (!points.empty() && entry.kind == Kind::Polygon) {
            points.push_back(points.front());
        }
        return points;
    }

    std::vector<Point> points;
    const F64 rx = entry.width * 0.5;
    const F64 ry = entry.height * 0.5;
    const auto append = [&](Point point) {
        auto p = Rotate(point, entry.rotation * kRadians);
        if (entry.kind == Kind::Box) {
            p.x += rx;
            p.y += ry;
        }
        points.push_back(space == Space::Geographic ? GeographicOffset({entry.x, entry.y}, p)
                                                   : Point{entry.x + p.x, entry.y + p.y});
    };
    if (entry.kind == Kind::Box) {
        append({-rx, -ry});
        append({rx, -ry});
        append({rx, ry});
        append({-rx, ry});
    } else {
        points.reserve(kCurveSegments + 1);
        for (U64 i = 0; i < kCurveSegments; ++i) {
            const F64 angle = 2.0 * std::numbers::pi * i / kCurveSegments;
            append({rx * std::sin(angle), -ry * std::cos(angle)});
        }
    }
    points.push_back(points.front());

    return points;
}

Annotations::Placement Annotations::PlaceLabel(Screen anchor, Screen size, Screen viewport,
                                                std::span<const LabelBox> occupied, U8 preferredDirection) {
    static constexpr std::array<Extent2D<F32>, 8> directions = {{
        {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1},
    }};
    Placement best{};
    F32 bestScore = std::numeric_limits<F32>::max();
    for (U8 i = 0; i < directions.size(); ++i) {
        const U8 direction = (preferredDirection + i) % directions.size();
        const auto d = directions[direction];
        LabelBox box{
            anchor.x + (d.x > 0 ? kLabelGap : d.x < 0 ? -kLabelGap - size.x : -size.x * 0.5f),
            anchor.y + (d.y > 0 ? kLabelGap : d.y < 0 ? -kLabelGap - size.y : -size.y * 0.5f),
            size.x, size.y,
        };
        box.x = std::clamp(box.x, kViewportPadding, std::max(kViewportPadding, viewport.x - size.x - kViewportPadding));
        box.y = std::clamp(box.y, kViewportPadding, std::max(kViewportPadding, viewport.y - size.y - kViewportPadding));
        F32 overlap = 0;
        for (const auto& other : occupied) {
            overlap += std::max(0.0f, std::min(box.x + box.width, other.x + other.width) - std::max(box.x, other.x)) *
                       std::max(0.0f, std::min(box.y + box.height, other.y + other.height) - std::max(box.y, other.y));
        }
        const F32 score = overlap * 1000 + i;
        if (score < bestScore) {
            best = {box, direction};
            bestScore = score;
        }
        if (overlap == 0) {
            break;
        }
    }

    return best;
}

struct Annotations::Impl {
    struct alignas(16) FieldUniforms {
        I32 width, height, count;
        F32 halfWidth;
        Color color;
        std::array<F32, 4> transform, globe, clip;
        std::array<F32, MaxLevels> levels;

        bool operator==(const FieldUniforms&) const = default;
    };
    static_assert(sizeof(FieldUniforms) == 80 + sizeof(F32) * MaxLevels);

    struct FieldPass {
        FieldUniforms uniforms{};
        std::shared_ptr<Buffer> buffer;
        std::shared_ptr<Program> program;
    };

    struct Batch {
        static constexpr U64 Stride = 12;
        std::vector<F32> data, uploaded;
        U64 count = 0;
        std::shared_ptr<Buffer> instances;
        std::shared_ptr<Draw> draw;
        std::shared_ptr<Program> program;

        Result create(Window* window,
                      const char* shader,
                      U64 capacity,
                      const std::shared_ptr<Buffer>& quad,
                      const std::shared_ptr<Buffer>& screen) {
            data.resize(capacity * Stride);
            {
                Buffer::Config cfg;
                cfg.size = data.size();
                cfg.target = Buffer::Target::VERTEX;
                cfg.elementByteSize = sizeof(F32);
                cfg.buffer = data.data();
                JST_CHECK(window->build(instances, cfg));
            }

            std::shared_ptr<Vertex> vertex;
            {
                Vertex::Config cfg;
                cfg.vertices = {{quad, 2}};
                cfg.instances = {{instances, Stride}};
                JST_CHECK(window->build(vertex, cfg));
            }

            {
                Draw::Config cfg;
                cfg.numberOfInstances = 0;
                cfg.buffer = vertex;
                JST_CHECK(window->build(draw, cfg));
            }

            {
                Program::Config cfg;
                cfg.draws = {draw};
                cfg.buffers = {{screen, Program::Target::VERTEX}};
                cfg.shaders = ShadersPackage[shader];
                cfg.enableAlphaBlending = true;
                JST_CHECK(window->build(program, cfg));
            }

            return Result::SUCCESS;
        }

        void append(const std::array<F32, Stride>& instance) {
            if (count >= data.size() / Stride) {
                return;
            }
            std::copy(instance.begin(), instance.end(), data.begin() + count * Stride);
            ++count;
        }

        Result present() {
            // Empty batches have no vertex upload to invalidate a retained surface.
            program->setEnabled(count != 0);
            const auto size = count * Stride;
            if (uploaded.size() == size && std::equal(uploaded.begin(), uploaded.end(), data.begin())) {
                return Result::SUCCESS;
            }
            JST_CHECK(instances->update(0, size));
            if (uploaded.size() != size) {
                JST_CHECK(draw->updateInstanceCount(count));
            }
            uploaded.assign(data.begin(), data.begin() + size);

            return Result::SUCCESS;
        }
    };

    Config config;
    View view{};
    std::shared_ptr<Buffer> screenBuffer;
    Batch strokes, markers;
    FieldPass field;
    bool showContours = false;
    std::array<F32, 4> screen{};
    std::shared_ptr<Text> text, shadow;
    std::vector<std::string> ids;
    std::vector<LabelBox> occupied;
    U64 labels = 0;
    U64 previousLabels = 0;

    Screen pixels(Screen ndc) const {
        return {(ndc.x + view.clip.x) / view.pixelSize.x, (view.clip.y - ndc.y) / view.pixelSize.y};
    }

    Screen ndc(Screen p) const {
        return {p.x * view.pixelSize.x - view.clip.x, view.clip.y - p.y * view.pixelSize.y};
    }

    bool visible(Screen p) const {
        return std::abs(p.x) <= view.clip.x && std::abs(p.y) <= view.clip.y;
    }

    // Anchor a label on the visible part of a segment when zoom has pushed
    // all of its vertices outside the plot.
    std::optional<Screen> visibleMidpoint(Screen a, Screen b) const {
        F64 first = 0;
        F64 last = 1;
        const auto intersect = [&](F64 start, F64 end, F64 limit) {
            if (start == end) {
                return std::abs(start) <= limit;
            }
            const F64 lo = (-limit - start) / (end - start);
            const F64 hi = (limit - start) / (end - start);
            first = std::max(first, std::min(lo, hi));
            last = std::min(last, std::max(lo, hi));
            return first < last;
        };
        if (!intersect(a.x, b.x, view.clip.x) || !intersect(a.y, b.y, view.clip.y)) {
            return std::nullopt;
        }

        const auto t = (first + last) * 0.5;
        return Screen{static_cast<F32>(std::lerp(a.x, b.x, t)), static_cast<F32>(std::lerp(a.y, b.y, t))};
    }

    F32 join(Screen a, Screen b, Screen c) const {
        const Screen u{(b.x - a.x) / view.pixelSize.x, (b.y - a.y) / view.pixelSize.y};
        const Screen v{(c.x - b.x) / view.pixelSize.x, (c.y - b.y) / view.pixelSize.y};
        const F32 divisor = std::hypot(u.x, u.y) * std::hypot(v.x, v.y) + u.x * v.x + u.y * v.y;
        if (divisor <= 0) {
            return 0;
        }

        return std::clamp((u.x * v.y - u.y * v.x) / divisor, -kMaxJoinSlope, kMaxJoinSlope);
    }

    void line(Screen a, Screen b, Color color, F32 width, std::optional<Screen> joins = {}) {
        const auto margin = width * 0.5f + 1;
        const auto outside = [&](F32 x, F32 y, F32 clip) {
            return (x > clip && y > clip) || (x < -clip && y < -clip);
        };
        if (outside(a.x, b.x, view.clip.x + margin * view.pixelSize.x) ||
            outside(a.y, b.y, view.clip.y + margin * view.pixelSize.y)) {
            return;
        }

        strokes.append({
            a.x, a.y, b.x, b.y, color.r, color.g, color.b, color.a,
            std::max(1.0f, width * view.scale), joins ? joins->x : 0, joins ? joins->y : 0, joins ? 1.0f : 0.0f,
        });
    }
};

Annotations::Annotations(const Config& config) : pimpl(std::make_unique<Impl>()) {
    pimpl->config = config;
}

Annotations::~Annotations() = default;

Result Annotations::create(Window* window) {
    auto& state = *pimpl;
    const auto& config = state.config;
    static F32 quad[] = {-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1};
    std::shared_ptr<Buffer> vertices;
    {
        Buffer::Config cfg;
        cfg.size = std::size(quad);
        cfg.target = Buffer::Target::VERTEX;
        cfg.elementByteSize = sizeof(F32);
        cfg.buffer = quad;
        JST_CHECK(window->build(vertices, cfg));
    }

    if (config.field) {
        auto& pass = state.field;
        {
            Buffer::Config cfg;
            cfg.size = 1;
            cfg.target = Buffer::Target::UNIFORM;
            cfg.elementByteSize = sizeof(pass.uniforms);
            cfg.buffer = &pass.uniforms;
            JST_CHECK(window->build(pass.buffer, cfg));
        }

        std::shared_ptr<Vertex> vertex;
        {
            Vertex::Config cfg;
            cfg.vertices = {{vertices, 2}};
            JST_CHECK(window->build(vertex, cfg));
        }

        std::shared_ptr<Draw> draw;
        {
            Draw::Config cfg;
            cfg.buffer = vertex;
            JST_CHECK(window->build(draw, cfg));
        }

        {
            Program::Config cfg;
            cfg.draws = {draw};
            cfg.buffers = {
                {pass.buffer, Program::Target::FRAGMENT},
                {config.field, Program::Target::FRAGMENT},
            };
            cfg.shaders = ShadersPackage["contour"];
            cfg.enableAlphaBlending = true;
            JST_CHECK(window->build(pass.program, cfg));
            pass.program->setEnabled(false);
        }
    }

    {
        Buffer::Config cfg;
        cfg.size = 1;
        cfg.target = Buffer::Target::UNIFORM;
        cfg.elementByteSize = sizeof(state.screen);
        cfg.buffer = state.screen.data();
        JST_CHECK(window->build(state.screenBuffer, cfg));
    }

    const U64 strokeCapacity = MaxEntries * (MaxPoints + 1) + config.extraLabels + config.extraStrokes;
    JST_CHECK(state.strokes.create(window, "stroke", strokeCapacity, vertices, state.screenBuffer));
    JST_CHECK(state.markers.create(window, "marker", MaxEntries + config.extraMarkers, vertices, state.screenBuffer));

    if (window->hasFont("default_mono")) {
        Text::Config labels;
        labels.font = window->font("default_mono");
        labels.maxCharacters = kTextCapacity;
        for (U64 i = 0; i < MaxEntries + config.extraLabels; ++i) {
            state.ids.push_back(jst::fmt::format("label{:04d}", i));
            labels.elements[state.ids.back()] = {.scale = 0};
        }
        JST_CHECK(window->build(state.text, labels));
        JST_CHECK(window->build(state.shadow, labels));
        JST_CHECK(window->bind(state.text));
        const auto result = window->bind(state.shadow);
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            JST_CHECK(window->unbind(state.text));
            return result;
        }
    }

    return Result::SUCCESS;
}

Result Annotations::destroy(Window* window) {
    if (pimpl->shadow) {
        JST_CHECK(window->unbind(pimpl->shadow));
    }
    if (pimpl->text) {
        JST_CHECK(window->unbind(pimpl->text));
    }
    auto config = pimpl->config;
    pimpl = std::make_unique<Impl>();
    pimpl->config = std::move(config);

    return Result::SUCCESS;
}

Result Annotations::surface(Surface::Config& surface) {
    if (pimpl->field.program) {
        surface.programs.push_back(pimpl->field.program);
    }
    surface.programs.push_back(pimpl->strokes.program);
    surface.programs.push_back(pimpl->markers.program);
    if (pimpl->shadow) {
        JST_CHECK(pimpl->shadow->surface(surface));
    }
    if (pimpl->text) {
        JST_CHECK(pimpl->text->surface(surface));
    }

    return Result::SUCCESS;
}

Result Annotations::begin(const View& view) {
    auto& state = *pimpl;
    state.view = view;
    state.strokes.count = 0;
    state.markers.count = 0;
    state.labels = 0;
    state.showContours = false;
    state.occupied.clear();
    const std::array<F32, 4> screen{view.pixelSize.x / view.scale, view.pixelSize.y / view.scale,
                                    view.clip.x, view.clip.y};
    if (state.screen != screen) {
        state.screen = screen;
        JST_CHECK(state.screenBuffer->update());
    }
    if (state.text) {
        JST_CHECK(state.text->updatePixelSize(view.pixelSize));
        JST_CHECK(state.shadow->updatePixelSize(view.pixelSize));
    }

    return Result::SUCCESS;
}

Result Annotations::contours(const Contours& style, const Raster& raster) {
    auto& state = *pimpl;
    if (style.levels.empty()) {
        return Result::SUCCESS;
    }
    const auto& [size, origin, span, globe] = raster;
    if (!state.field.program || style.levels.size() > MaxLevels ||
        !size.x || !size.y || !span.x || !span.y ||
        size.x > std::numeric_limits<I32>::max() / size.y ||
        size.x * size.y * sizeof(F32) > state.config.field->byteSize()) {
        return Result::ERROR;
    }

    state.showContours = true;
    auto& pass = state.field;
    // Choose the longitude interval nearest the camera in double precision.
    // Wrapping the split texel coordinate later can shift the whole grid.
    F64 left = origin.x;
    if (globe[2] > 0) {
        left -= 360.0 * std::round((left + span.x * 0.5) / 360.0);
    }
    // Split the texel position at the view center so a subpixel displacement
    // can survive even when a single grid cell spans the entire screen.
    const Point anchor{-left * size.x / span.x - 0.5, -origin.y * size.y / span.y - 0.5};
    const Screen high{static_cast<F32>(anchor.x), static_cast<F32>(anchor.y)};
    Impl::FieldUniforms field{
        .width = static_cast<I32>(size.x),
        .height = static_cast<I32>(size.y),
        .count = static_cast<I32>(style.levels.size()),
        .halfWidth = std::max(1.0f, style.stroke * state.view.scale) * 0.5f,
        .color = style.color,
        .transform = {high.x, high.y, static_cast<F32>(span.x), static_cast<F32>(span.y)},
        .globe = globe,
        .clip = {state.view.clip.x, state.view.clip.y,
                 static_cast<F32>(anchor.x - high.x), static_cast<F32>(anchor.y - high.y)},
    };
    std::copy(style.levels.begin(), style.levels.end(), field.levels.begin());
    if (pass.uniforms != field) {
        pass.uniforms = field;
        JST_CHECK(pass.buffer->update());
    }

    return Result::SUCCESS;
}

void Annotations::reserveMarker(Screen position, F32 radius) {
    const auto p = pimpl->pixels(position);
    pimpl->occupied.push_back({p.x - radius, p.y - radius, 2 * radius, 2 * radius});
}

void Annotations::marker(Screen position, Symbol symbol, Color color, F32 radius, F32 heading, F32 stroke) {
    auto& state = *pimpl;
    const F32 scale = state.view.scale;
    const F32 width = stroke > 0 ? std::max(1.0f, stroke * scale) : 0.0f;
    state.markers.append({
        position.x, position.y, radius * scale, heading,
        color.r, color.g, color.b, color.a,
        static_cast<F32>(symbol), width, scale, 0,
    });
}

Result Annotations::label(const std::string& fill, Screen position, Color color, U8& preferred) {
    auto& state = *pimpl;
    if (!state.text || fill.empty() || state.labels == state.ids.size() || !state.visible(position)) {
        return Result::SUCCESS;
    }
    const auto pixel = state.view.pixelSize;
    const Screen viewport{2 * state.view.clip.x / pixel.x, 2 * state.view.clip.y / pixel.y};
    const auto lines = 1 + std::count(fill.begin(), fill.end(), '\n');
    const Screen size{
        state.text->advance(fill, kLabelScale) + 2 * kLabelPadding,
        state.text->lineHeight(kLabelScale) * lines + 2 * kLabelPadding,
    };
    if (size.x + 2 * kViewportPadding > viewport.x || size.y + 2 * kViewportPadding > viewport.y) {
        return Result::SUCCESS;
    }

    const auto anchor = state.pixels(position);
    const auto placement = PlaceLabel(anchor, size, viewport, state.occupied, preferred);
    preferred = placement.direction;
    const auto& box = placement.box;
    state.occupied.push_back({
        box.x - kLabelSeparation,
        box.y - kLabelSeparation,
        box.width + 2 * kLabelSeparation,
        box.height + 2 * kLabelSeparation,
    });

    const auto end = state.ndc({std::clamp(anchor.x, box.x, box.x + box.width),
                                std::clamp(anchor.y, box.y, box.y + box.height)});
    state.line(position, end, {color.r, color.g, color.b, color.a * kLeaderOpacity}, kLeaderWidth);
    const auto& id = state.ids[state.labels++];
    Text::ElementConfig element;
    element.fill = fill;
    element.scale = kLabelScale;
    element.position = state.ndc({box.x + kLabelPadding, box.y + kLabelPadding});
    element.color = color;
    JST_CHECK(state.text->update(id, element));
    element.position.x += pixel.x * kShadowOffset;
    element.position.y -= pixel.y * kShadowOffset;
    element.color = Color{0, 0, 0, color.a * kShadowOpacity};
    JST_CHECK(state.shadow->update(id, element));

    return Result::SUCCESS;
}

Result Annotations::draw(std::span<const Entry> entries, const Project& project, Space space,
                         const ProjectSegment& projectSegment) {
    auto& state = *pimpl;
    for (const auto& entry : entries) {
        if (entry.kind != Kind::Marker || !entry.color.a) {
            continue;
        }
        if (const auto center = project({entry.x, entry.y}); center && state.visible(*center)) {
            reserveMarker(*center, entry.size * 0.5f);
        }
    }
    for (const auto& entry : entries) {
        if (!entry.color.a) {
            continue;
        }
        std::optional<Screen> anchor;
        if (entry.kind == Kind::Marker) {
            anchor = project({entry.x, entry.y});
            if (anchor) {
                marker(*anchor, entry.symbol, entry.color, entry.size * 0.5f,
                       static_cast<F32>(entry.rotation * kRadians), entry.stroke);
            }
        } else {
            const auto outline = Outline(entry, space);
            std::vector<std::optional<Screen>> path;
            path.reserve(outline.size());
            for (const auto& point : outline) {
                const auto p = project(point);
                path.push_back(p);
                if (p && state.visible(*p) && (!anchor || p->y > anchor->y)) {
                    anchor = p;
                }
            }
            const bool closed = entry.kind != Kind::Polyline;
            for (U64 i = 1; i < path.size(); ++i) {
                Screen a, b;
                if (path[i - 1] && path[i]) {
                    a = *path[i - 1];
                    b = *path[i];
                } else if (!projectSegment || !projectSegment(outline[i - 1], outline[i], a, b)) {
                    continue;
                }
                if (a == b) {
                    continue;
                }
                if (!anchor && !entry.label.empty()) {
                    anchor = state.visibleMidpoint(a, b);
                }
                const auto& prev = path[i > 1 ? i - 2 : (closed ? path.size() - 2 : 0)];
                const auto& next = path[i + 1 < path.size() ? i + 1 : (closed ? 1 : i)];
                const Screen joins{prev && path[i - 1] ? state.join(*prev, a, b) : 0,
                                   next && path[i] ? -state.join(a, b, *next) : 0};
                state.line(a, b, entry.color, entry.stroke, joins);
            }
        }
        if (anchor && !entry.label.empty()) {
            U8 preferred = entry.kind == Kind::Marker ? 0 : 7;
            JST_CHECK(label(entry.label, *anchor, entry.color, preferred));
        }
    }

    return Result::SUCCESS;
}

Result Annotations::present() {
    auto& state = *pimpl;
    if (state.field.program) {
        state.field.program->setEnabled(state.showContours);
    }
    JST_CHECK(state.strokes.present());
    JST_CHECK(state.markers.present());
    if (state.text) {
        for (U64 i = state.labels; i < state.previousLabels; ++i) {
            JST_CHECK(state.text->update(state.ids[i], {.scale = 0}));
            JST_CHECK(state.shadow->update(state.ids[i], {.scale = 0}));
        }
        state.previousLabels = state.labels;
        JST_CHECK(state.shadow->present());
        JST_CHECK(state.text->present());
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream::Render::Components
