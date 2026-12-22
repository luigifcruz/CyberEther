#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_TIMING_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_TIMING_HH

#include "jetstream/render/sakura/base.hh"

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace Jetstream {

struct FlowgraphTiming {
    static constexpr F32 Width = 560.0f;

    struct Reading {
        std::string label;
        std::string value;

        bool operator==(const Reading&) const = default;
    };

    struct Segment {
        std::string title;
        std::string subtitle;
        std::string value;
        std::string colorKey;
        bool saturated = false;
    };

    struct Node {
        std::string id;
        U64 segment = 0;
        std::string title;
        std::string value;
        F32 meter = 0.0f;
        bool settled = false;
        bool expanded = false;
        Sakura::NodeTree::Config tree;
        std::vector<Reading> readings;
        std::string note;
    };

    struct Link {
        std::string id;
        U64 from = 0;
        U64 to = 0;
        std::string label;
        std::string icon;
        std::string note;
        Sakura::Callback<std::vector<Reading>()> readings;
    };

    struct Config {
        std::string id;
        U64 session = 0;
        std::string cycle;
        std::string unit;
        bool saturated = false;
        std::string unlisted;
        std::string search;
        std::string empty;
        std::vector<Segment> segments;
        std::vector<Node> nodes;
        std::vector<Link> links;
        std::vector<std::string> matches;
        std::vector<Reading> totals;
        Sakura::Callback<void(const std::string&)> onSearchChange;
        Sakura::Callback<void(const std::string&)> onToggle;
        Sakura::Callback<void()> onCopy;
        Sakura::Callback<void()> onClose;
    };

    void update(Config config);
    Sakura::Component& component();
    const std::string& id() const;
    Sakura::Callback<void()> closeCallback() const;

 private:
    static constexpr F32 WideWidth = 820.0f;
    static constexpr F32 NodeWidth = 248.0f;
    static constexpr F32 NodeFramePadding = 16.0f;
    static constexpr F32 CollapsedNodeHeight = 32.0f;
    static constexpr F32 TreeMaxHeight = 192.0f;
    static constexpr F32 RowGap = 24.0f;
    static constexpr F32 BadgeGap = 40.0f;
    static constexpr F32 ColumnGap = 112.0f;
    static constexpr F32 SegmentGap = 104.0f;
    static constexpr F32 LinkDetailsWidth = 176.0f;
    static constexpr F32 SearchWidth = 278.0f;
    static constexpr F32 SummaryOpenWidth = 232.0f;
    static constexpr F32 SummaryHeight = 40.0f;
    static constexpr F32 SummaryBorder = 1.0f;
    static constexpr F64 SummaryTransition = 0.25;
    static constexpr const char* SaturatedColor = "gallery_amber";

    struct Fields {
        struct Field {
            Sakura::Text label;
            Sakura::Text value;
            Sakura::Stack row;
        };

        std::vector<std::unique_ptr<Field>> fields;
        Sakura::Stack list;

        void update(const std::vector<Reading>& data);
    };

    struct Slot {
        U64 column = 0;
        U64 row = 0;
    };

    struct NodeView {
        Sakura::NodeContentStack content;
        Fields fields;
        Sakura::NodeTree tree;
        Sakura::Text note;
        Sakura::NodeEditor::Geometry geometry;
        bool badged = false;

        void update(const Node& node);
    };

    void updateEditor(Sakura::Padding framePadding);
    void updateLinks(Sakura::NodeEditor::Config& graph, const std::vector<Slot>& slots);
    void updateLinkPopup(const Link& link);
    Sakura::Padding updateControls();
    std::vector<Slot> arrange(std::vector<Sakura::NodeEditor::Node>& nodes);
    void revealDetails(const std::string& id, Rect bounds, F32 previousHeight, F32 bottom);

    Config config;
    std::unordered_map<std::string, NodeView> views;
    std::string activeLink;
    Fields linkFields;
    Sakura::Text linkNote;
    Sakura::Stack linkDetails;
    Sakura::Div linkPopup;
    Sakura::NodeEditor editor;
    Rect viewport;
    F32 viewportWidth = Width;
    F32 viewportHeight = 0.0f;
    std::string reveal;
    std::optional<Rect> revealBounds;
    Sakura::Overlay controls;
    Sakura::PillStepper zoom;
    Sakura::PillInput search;
    Sakura::PillIconButton copy;
    Sakura::Spacer toolsSpacer;
    Sakura::Stack tools;
    Sakura::Text cycle;
    Sakura::Text unit;
    Sakura::Spacer headlineLead;
    Sakura::Spacer unitGap;
    Sakura::Spacer headlineTail;
    Sakura::Stack headline;
    Sakura::Div header;
    Sakura::Divider divider;
    Fields totals;
    Sakura::Text unlisted;
    Sakura::Stack details;
    Sakura::ScrollArea scroll;
    Sakura::Div body;
    Sakura::Stack expansion;
    Sakura::Reveal unfold;
    Sakura::Stack sections;
    Sakura::Div summary;
    Sakura::Text empty;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_FLOWGRAPH_TIMING_HH
