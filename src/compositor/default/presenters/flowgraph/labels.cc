#include "labels.hh"

#include <cctype>

namespace Jetstream {

std::string MakeFlowgraphTitle(const std::string& flowgraphId,
                               const std::shared_ptr<Flowgraph>& flowgraph) {
    if (flowgraph && !flowgraph->title().empty()) {
        return flowgraph->title();
    }
    return flowgraphId;
}

std::string MakeSurfaceLabel(const std::string& surfaceId, U64 providerCount, U64 manifestCount) {
    if (providerCount == 1 && manifestCount == 1) {
        return {};
    }
    if (surfaceId.starts_with('_') || surfaceId.ends_with('_') || surfaceId.find("__") != std::string::npos ||
        surfaceId.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_:-") != std::string::npos) {
        return jst::fmt::format("'{}'", surfaceId);
    }

    std::string label = surfaceId;
    bool start = true;
    for (auto& letter : label) {
        if (letter == '_') {
            letter = ' ';
        } else if (start) {
            letter = static_cast<char>(std::toupper(static_cast<unsigned char>(letter)));
        }
        start = letter == ' ' || letter == ':';
    }
    return label;
}

std::string MakeSurfaceTileTitle(const std::string& blockName,
                                 const std::string& blockTitle,
                                 const std::string& surfaceLabel) {
    const std::string title = blockTitle.empty() ? blockName : blockTitle;
    if (!surfaceLabel.empty()) {
        return jst::fmt::format("{} / {} ({})", title, surfaceLabel, blockName);
    }
    return jst::fmt::format("{} ({})", title, blockName);
}

std::string MakeConfigTileTitle(const std::string& blockName, const std::string& blockTitle) {
    const std::string title = blockTitle.empty() ? blockName : blockTitle;
    return jst::fmt::format("{} Controls ({})", title, blockName);
}

std::string MakeDocumentationTileTitle(const std::string& blockName, const std::string& blockTitle) {
    const std::string title = blockTitle.empty() ? blockName : blockTitle;
    return jst::fmt::format("{} Documentation ({})", title, blockName);
}

std::string MakeEditorPaneId(const std::string& flowgraphId) {
    return "editor:" + flowgraphId;
}

std::string MakeFlowgraphLayoutGroup(const std::string& flowgraphId) {
    return "layout:" + flowgraphId;
}

}  // namespace Jetstream
