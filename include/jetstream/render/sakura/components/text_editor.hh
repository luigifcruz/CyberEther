#ifndef JETSTREAM_RENDER_SAKURA_TEXT_EDITOR_HH
#define JETSTREAM_RENDER_SAKURA_TEXT_EDITOR_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/render/sakura/typography.hh>
#include <jetstream/render/sakura/components/text_grid.hh>
#include <jetstream/types.hh>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream::Sakura {

struct TextEditor : public Component {
    enum class Language : U8 {
        Python,
        Markdown,
        Yaml,
        Plain,
        Samurai,
    };

    struct Config {
        std::string id;
        std::string value;
        F32 fontSize = Typography::FontSize;
        F32 lineHeight = Typography::CodeLineHeight;
        std::string fontName = Typography::MonoFont;
        bool monospace = true;
        bool lineNumbers = true;
        bool showActiveLine = false;
        std::optional<U64> errorLine;
        TextGrid::Wrap wrap = TextGrid::Wrap::None;
        bool scrollPastEnd = true;
        std::optional<Padding> padding;
        Language language = Language::Python;
        std::string backgroundColorKey = "transparent";
        std::string textColorKey = "text_primary";
        std::string lineNumberColorKey = "editor_line_number";
        std::string gutterSeparatorColorKey = "editor_gutter_separator";
        std::string selectionColorKey = "editor_selection";
        std::string selectionMatchColorKey = "editor_selection_match";
        std::string activeLineColorKey = "editor_active_line";
        std::string errorLineColorKey = "banner_error_bg";
        std::string errorLineNumberColorKey = "callout_error";
        std::string cursorColorKey = "editor_cursor";
        std::string scrollbarTrackColorKey = "editor_scrollbar_track";
        std::string scrollbarThumbColorKey = "editor_scrollbar_thumb";
        std::vector<std::string> styleColorKeys = {"editor_comment", "editor_keyword", "editor_string", "editor_constant",
                                                   "editor_function", "editor_type", "editor_constant",
                                                   "editor_keyword", "editor_type"};
        std::vector<std::string> styleFonts;
        std::vector<std::string> styleBackgroundColorKeys;
        std::vector<F32> styleScales;
        Callback<void(std::string)> onChange;
        Callback<void(std::string)> onSubmit;

        bool operator==(const Config&) const = default;
    };

    TextEditor();
    ~TextEditor();

    void update(Config config);
    const TextGrid::Metrics& metrics() const;

 protected:
    Extent2D<F32> measure(const Context& ctx, Extent2D<F32> available) override;
    void layout(const Context& ctx) override;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Jetstream::Sakura

#endif  // JETSTREAM_RENDER_SAKURA_TEXT_EDITOR_HH
