#include "text_metrics.hh"

#include <jetstream/render/sakura/typography.hh>

namespace Jetstream::Sakura {

Render::Components::Text* TextMetrics::label(const std::string& fontName) {
    if (!window) {
        return nullptr;
    }

    std::string resolved = fontName.empty() ? std::string(Typography::MonoFont) : fontName;
    if (!window->hasFont(resolved)) {
        if (!window->hasFont(Typography::MonoFont)) {
            return nullptr;
        }
        resolved = Typography::MonoFont;
    }

    auto it = labels.find(resolved);
    if (it != labels.end()) {
        return it->second.get();
    }

    Render::Components::Text::Config config;
    config.maxCharacters = 1;
    config.font = window->font(resolved);
    auto inserted = labels.emplace(resolved, std::make_unique<Render::Components::Text>(config)).first;
    return inserted->second.get();
}

F32 TextMetrics::measure(const std::string& fontName, const std::string& value, F32 fontSize) {
    auto* text = label(fontName);
    if (!text) {
        return 0.0f;
    }
    const auto nameSize = fontName.size();
    const auto* font = text->getConfig().font.get();
    std::string key(reinterpret_cast<const char*>(&nameSize), sizeof(nameSize));
    key += fontName;
    key.append(reinterpret_cast<const char*>(&fontSize), sizeof(fontSize));
    key.append(reinterpret_cast<const char*>(&font), sizeof(font));
    key += value;
    if (const auto it = widths.find(key); it != widths.end()) {
        return it->second;
    }
    const F32 width = text->advance(value, scale(*text, fontSize));
    if (widths.size() >= kWidthCacheCapacity) {
        widths.clear();
    }
    widths.emplace(std::move(key), width);
    return width;
}

std::string TextMetrics::ellipsize(const std::string& fontName, const std::string& text, F32 fontSize, F32 width) {
    if (text.empty() || measure(fontName, text, fontSize) <= width) {
        return text;
    }
    const F32 budget = std::max(0.0f, width - measure(fontName, "...", fontSize));
    const auto steps = advances(fontName, text, fontSize);
    F32 used = 0.0f;
    U64 cut = 0;
    while (cut < text.size() && cut < steps.size() && used + steps[cut] <= budget) {
        used += steps[cut];
        ++cut;
    }
    while (cut > 0 && cut < text.size() && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) {
        --cut;
    }
    return text.substr(0, cut) + "...";
}

std::vector<std::string> TextMetrics::Wrap(const std::string& text, F32 width,
                                           const std::function<F32(const std::string&)>& measure) {
    const auto trimmed = [](std::string value) {
        while (!value.empty() && value.back() == ' ') {
            value.pop_back();
        }
        return value;
    };
    const auto fits = [&](const std::string& value) {
        return measure(trimmed(value)) <= width;
    };
    std::vector<std::string> lines;
    U64 start = 0;
    while (true) {
        const U64 end = std::min<U64>(text.find('\n', start), text.size());
        const std::string paragraph = text.substr(start, end - start);
        std::string current;
        U64 cursor = 0;
        while (cursor < paragraph.size()) {
            const U64 space = paragraph.find(' ', cursor);
            const U64 wordEnd = space == std::string::npos ? paragraph.size() : space + 1;
            const std::string word = paragraph.substr(cursor, wordEnd - cursor);
            cursor = wordEnd;
            if (!current.empty() && !fits(current + word)) {
                lines.push_back(trimmed(current));
                current.clear();
            }
            if (!current.empty() || fits(word)) {
                current += word;
                continue;
            }
            U64 index = 0;
            while (index < word.size()) {
                const U8 lead = static_cast<U8>(word[index]);
                const U64 length = lead < 0x80 ? 1 : (lead >> 5) == 0x6 ? 2 : (lead >> 4) == 0xE ? 3 : 4;
                const std::string glyph = word.substr(index, length);
                if (!current.empty() && !fits(current + glyph)) {
                    lines.push_back(trimmed(current));
                    current.clear();
                }
                current += glyph;
                index += length;
            }
        }
        lines.push_back(trimmed(current));
        if (end >= text.size()) {
            break;
        }
        start = end + 1;
    }
    return lines;
}

}  // namespace Jetstream::Sakura
