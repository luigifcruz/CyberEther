#include "qr.hh"

#include "jetstream/config.hh"

#if defined(JETSTREAM_LOADER_QRENCODE_AVAILABLE)
#include <qrencode.h>
#endif

#include <algorithm>
#include <memory>

namespace Jetstream {

namespace {

constexpr I64 kPadding = 2;
constexpr I64 kMaxTerminalInner = 4096;
constexpr U64 kMaxQrBinaryBytes = 2953;

}  // namespace

void Qr::encode(const std::string& value) {
    if (value.empty() || value.size() > kMaxQrBinaryBytes) {
        text.clear();
        data.clear();
        width = 0;
        return;
    }
    if (text == value) {
        return;
    }
    text = value;
    data.clear();
    width = 0;
#if defined(JETSTREAM_LOADER_QRENCODE_AVAILABLE)
    std::unique_ptr<QRcode, decltype(&QRcode_free)> qr(
        QRcode_encodeData(static_cast<int>(text.size()),
                          reinterpret_cast<const unsigned char*>(text.data()),
                          0,
                          QR_ECLEVEL_L),
        QRcode_free);
    if (!qr || qr->width <= 0) {
        text.clear();
        return;
    }
    width = qr->width;
    data.resize(static_cast<U64>(width) * static_cast<U64>(width));
    for (U64 index = 0; index < data.size(); ++index) {
        data[index] = qr->data[index] & 1;
    }
#else
    text.clear();
#endif
}

std::string Qr::format(const Terminal& terminal) const {
    if (width <= 0 || terminal.border < 0 ||
        data.size() < static_cast<U64>(width) * static_cast<U64>(width)) {
        return {};
    }
    const I64 qrWidth = width;
    const U64 maxLabelSize = std::max(terminal.title.size(), terminal.hint.size());
    if (maxLabelSize > static_cast<U64>(kMaxTerminalInner - kPadding)) {
        return {};
    }
    const I64 minimum = static_cast<I64>(maxLabelSize) + kPadding;
    const I64 minBorder = (minimum - 2 * kPadding - qrWidth + 1) / 2;
    const I64 border = std::max<I64>(terminal.border, minBorder);
    if (border > (kMaxTerminalInner - qrWidth) / 2 - kPadding) {
        return {};
    }
    const I64 inner = qrWidth + 2 * (border + kPadding);
    const auto black = [&](I64 x, I64 y) {
        return x >= 0 && y >= 0 && x < qrWidth && y < qrWidth &&
               data[static_cast<U64>(y) * static_cast<U64>(qrWidth) + static_cast<U64>(x)] != 0;
    };
    std::string output;
    const auto centered = [&](std::string_view label) {
        const I64 padding = inner - static_cast<I64>(label.size());
        const I64 left = padding / 2;
        output += jst::fmt::format("║{:>{}}{}{:>{}}\n", "", left, label, "║", padding - left + 1);
    };
    std::string rule;
    for (I64 i = 0; i < inner; ++i) {
        rule += "═";
    }
    output += jst::fmt::format("\n╔{}╗\n", rule);
    centered(terminal.title);
    centered(terminal.hint);
    output += jst::fmt::format("╠{}╣\n", rule);
    for (I64 y = -border; y < qrWidth + border; y += 2) {
        std::string row;
        for (I64 x = -border; x < qrWidth + border; ++x) {
            const bool upper = black(x, y);
            const bool lower = black(x, y + 1);
            row += upper ? (lower ? "█" : "▀") : (lower ? "▄" : " ");
        }
        output += jst::fmt::format("║  {}{}{}  ║\n",
                                   terminal.ansi ? "\033[30;47m" : "",
                                   row,
                                   terminal.ansi ? "\033[0m" : "");
    }
    output += jst::fmt::format("╚{}╝\n\n", rule);
    return output;
}

void Qr::print(const Terminal& terminal) const {
    const auto output = format(terminal);
    if (!output.empty()) {
        jst::fmt::print("{}", output);
    }
}

}  // namespace Jetstream
