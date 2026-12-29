#include "remote_qr.hh"

namespace Jetstream {

void RemoteQrView::update(Config config) {
    this->config = std::move(config);
    qr.encode(this->config.inviteUrl);

    using Text = Sakura::Text;

    icon.update({
        .str = ICON_LC_QR_CODE,
        .colorKey = "text_primary",
        .scale = Sakura::Typography::Scale::Heading,
    });
    title.update({
        .str = "Scan to Connect",
        .font = Text::Font::Display,
        .scale = Sakura::Typography::Scale::Headline,
    });
    titleRow.update({
        .axis = Sakura::Stack::Axis::Horizontal,
        .spacing = Sakura::Spacing::Small,
        .items = {
            {.child = &icon},
            {.child = &title},
        },
    });
    description.update({
        .str = "Point another device's camera at the code to watch this session.",
        .font = Text::Font::Sans,
        .tone = Text::Tone::Secondary,
        .wrapped = true,
        .scale = Sakura::Typography::Scale::Lead,
    });
    header.update({
        .spacing = Sakura::Spacing::XSmall,
        .items = {
            {.child = &titleRow},
            {.child = &description},
        },
    });

    code.update({.data = qr.data, .width = qr.width, .heightRatio = HeightRatio, .rounding = TileRounding});

    close.update({
        .str = "Close",
        .height = ButtonHeight,
        .onClick = [this]() {
            if (this->config.onClose) {
                this->config.onClose();
            }
        },
    });
    copy.update({
        .str = ICON_LC_COPY "  Copy Link",
        .tone = CardButton::Tone::Action,
        .height = ButtonHeight,
        .onClick = [this]() {
            if (this->config.onCopyLink) {
                this->config.onCopyLink();
            }
        },
    });
    footer.update({
        .columns = 2,
        .cellPadding = {3.0f, 0.0f},
        .outerPadding = false,
        .items = {&close, &copy},
    });

    stack.update({
        .spacing = Sakura::Spacing::Large,
        .items = {
            {.child = &header},
            {.child = &code},
            {.child = &footer},
        },
    });
    panel.update({
        .id = "RemoteQr",
        .content = &stack,
        .backgroundColorKey = "popup_bg",
    });
}

Sakura::Component& RemoteQrView::component() {
    return panel;
}

}  // namespace Jetstream
