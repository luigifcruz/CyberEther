#include "legal.hh"

namespace Jetstream {

void LegalSettingsView::update(Config config) {
    this->config = std::move(config);
    header.update({
        .title = "Legal",
        .description = "Software license and third-party acknowledgments.",
    });
    licenseGroup.update({
        .title = "License",
        .description = "CyberEther is released under the MIT License.",
        .rows = {
            {
                .label = "Copyright",
                .description = "Copyright (c) 2021-2026 Luigi F. Cruz",
            },
            {
                .label = "Permission",
                .description = "Permission is hereby granted, free of charge, to any person obtaining a copy of this "
                               "software and associated documentation files (the \"Software\"), to deal in the "
                               "Software without restriction, including without limitation the rights to use, copy, "
                               "modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, "
                               "and to permit persons to whom the Software is furnished to do so, subject to the "
                               "following conditions.",
            },
            {
                .label = "Conditions",
                .description = "The above copyright notice and this permission notice shall be included in all "
                               "copies or substantial portions of the Software.",
            },
            {
                .label = "Warranty",
                .description = "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, "
                               "INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A "
                               "PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT "
                               "HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF "
                               "CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE "
                               "OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.",
            },
        },
    });

    fullLicensesButton.update({
        .str = "View Licenses",
        .icon = ICON_LC_SCALE,
        .onClick = [this]() {
            if (this->config.onViewFullLicenses) {
                this->config.onViewFullLicenses();
            }
        },
    });
    thirdPartyGroup.update({
        .title = "Third-Party Software",
        .description = "Open-source projects CyberEther builds on, with thanks to their creators.",
        .rows = {{
            .label = "Acknowledgments",
            .description = "Every library, font, and dataset CyberEther uses, with its full license text.",
            .control = &fullLicensesButton,
        }},
    });

    stack.update({
        .spacing = Sakura::Spacing::XSmall,
        .items = {
            {.child = &header},
            {.child = &licenseGroup},
            {.child = &thirdPartyGroup},
        },
    });
}

Sakura::Component& LegalSettingsView::content() {
    return stack;
}

}  // namespace Jetstream
