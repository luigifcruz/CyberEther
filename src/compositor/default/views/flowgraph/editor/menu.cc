#include "menu.hh"

namespace Jetstream {

void FlowgraphNodeMenu::update(Config config) {
    using Entry = Sakura::MenuEntry;

    this->config = std::move(config);

    const bool multiple = this->config.plots.size() > 1;
    Entry plotAction{
        .label = this->config.plotDetached
            ? (multiple ? ICON_LC_APP_WINDOW " Attach All Plots" : ICON_LC_APP_WINDOW " Attach Plot")
            : (multiple ? ICON_LC_EXTERNAL_LINK " Detach All Plots" : ICON_LC_EXTERNAL_LINK " Detach Plot"),
        .enabled = this->config.plotDetachEnabled,
        .onClick = this->config.onTogglePlotDetach,
    };
    if (multiple) {
        std::vector<Entry> plots;
        plots.reserve(this->config.plots.size() + 2);
        for (U64 i = 0; i < this->config.plots.size(); ++i) {
            const auto& plot = this->config.plots[i];
            if (this->config.mode == Mode::Plots && plot.detached) {
                continue;
            }
            plots.push_back({
                .label = (plot.detached ? ICON_LC_APP_WINDOW " Attach " : ICON_LC_EXTERNAL_LINK " Detach ") + plot.label,
                .onClick = [this, i]() {
                    if (this->config.onPlotSelect) {
                        this->config.onPlotSelect(i);
                    }
                },
            });
        }
        plots.push_back({.separator = true});
        plots.push_back(std::move(plotAction));
        if (this->config.mode == Mode::Plots) {
            menu.update({
                .entries = std::move(plots),
                .open = true,
                .onClose = this->config.onClose,
            });
            return;
        }
        plotAction = {
            .label = ICON_LC_CHART_LINE " Plots",
            .children = std::move(plots),
        };
    }

    std::vector<Entry> devices;
    devices.reserve(this->config.devices.size());
    for (U64 i = 0; i < this->config.devices.size(); ++i) {
        const auto& device = this->config.devices[i];
        devices.push_back({
            .label = device.label,
            .selected = device.selected,
            .onClick = [this, i]() {
                if (this->config.onDeviceSelect) {
                    this->config.onDeviceSelect(i);
                }
            },
        });
    }

    menu.update({
        .entries = {
            {
                .label = BlocksLabel(ICON_LC_COPY " Copy", this->config.targets),
                .shortcut = Sakura::Shortcuts::Label(Sakura::Shortcuts::Modifier::Primary, "C"),
                .onClick = this->config.onCopy,
            },
            {
                .label = BlocksLabel(ICON_LC_SCISSORS " Cut", this->config.targets),
                .shortcut = Sakura::Shortcuts::Label(Sakura::Shortcuts::Modifier::Primary, "X"),
                .onClick = this->config.onCut,
            },
            {
                .label = ICON_LC_CLIPBOARD_PASTE " Paste",
                .shortcut = Sakura::Shortcuts::Label(Sakura::Shortcuts::Modifier::Primary, "V"),
                .onClick = this->config.onPaste,
            },
            {
                .label = BlocksLabel(ICON_LC_COPY_PLUS " Duplicate", this->config.targets),
                .shortcut = Sakura::Shortcuts::Label(Sakura::Shortcuts::Modifier::Primary, "D"),
                .onClick = this->config.onDuplicate,
            },
            {.separator = true},
            {
                .label = ICON_LC_TAG " Rename Block",
                .onClick = this->config.onRename,
            },
            {
                .label = ICON_LC_CODE " Inspect & Edit",
                .onClick = this->config.onInspect,
            },
            {
                .label = this->config.configDetached ? ICON_LC_APP_WINDOW " Attach Config"
                                                     : ICON_LC_EXTERNAL_LINK " Detach Config",
                .enabled = this->config.configDetachEnabled,
                .onClick = this->config.onToggleConfigDetach,
            },
            plotAction,
            {.separator = true},
            {
                .label = ICON_LC_CPU " Change Device",
                .enabled = !devices.empty(),
                .children = std::move(devices),
            },
            {
                .label = this->config.frozen ? ICON_LC_SNOWFLAKE " Unfreeze Block"
                                             : ICON_LC_SNOWFLAKE " Freeze Block",
                .shortcut = Sakura::Shortcuts::Label(Sakura::Shortcuts::Modifier::Primary, "B"),
                .onClick = this->config.onToggleFrozen,
            },
            {
                .label = ICON_LC_ROTATE_CW " Reload Block",
                .onClick = this->config.onReload,
            },
            {.separator = true},
            {
                .label = ICON_LC_BOOK " Documentation",
                .onClick = this->config.onDocumentation,
            },
            {.separator = true},
            {
                .label = BlocksLabel(ICON_LC_X " Delete", this->config.targets),
                .shortcut = "DEL",
                .colorKey = "error_red",
                .onClick = this->config.onDelete,
            },
        },
        .open = this->config.mode == Mode::Block,
        .onClose = this->config.onClose,
    });
}

Sakura::Component& FlowgraphNodeMenu::component() {
    return menu;
}

std::string FlowgraphNodeMenu::BlocksLabel(const std::string& action, U64 count) {
    if (count > 1) {
        return jst::fmt::format("{} {} Blocks", action, count);
    }
    return action + " Block";
}

}  // namespace Jetstream
