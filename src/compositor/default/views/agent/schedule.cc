#include "schedule.hh"

namespace Jetstream {

void AgentChatSchedule::update(Config config) {
    using Text = Sakura::Text;

    this->config = std::move(config);

    std::vector<Sakura::Stack::Item> items;
    std::unordered_set<U64> active;
    for (const auto& prompt : this->config.prompts) {
        active.insert(prompt.id);
        auto& row = rows[prompt.id];
        row.icon.update({
            .str = prompt.repeats ? ICON_LC_REPEAT : ICON_LC_CLOCK,
            .tone = Text::Tone::Secondary,
            .scale = Sakura::Typography::Scale::Body,
        });
        row.prompt.update({
            .str = prompt.text,
            .font = Text::Font::Sans,
            .ellipsis = true,
            .scale = Sakura::Typography::Scale::Caption,
        });
        row.timing.update({
            .str = prompt.timing,
            .font = Text::Font::Sans,
            .tone = Text::Tone::Secondary,
            .scale = Sakura::Typography::Scale::Small,
        });
        row.texts.update({
            .spacing = Sakura::Spacing::XSmall,
            .centerCross = false,
            .items = {{.child = &row.prompt}, {.child = &row.timing}},
        });
        row.cancel.update({
            .str = ICON_LC_X,
            .width = CancelSize,
            .height = CancelSize,
            .hoverTint = "red",
            .tintText = true,
            .onClick = [this, id = prompt.id]() {
                if (this->config.onCancel) {
                    this->config.onCancel(id);
                }
            },
        });
        row.row.update({
            .axis = Sakura::Stack::Axis::Horizontal,
            .spacing = Sakura::Spacing::Small,
            .items = {
                {.child = &row.icon},
                {.child = &row.texts, .grow = 1.0f, .shrink = 1.0f},
                {.child = &row.cancel},
            },
        });
        items.push_back({.child = &row.row});
    }
    std::erase_if(rows, [&](const auto& entry) {
        return !active.contains(entry.first);
    });

    list.update({
        .spacing = Sakura::Spacing::Small,
        .items = std::move(items),
    });
    scroll.update({
        .id = "agent-schedule",
        .content = &list,
        .height = 0.0f,
        .maxHeight = MaxListHeight,
        .alwaysScrollbar = false,
        .border = false,
    });
    card.update({
        .content = &scroll,
        .padding = Sakura::Spacing::Small,
        .rounding = Sakura::Rounding::Card,
        .border = true,
        .chrome = true,
        .colorKey = "agent_composer",
        .hoveredColorKey = "agent_composer",
    });
}

bool AgentChatSchedule::empty() const {
    return config.prompts.empty();
}

Sakura::Component& AgentChatSchedule::component() {
    return card;
}

}  // namespace Jetstream
