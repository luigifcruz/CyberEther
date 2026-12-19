#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_AGENT_SCHEDULE_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_AGENT_SCHEDULE_HH

#include "../components/card_button.hh"

#include "jetstream/render/sakura/base.hh"
#include "jetstream/render/tools/icons_lucide.hh"

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Jetstream {

struct AgentChatSchedule {
    static constexpr F32 CancelSize = 28.0f;
    static constexpr F32 MaxListHeight = 160.0f;

    struct Prompt {
        U64 id = 0;
        std::string text;
        std::string timing;
        bool repeats = false;
    };

    struct Config {
        std::vector<Prompt> prompts;
        Sakura::Callback<void(U64)> onCancel;
    };

    void update(Config config);
    bool empty() const;
    Sakura::Component& component();

 private:
    struct Row {
        Sakura::Text icon;
        Sakura::Text prompt;
        Sakura::Text timing;
        Sakura::Stack texts;
        CardButton cancel;
        Sakura::Stack row;
    };

    Config config;
    std::unordered_map<U64, Row> rows;
    Sakura::Stack list;
    Sakura::ScrollArea scroll;
    Sakura::Div card;
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_VIEWS_AGENT_SCHEDULE_HH
