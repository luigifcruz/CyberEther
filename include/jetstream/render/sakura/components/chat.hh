#ifndef JETSTREAM_RENDER_SAKURA_CHAT_HH
#define JETSTREAM_RENDER_SAKURA_CHAT_HH

#include <jetstream/render/sakura/component.hh>
#include <jetstream/render/sakura/components/chat_composer.hh>
#include <jetstream/render/sakura/typography.hh>
#include <jetstream/types.hh>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream::Sakura {

struct Chat : public Component {
    enum class Role { User, Assistant };
    enum class PartKind { Markdown, Disclosure };

    struct Part {
        PartKind kind = PartKind::Markdown;
        U64 key = 0;
        U64 revision = 0;
        std::string text;
        std::string label;
        std::string summary;
        bool busy = false;
        bool expandable = true;

        bool operator==(const Part&) const = default;
    };

    struct Message {
        Role role = Role::User;
        std::string text;
        std::vector<Part> parts;

        bool operator==(const Message&) const = default;
    };

    struct Snapshot {
        struct Messages {
            using History = std::vector<std::shared_ptr<const Message>>;

            static const std::shared_ptr<const History>& EmptyHistory() {
                static const auto empty = std::make_shared<const History>();
                return empty;
            }

            std::shared_ptr<const History> history = EmptyHistory();
            std::shared_ptr<const Message> tail;

            U64 size() const {
                return history->size() + (tail ? 1 : 0);
            }

            bool empty() const {
                return size() == 0;
            }

            const Message& operator[](U64 index) const {
                return *at(index);
            }

            const std::shared_ptr<const Message>& at(U64 index) const {
                return index < history->size() ? (*history)[index] : tail;
            }

            void push_back(Message message) {
                if (tail) {
                    auto next = std::make_shared<History>(*history);
                    next->push_back(tail);
                    history = std::move(next);
                }
                tail = std::make_shared<const Message>(std::move(message));
            }

            bool operator==(const Messages&) const = default;
        };

        U64 generation = 0;
        bool streaming = false;
        Messages messages;

        bool operator==(const Snapshot&) const = default;
    };

    struct Pending {
        U64 key = 0;
        std::string text;

        bool operator==(const Pending&) const = default;
    };

    using ComposerStyle = ChatComposer::Style;

    struct Config {
        std::string id;
        Snapshot snapshot;
        std::vector<Pending> pending;
        bool pendingPaused = false;
        bool steering = false;
        std::optional<ChatComposer::Selector> selector;
        std::optional<ChatComposer::Usage> usage;
        F32 fontSize = Typography::FontSize;
        F32 maxContentWidth = 0.0f;
        F32 transcriptOpacity = 1.0f;
        std::string backgroundColorKey = "background";
        std::string surfaceColorKey = "background";
        ComposerStyle composer{.minLines = 2.0f};
        Component* placeholder = nullptr;
        Component* accessory = nullptr;
        Callback<void(const std::string&)> onSubmit;
        Callback<void()> onCancel;
        Callback<void()> onClear;
        Callback<void()> onVoice;
        Callback<void(U64)> onWithdraw;
        Callback<void()> onResume;
        std::string voiceHint;
        Callback<void(bool)> onFocusChange;
        U64 focusRequest = 0;
        U64 clearRequest = 0;

        bool operator==(const Config&) const = default;
    };

    Chat();
    ~Chat();

    void update(Config config);

 protected:
    Extent2D<F32> measure(const Context& ctx, Extent2D<F32> available) override;
    void layout(const Context& ctx) override;

 private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace Jetstream::Sakura

#endif  // JETSTREAM_RENDER_SAKURA_CHAT_HH
