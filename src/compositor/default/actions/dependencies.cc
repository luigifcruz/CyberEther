#include "dependencies.hh"

namespace Jetstream {

DependencyActions::DependencyActions(DefaultCompositorState& state, DefaultCompositorCallbacks& callbacks) :
    state(state),
    callbacks(callbacks) {}

Result DependencyActions::handle(const MailInstallPythonDependencies& msg) {
    callbacks.enqueueCommand([generation = msg.generation]() -> Result {
        return BeginPythonDependencyInstallation(generation);
    }, true);
    return Result::SUCCESS;
}

Result DependencyActions::handle(const MailDependencyConsoleInput& msg) {
    if (const auto* resized = std::get_if<Sakura::Terminal::Grid>(&msg.input)) {
        grid = *resized;
        grid->columns = std::max(grid->columns, Platform::PseudoTerminal::Config{}.columns);
    }
    if (!console.session) {
        return Result::SUCCESS;
    }
    auto& session = *console.session;
    std::visit([&](const auto& input) {
        using Input = std::decay_t<decltype(input)>;
        if constexpr (std::is_same_v<Input, Sakura::Terminal::Grid>) {
            session.resize(*grid);
        } else if constexpr (std::is_same_v<Input, MailTerminalInput::Scroll>) {
            session.scroll(input.rows, input.position, input.modifiers);
        } else if constexpr (std::is_same_v<Input, MailTerminalInput::ScrollTo>) {
            session.scrollTo(input.row);
        } else if constexpr (std::is_same_v<Input, Sakura::Terminal::Selection>) {
            session.select(input);
        }
    }, msg.input);
    publish();
    return Result::SUCCESS;
}

void DependencyActions::reconcile() {
    if (!TerminalSession::Supported()) {
        return;
    }
    const auto& request = shown();
    if (request.output.empty()) {
        if (console.session) {
            console = {};
            state.runtime.dependencyConsole = {};
            ++state.runtime.dependencyConsoleRevision;
        }
        return;
    }
    if (!console.session || console.generation != request.generation || console.attempt != request.attempt ||
        console.fed > request.output.size()) {
        auto opened = std::make_unique<TerminalSession>();
        if (opened->open(palette()) != Result::SUCCESS) {
            return;
        }
        if (grid.has_value()) {
            opened->resize(*grid);
        }
        console = {.session = std::move(opened), .generation = request.generation, .attempt = request.attempt};
    }
    console.session->theme(palette());
    console.session->feed(std::string_view(request.output).substr(console.fed));
    console.fed = request.output.size();
    console.session->poll();
    publish();
}

const PythonDependencyRequest& DependencyActions::shown() const {
    const auto& live = state.runtime.dependencyRequest;
    const auto& modal = state.modal.dependencyRequest;
    return modal.has_value() && modal->generation != live.generation ? *modal : live;
}

TerminalSession::Theme DependencyActions::palette() const {
    return TerminalSession::Theme::Resolve(state.sakura.colorMap, "pill_field_bg");
}

void DependencyActions::publish() {
    if (!console.session || console.revision == console.session->revision()) {
        return;
    }
    console.revision = console.session->revision();
    state.runtime.dependencyConsole = console.session->screen();
    ++state.runtime.dependencyConsoleRevision;
}

}  // namespace Jetstream
