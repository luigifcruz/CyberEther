#ifndef JETSTREAM_COMPOSITOR_IMPL_DEFAULT_ACTIONS_DEPENDENCIES_HH
#define JETSTREAM_COMPOSITOR_IMPL_DEFAULT_ACTIONS_DEPENDENCIES_HH

#include "../model/callbacks.hh"
#include "../model/messages.hh"
#include "../model/state.hh"
#include "../support/terminal.hh"

#include "runtime/python/dependencies/coordinator.hh"

#include <memory>
#include <optional>

namespace Jetstream {

struct DependencyActions {
    struct Console {
        std::unique_ptr<TerminalSession> session;
        U64 generation = 0;
        U64 attempt = 0;
        U64 fed = 0;
        U64 revision = 0;
    };

    DefaultCompositorState& state;
    DefaultCompositorCallbacks& callbacks;
    Console console;
    std::optional<Sakura::Terminal::Grid> grid;

    DependencyActions(DefaultCompositorState& state, DefaultCompositorCallbacks& callbacks);
    Result handle(const MailInstallPythonDependencies& msg);
    Result handle(const MailDependencyConsoleInput& msg);
    void reconcile();

 private:
    const PythonDependencyRequest& shown() const;
    TerminalSession::Theme palette() const;
    void publish();
};

}  // namespace Jetstream

#endif  // JETSTREAM_COMPOSITOR_IMPL_DEFAULT_ACTIONS_DEPENDENCIES_HH
