#include "jetstream/parser.hh"
#include "jetstream/types.hh"
#include "jetstream/logger.hh"
#include <jetstream/block_context.hh>
#include <jetstream/block.hh>
#include <jetstream/detail/block_impl.hh>
#include <jetstream/detail/module_surface_impl.hh>

namespace Jetstream {

Block::Block(const std::shared_ptr<Block::Impl>& impl,
             const std::shared_ptr<Block::Config>& stagedConfig,
             const std::shared_ptr<Block::Config>& candidateConfig) : impl(impl) {
    impl->_stagedConfig = stagedConfig;
    impl->_candidateConfig = candidateConfig;
}

Result Block::create(const std::string& name,
                     const DeviceType& device,
                     const RuntimeType& runtime,
                     const ProviderType& provider,
                     const Parser::Map& config,
                     const TensorMap& inputs,
                     const std::shared_ptr<Block::Context>& context) {
    JST_ASSERT(impl->_state == State::None || impl->_state == State::Destroyed,
               "[BLOCK] Cannot create block '{}' in state '{}'.", name, impl->_state);
    JST_ASSERT(context != nullptr, "[BLOCK] Cannot create block '{}' without a context.", name);

    impl->_diagnostic.clear();
    impl->_failedModuleDiagnostics.clear();

    // Set implementation variables.

    impl->_state = State::Creating;

    impl->_inputs = inputs;
    impl->_outputs = TensorMap();
    impl->_interface = std::make_shared<Interface>();

    impl->_name = name;
    impl->_device = device;
    impl->_runtime = runtime;
    impl->_provider = provider;

    impl->_context = context;

    JST_DEBUG("[BLOCK] Creating block '{}'.", impl->_name);

    // Deserialize and define the candidate interface before validation so an
    // errored block remains connected and editable.

    {
        const auto result = impl->_candidateConfig->deserialize(config);
        if (result != Result::SUCCESS) {
            impl->_diagnostic = JST_LOG_LAST_ERROR();
            impl->_state = State::Errored;
            return result;
        }
    }

    {
        const auto result = impl->define();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            impl->_diagnostic = JST_LOG_LAST_ERROR();
            impl->_state = State::Errored;
            return result;
        }
    }

    {
        const auto result = impl->validate();
        if (result != Result::SUCCESS && result != Result::RECREATE) {
            const std::string diagnostic = JST_LOG_LAST_ERROR();
            const auto commitResult = impl->_stagedConfig->deserialize(config);
            if (commitResult != Result::SUCCESS && commitResult != Result::RELOAD) {
                impl->_diagnostic = JST_LOG_LAST_ERROR();
                impl->_state = State::Errored;
                return commitResult;
            }
            impl->_diagnostic = diagnostic;
            impl->_state = State::Errored;
            return result;
        }
    }

    // Commit candidate and configure block.

    {
        const auto result = impl->_stagedConfig->deserialize(config);
        if (result != Result::SUCCESS) {
            impl->_state = State::Errored;
            return result;
        }
    }

    {
        const auto result = impl->configure();
        if (result != Result::SUCCESS) {
            impl->_state = State::Errored;
            return result;
        }
    }

    if (impl->_frozen) {
        impl->_state = State::Created;
        return Result::SUCCESS;
    }

    // Check if block provides all requested inputs.

    for (const auto& [key, _] : impl->_interface->inputs()) {
        if (!impl->_inputs.contains(key)) {
            JST_ERROR("[BLOCK] Block '{}' has unconnected input '{}'.", impl->_name, key);
            impl->_diagnostic = JST_LOG_LAST_ERROR();
            impl->_state = State::Incomplete;
            return Result::INCOMPLETE;
        }

        const auto& link = impl->_inputs.at(key);
        if (!link.resolved()) {
            JST_ERROR("[BLOCK] Block '{}' has unresolved input '{}'.", impl->_name, key);
            impl->_diagnostic = JST_LOG_LAST_ERROR();
            impl->_state = State::Incomplete;
            return Result::INCOMPLETE;
        }
    }

    // Check if block received any undeclared inputs.

    for (const auto& [key, _] : impl->_inputs) {
        bool found = false;
        for (const auto& [inputKey, _] : impl->_interface->inputs()) {
            if (inputKey == key) {
                found = true;
                break;
            }
        }
        if (!found) {
            JST_ERROR("[BLOCK] Block '{}' received undeclared input '{}'.", impl->_name, key);
            impl->_diagnostic = JST_LOG_LAST_ERROR();
            impl->_state = State::Errored;
            return Result::ERROR;
        }
    }

    // Create block.

    const auto cleanupModules = [&]() -> Result {
        Result cleanupResult = Result::SUCCESS;

        while (!impl->_moduleOrder.empty()) {
            const auto moduleName = impl->_moduleOrder.back();
            const auto result = impl->moduleDestroy(moduleName, false);
            if (result != Result::SUCCESS && result != Result::RELOAD && cleanupResult == Result::SUCCESS) {
                cleanupResult = result;
            }
        }

        return cleanupResult;
    };

    auto result = impl->create();
    if (impl->_surfaces.size() > 1 &&
        (result == Result::SUCCESS || result == Result::RELOAD || result == Result::INCOMPLETE)) {
        for (const auto& [moduleName, entry] : impl->_modules) {
            if (!entry.scheduled || (entry.module->taint() & Module::Taint::SURFACE) == Module::Taint::CLEAN) {
                continue;
            }
            if (moduleName.empty() || moduleName.find(':') != std::string::npos) {
                JST_ERROR("[BLOCK] Surface module '{}' in block '{}' needs a nonempty name without ':'.",
                          moduleName,
                          impl->_name);
                result = Result::ERROR;
                break;
            }

            auto& surface = *entry.module->surface()->impl;
            std::lock_guard lock(surface.manifestMutex);
            surface.scope = moduleName;
        }
    }

    if (result != Result::SUCCESS && result != Result::RELOAD) {
        impl->_diagnostic = JST_LOG_LAST_ERROR();
        if (result != Result::INCOMPLETE) {
            const auto cleanupResult = cleanupModules();
            if (cleanupResult != Result::SUCCESS && cleanupResult != Result::RELOAD) {
                JST_ERROR("[BLOCK] Failed to clean up modules after create failure for block '{}'.", impl->_name);
            }
        }
        impl->_state = (result == Result::INCOMPLETE) ? State::Incomplete : State::Errored;
        return result;
    }

    // Define internal metrics.

    JST_CHECK(impl->defineModuleTiming());

    // Check if block provides all requested outputs.

    for (const auto& [key, _] : impl->_interface->outputs()) {
        if (!impl->_outputs.contains(key)) {
            JST_ERROR("[BLOCK] Block '{}' didn't create an expected output '{}'.", impl->_name, key);
            impl->_diagnostic = JST_LOG_LAST_ERROR();
            const auto cleanupResult = cleanupModules();
            if (cleanupResult != Result::SUCCESS && cleanupResult != Result::RELOAD) {
                JST_ERROR("[BLOCK] Failed to clean up modules after output validation failure for block '{}'.", impl->_name);
            }
            impl->_state = State::Errored;
            return Result::ERROR;
        }
    }

    impl->_state = State::Created;
    return Result::SUCCESS;
}

Result Block::destroy() {
    JST_DEBUG("[BLOCK] Destroying block '{}'.", impl->_name);
    JST_ASSERT(impl->_state == State::Created ||
               impl->_state == State::Incomplete ||
               impl->_state == State::Errored,
               "[BLOCK] Cannot destroy block '{}' in state '{}'.", impl->_name, impl->_state);

    impl->_state = State::Destroying;

    // Destroy internal modules in reverse.

    while (!impl->_moduleOrder.empty()) {
        const auto result = impl->moduleDestroy(impl->_moduleOrder.back());
        if (result != Result::SUCCESS) {
            impl->_state = State::Errored;
            return result;
        }
    }

    if (!impl->_modules.empty()) {
        JST_WARN("[BLOCK] Module '{}' still has {} child modules for destruction.",
                 impl->_name, impl->_modules.size());
    }

    if (!impl->_frozen) {
        const auto result = impl->destroy();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            impl->_state = State::Errored;
            return result;
        }
    }

    impl->_state = State::Destroyed;

    return Result::SUCCESS;
}

Result Block::describe() {
    JST_ASSERT(impl->_state == State::None,
               "[BLOCK] Cannot describe block type '{}' in state '{}'.", config().type(), impl->_state);

    impl->_interface = std::make_shared<Interface>();
    return impl->define();
}

Result Block::reconfigure(const Parser::Map& config) {
    // Deserialize the candidate configuration.

    JST_CHECK(impl->_candidateConfig->deserialize(config));

    // Errored blocks may no longer have the modules needed for in-place reconfiguration.
    if (impl->_state == State::Errored || impl->_frozen) {
        return Result::RECREATE;
    }

    // Return early if the configuration is unchanged.

    if (impl->_candidateConfig->hash() == impl->_stagedConfig->hash()) {
        JST_TRACE("[BLOCK] Configuration of '{}' is unchanged.", impl->_name);
        return Result::SUCCESS;
    }

    // Build the candidate interface without replacing the active one.

    const auto activeInterface = impl->_interface;
    impl->_interface = std::make_shared<Interface>();
    Result definitionResult = Result::ERROR;
    std::shared_ptr<Interface> candidateInterface;
    try {
        definitionResult = impl->define();
        candidateInterface = impl->_interface;
    } catch (...) {
        impl->_interface = activeInterface;
        throw;
    }
    impl->_interface = activeInterface;
    if (definitionResult != Result::SUCCESS && definitionResult != Result::RELOAD) {
        return definitionResult;
    }

    // A semantically invalid edit is still a valid graph mutation. Recreate
    // the block so the candidate config and interface can be published errored.

    {
        const auto validationResult = impl->validate();
        if (validationResult == Result::ERROR) {
            return Result::RECREATE;
        }
        if (validationResult != Result::SUCCESS && validationResult != Result::RELOAD) {
            return validationResult;
        }
    }

    const auto failReconfiguration = [&](const Result result) {
        impl->_diagnostic = JST_LOG_LAST_ERROR();
        impl->_state = State::Errored;
        return result;
    };

    // Backup previous configuration and commit.

    Parser::Map previousConfig;
    {
        const auto result = impl->_stagedConfig->serialize(previousConfig);
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            return result == Result::RECREATE ? result : failReconfiguration(result);
        }
    }
    {
        const auto result = impl->_stagedConfig->deserialize(config);
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            return result == Result::RECREATE ? result : failReconfiguration(result);
        }
    }

    // Run block configuration.

    {
        const auto result = impl->configure();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            return result == Result::RECREATE ? result : failReconfiguration(result);
        }
    }

    // Validate all internal modules configurations.

    for (const auto& module : impl->_moduleOrder) {
        const auto validationResult = impl->moduleReconfigure(module, true);
        if (validationResult != Result::SUCCESS && validationResult != Result::RELOAD) {
            // Failed, reverting block to previous state.

            const auto restoreConfigResult = impl->_stagedConfig->deserialize(previousConfig);
            if (restoreConfigResult != Result::SUCCESS && restoreConfigResult != Result::RELOAD) {
                JST_ERROR("[BLOCK] Failed to restore block '{}' after child validation failure.", impl->_name);
                failReconfiguration(restoreConfigResult);
                return validationResult;
            }

            const auto restoreSourcesResult = impl->configure();
            if (restoreSourcesResult != Result::SUCCESS && restoreSourcesResult != Result::RELOAD) {
                JST_ERROR("[BLOCK] Failed to restore child configuration sources for block '{}'.", impl->_name);
                failReconfiguration(restoreSourcesResult);
                return validationResult;
            }

            return validationResult == Result::ERROR
                       ? Result::RECREATE
                       : validationResult;
        }
    }

    // Reconfigure all internal modules.

    for (const auto& module : impl->_moduleOrder) {
        const auto result = impl->moduleReconfigure(module);
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            return result == Result::RECREATE ? result : failReconfiguration(result);
        }
    }

    // Finish block reconfiguration with the candidate interface before publishing it.

    impl->_interface = candidateInterface;
    if (impl->_state == State::Created) {
        Result result = Result::ERROR;
        try {
            result = impl->reconfigure();
        } catch (...) {
            impl->_interface = activeInterface;
            throw;
        }
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            impl->_interface = activeInterface;
            return result == Result::RECREATE ? result : failReconfiguration(result);
        }
    }
    {
        const auto result = impl->defineModuleTiming();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            impl->_interface = activeInterface;
            return result == Result::RECREATE ? result : failReconfiguration(result);
        }
    }

    return Result::SUCCESS;
}

Result Block::config(Parser::Map& config) const {
    return impl->_stagedConfig->serialize(config);
}

const Block::Config& Block::config() const {
    return *impl->_stagedConfig;
}

const TensorMap& Block::inputs() const {
    return impl->_inputs;
}

const TensorMap& Block::outputs() const {
    return impl->_outputs;
}

const std::string& Block::name() const {
    return impl->_name;
}

const DeviceType& Block::device() const {
    return impl->_device;
}

const RuntimeType& Block::runtime() const {
    return impl->_runtime;
}

const ProviderType& Block::provider() const {
    return impl->_provider;
}

const std::shared_ptr<Block::Interface>& Block::interface() const {
    return impl->_interface;
}

const Block::State& Block::state() const {
    return impl->_state;
}

const std::string& Block::diagnostic() const {
    return impl->_diagnostic;
}

bool Block::frozen() const {
    return impl->_frozen;
}

const Parser::Map& Block::notices() const {
    return impl->_notices;
}

const std::vector<std::shared_ptr<Module::Surface>>& Block::surfaces() const {
    return impl->surfaces();
}

const std::vector<std::string>& Block::modules() const {
    return impl->modules();
}

const char* GetBlockStateName(const Block::State& state) {
    switch (state) {
        case Block::State::None:
            return "none";
        case Block::State::Creating:
            return "creating";
        case Block::State::Created:
            return "created";
        case Block::State::Incomplete:
            return "incomplete";
        case Block::State::Errored:
            return "errored";
        case Block::State::Destroying:
            return "destroying";
        case Block::State::Destroyed:
            return "destroyed";
        default:
            return "unknown";
    }
}

const char* GetBlockStatePrettyName(const Block::State& state) {
    switch (state) {
        case Block::State::None:
            return "None";
        case Block::State::Creating:
            return "Creating";
        case Block::State::Created:
            return "Created";
        case Block::State::Incomplete:
            return "Incomplete";
        case Block::State::Errored:
            return "Errored";
        case Block::State::Destroying:
            return "Destroying";
        case Block::State::Destroyed:
            return "Destroyed";
        default:
            return "Unknown";
    }
}

}  // namespace Jetstream
