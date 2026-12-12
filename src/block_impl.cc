#include <jetstream/block.hh>
#include <jetstream/detail/block_impl.hh>
#include <jetstream/detail/block_context_impl.hh>
#include <jetstream/module_context.hh>
#include <jetstream/module_surface.hh>
#include <jetstream/detail/block_interface_impl.hh>
#include <jetstream/detail/module_impl.hh>

#include <algorithm>

namespace Jetstream {

namespace {

Runtime::Context::Diagnostic RuntimeDiagnostic(const std::shared_ptr<Module>& module) {
    if (!module || !module->context() || !module->context()->runtime()) {
        return {};
    }
    return module->context()->runtime()->diagnostic();
}

}  // namespace

Result Block::Impl::validate() {
    return Result::SUCCESS;
}

Result Block::Impl::configure() {
    return Result::SUCCESS;
}

Result Block::Impl::define() {
    return Result::SUCCESS;
}

Result Block::Impl::create() {
    return Result::SUCCESS;
}

Result Block::Impl::destroy() {
    return Result::SUCCESS;
}

Result Block::Impl::reconfigure() {
    return Result::SUCCESS;
}

Result Block::Impl::moduleCreate(const std::string name,
                                 const std::shared_ptr<Module::Config>& config,
                                 const TensorMap& inputs) {
    return moduleCreate(name, config, inputs, _device, _runtime, _provider);
}

Result Block::Impl::moduleCreate(const std::string name,
                                 const std::shared_ptr<Module::Config>& config,
                                 const TensorMap& inputs,
                                 const DeviceType device,
                                 const RuntimeType runtime,
                                 const ProviderType& provider) {
    JST_DEBUG("[BLOCK] Creating module '{}' of type '{}' inside block '{}'.",
              name, config->type(), _name);

    // Check if module exists.

    if (_modules.contains(name)) {
        JST_ERROR("[BLOCK] Module '{}' already exists inside block '{}'.",
                  name, _name);
        return Result::ERROR;
    }

    // Build module from registry.

    const DeviceType moduleDevice = (device != DeviceType::None) ? device : _device;
    const RuntimeType moduleRuntime = (runtime != RuntimeType::NONE) ? runtime : _runtime;
    const ProviderType& moduleProvider = !provider.empty() ? provider : _provider;

    std::shared_ptr<Module> module;
    JST_CHECK(Registry::BuildBlockModule(config->type(),
                                         moduleDevice,
                                         moduleRuntime,
                                         moduleProvider,
                                         module,
                                         _context->impl->environment,
                                         _context->impl->view));
    module->impl->_configChangesPending = _configChangesPending;
    module->impl->_notificationsPending = _notificationsPending;
    // Clone input tensors to give each module an independent layout.

    TensorMap clonedInputs;
    for (const auto& [key, link] : inputs) {
        clonedInputs[key] = link;
        clonedInputs[key].tensor = link.tensor.clone();
    }

    // Create module.

    const auto& blockModuleName = jst::fmt::format("{}-{}", _name, name);
    _failedModuleDiagnostics.erase(name);
    const auto retainDiagnostic = [&]() {
        auto diagnostic = RuntimeDiagnostic(module);
        if (!diagnostic.healthy) {
            _failedModuleDiagnostics.emplace(name, std::move(diagnostic));
        }
    };
    const auto createResult = module->create(blockModuleName, *config, clonedInputs, render());
    if (createResult != Result::SUCCESS && createResult != Result::RELOAD) {
        if (createResult == Result::INCOMPLETE) {
            _modules[name] = {module, config, false};
            _moduleOrder.push_back(name);
            return createResult;
        }

        retainDiagnostic();
        if (createResult != Result::ERROR) {
            const auto destroyResult = module->destroy();
            if (destroyResult != Result::SUCCESS && destroyResult != Result::RELOAD) {
                JST_ERROR("[BLOCK] Failed to clean up module '{}' inside block '{}'.", name, _name);
            }
        }
        return createResult;
    }

    // Add module to scheduler.

    const auto addResult = scheduler()->add(module);
    if (addResult != Result::SUCCESS && addResult != Result::RELOAD) {
        retainDiagnostic();
        const auto destroyResult = module->destroy();
        if (destroyResult != Result::SUCCESS && destroyResult != Result::RELOAD) {
            JST_ERROR("[BLOCK] Failed to clean up module '{}' after scheduler add failure inside block '{}'.", name, _name);
        }
        return addResult;
    }

    _modules[name] = {module, config};
    _moduleOrder.push_back(name);

    // Cache surface providers.

    if ((module->taint() & Module::Taint::SURFACE) != Module::Taint::CLEAN) {
        _surfaces.push_back(module->surface());
    }

    return Result::SUCCESS;
};

Result Block::Impl::moduleDestroy(const std::string name, bool retainOnFailure) {
    JST_DEBUG("[BLOCK] Destroying module '{}' inside block '{}'.", name, _name);

    // Check if module exists.

    if (!_modules.contains(name)) {
        JST_ERROR("[BLOCK] Module '{}' doesn't exist inside block '{}'.", name, _name);
        return Result::ERROR;
    }

    // Check if module is last in order (can only destroy in reverse order).

    if (_moduleOrder.empty() || _moduleOrder.back() != name) {
        JST_ERROR("[BLOCK] Module '{}' must be destroyed in reverse creation order.", name);
        return Result::ERROR;
    }
    const auto module = _modules.at(name).module;
    const auto surface = module->surface();
    const auto releaseOwnership = [&]() {
        // Permanent detachment closes the edit channel even if teardown failed.
        module->impl->invalidateConfigChanges();
        _surfaces.erase(std::remove(_surfaces.begin(), _surfaces.end(), surface),
                        _surfaces.end());
        _moduleOrder.pop_back();
        _modules.erase(name);
    };

    // Remove module from scheduler.

    const bool wasScheduled = _modules.at(name).scheduled;
    if (wasScheduled) {
        _modules.at(name).scheduled = false;
        const auto removeResult = scheduler()->remove(module);
        if (removeResult != Result::SUCCESS && removeResult != Result::RELOAD) {
            if (!retainOnFailure) {
                releaseOwnership();
            }
            return removeResult;
        }
    }

    // Destroy module.

    const auto destroyResult = module->destroy();
    if (destroyResult != Result::SUCCESS && destroyResult != Result::RELOAD) {
        if (!retainOnFailure) {
            releaseOwnership();
        }
        return destroyResult;
    }

    releaseOwnership();

    return Result::SUCCESS;
}

Result Block::Impl::moduleReconfigure(const std::string name, const bool& validateOnly) {
    // Check if module exists.

    if (!_modules.contains(name)) {
        JST_ERROR("[BLOCK] Module '{}' doesn't exist inside block '{}'.", name, _name);
        return Result::ERROR;
    }
    const auto& entry = _modules.at(name);

    // Update module configuration.

    Parser::Map candidate;
    JST_CHECK(entry.config->serialize(candidate));
    JST_CHECK(entry.module->reconfigure(candidate, validateOnly));

    return Result::SUCCESS;
}

std::shared_ptr<Module> Block::Impl::moduleHandle(const std::string& name) {
    if (!_modules.contains(name)) {
        return nullptr;
    }
    return _modules.at(name).module;
}

Runtime::Context::Diagnostic Block::Impl::moduleDiagnostic(const std::string& name) const {
    if (const auto entry = _modules.find(name); entry != _modules.end()) {
        return RuntimeDiagnostic(entry->second.module);
    }
    if (const auto failed = _failedModuleDiagnostics.find(name); failed != _failedModuleDiagnostics.end()) {
        return failed->second;
    }
    return {};
}

const Parser::Map& Block::Impl::notices() const {
    return _notices;
}

Result Block::Impl::moduleBindConfigEdit(const std::string& module,
                                        const std::string& moduleKey,
                                        const std::string& blockKey) {
    if (!_modules.contains(module)) {
        JST_ERROR("[BLOCK] Cannot bind edits for missing module '{}'.", module);
        return Result::ERROR;
    }

    Parser::Map moduleConfig;
    Parser::Map blockConfig;
    JST_CHECK(_modules.at(module).config->serialize(moduleConfig));
    JST_CHECK(_stagedConfig->serialize(blockConfig));
    if (!moduleConfig.contains(moduleKey) || !blockConfig.contains(blockKey)) {
        JST_ERROR("[BLOCK] Invalid configuration edit binding '{}.{}' -> '{}.{}'.",
                  module, moduleKey, _name, blockKey);
        return Result::ERROR;
    }

    auto& impl = *_modules.at(module).module->impl;
    std::lock_guard lock(impl._configChangeMutex);
    if (impl._configChangeBindings.contains(moduleKey)) {
        JST_ERROR("[BLOCK] Configuration edit '{}.{}' is already bound.",
                  module, moduleKey);
        return Result::ERROR;
    }
    impl._configChangeBindings[moduleKey] = blockKey;
    return Result::SUCCESS;
}

Result Block::Impl::moduleExposeOutput(const std::string blockPort,
                                       const std::pair<std::string, std::string>& moduleOutput) {
    const auto& [moduleName, modulePort] = moduleOutput;

    JST_DEBUG("[BLOCK] Exposing module output '{}.{}' as block output '{}.{}'.",
              moduleName, modulePort, _name, blockPort);

    // Check if module exists.

    if (!_modules.contains(moduleName)) {
        JST_ERROR("[BLOCK] Module '{}' doesn't exist inside block '{}'.", moduleName, _name);
        return Result::ERROR;
    }
    const auto& entry = _modules.at(moduleName);

    // Check if module port exists.

    if (!entry.module->outputs().contains(modulePort)) {
        JST_ERROR("[BLOCK] Port '{}' doesn't exist inside module '{}'.", modulePort, moduleName);
        return Result::ERROR;
    }

    // Check if block port exists.

    if (_outputs.contains(blockPort)) {
        JST_ERROR("[BLOCK] Block port '{}' already exists inside block '{}'.", blockPort, _name);
        return Result::ERROR;
    }

    // Store tensor reference.

    const auto& moduleTensorLink = entry.module->outputs().at(modulePort);
    _outputs[blockPort] = moduleTensorLink;
    _outputs[blockPort].exposedAs(_name, blockPort);

    return Result::SUCCESS;
}

TensorLink Block::Impl::moduleGetOutput(const std::pair<std::string, std::string>& moduleOutput) {
    const auto& [moduleName, modulePort] = moduleOutput;

    // Check if module exists.

    if (!_modules.contains(moduleName)) {
        JST_ERROR("[BLOCK] Module '{}' doesn't exist inside block '{}'.", moduleName, _name);
        return {};
    }
    const auto& entry = _modules.at(moduleName);

    // Check if module port exists.

    if (!entry.module->outputs().contains(modulePort)) {
        JST_ERROR("[BLOCK] Port '{}' doesn't exist inside module '{}'.", modulePort, moduleName);
        return {};
    }

    return entry.module->outputs().at(modulePort);
}

const TensorMap& Block::Impl::inputs() const {
    return _inputs;
}

TensorMap& Block::Impl::outputs() {
    return _outputs;
}

const std::string& Block::Impl::name() const {
    return _name;
}

const DeviceType& Block::Impl::device() const {
    return _device;
}

const RuntimeType& Block::Impl::runtime() const {
    return _runtime;
}

const ProviderType& Block::Impl::provider() const {
    return _provider;
}

const std::shared_ptr<Instance>& Block::Impl::instance() {
    return _context->instance();
}

const std::shared_ptr<Render::Window>& Block::Impl::render() {
    return _context->render();
}

const std::shared_ptr<Scheduler>& Block::Impl::scheduler() {
    return _context->scheduler();
}

const std::shared_ptr<Flowgraph::Environment>& Block::Impl::environment() {
    return _context->environment();
}

const std::shared_ptr<Flowgraph::Environment>& Block::Impl::environment() const {
    return _context->environment();
}

const std::shared_ptr<Flowgraph::View>& Block::Impl::view() {
    return _context->view();
}

const std::shared_ptr<Flowgraph::View>& Block::Impl::view() const {
    return _context->view();
}

const std::vector<std::shared_ptr<Module::Surface>>& Block::Impl::surfaces() const {
    return _surfaces;
}

const std::vector<std::string>& Block::Impl::modules() const {
    return _moduleOrder;
}

Result Block::Impl::defineInterfaceInput(const std::string& key,
                                         const std::string& label,
                                         const std::string& help) {
    for (const auto& input : _interface->impl->inputs) {
        if (input.first == key) {
            JST_ERROR("[BLOCK] Input '{}' already exists", key);
            return Result::ERROR;
        }
    }
    _interface->impl->inputs.push_back({key, {label, {}, help, {}}});
    return Result::SUCCESS;
}

Result Block::Impl::defineInterfaceOutput(const std::string& key,
                                          const std::string& label,
                                          const std::string& help) {
    for (const auto& output : _interface->impl->outputs) {
        if (output.first == key) {
            JST_ERROR("[BLOCK] Output '{}' already exists", key);
            return Result::ERROR;
        }
    }
    _interface->impl->outputs.push_back({key, {label, {}, help, {}}});
    return Result::SUCCESS;
}

Result Block::Impl::defineInterfaceConfig(const std::string& key,
                                          const std::string& label,
                                          const std::string& help,
                                          const Parser::Map& format) {
    return defineInterfaceConfig(key, label, help, format, {});
}

Result Block::Impl::defineInterfaceConfig(const std::string& key,
                                          const std::string& label,
                                          const std::string& help,
                                          const Parser::Map& format,
                                          std::function<Parser::Sequence()> options) {
    JST_CHECK(ValidateInterfaceFormat(format, false, static_cast<bool>(options)));
    if (options && Parser::Get<std::string>(format, "type") != "dropdown") {
        JST_ERROR("[BLOCK] Config '{}' can only take live options as a dropdown", key);
        return Result::ERROR;
    }
    for (const auto& config : _interface->impl->configs) {
        if (config.first == key) {
            JST_ERROR("[BLOCK] Config '{}' already exists", key);
            return Result::ERROR;
        }
    }
    _interface->impl->configs.push_back({key, {label, format, help, {}}});
    if (options) {
        _interface->impl->options.push_back({key, std::move(options)});
    }
    return Result::SUCCESS;
}

Result Block::Impl::updateInterfaceConfigFormat(const std::string& key,
                                                const Parser::Map& format) {
    const auto& options = _interface->impl->options;
    const bool live = std::any_of(options.begin(), options.end(),
                                  [&](const auto& option) { return option.first == key; });
    JST_CHECK(ValidateInterfaceFormat(format, false, live));
    for (auto& [configKey, entry] : _interface->impl->configs) {
        if (configKey == key) {
            if (live && Parser::Get<std::string>(format, "type") != "dropdown") {
                JST_ERROR("[BLOCK] Config '{}' has live options and must stay a dropdown", key);
                return Result::ERROR;
            }
            entry.format = format;
            return Result::SUCCESS;
        }
    }
    JST_ERROR("[BLOCK] Config '{}' doesn't exist", key);
    return Result::ERROR;
}

Result Block::Impl::defineInterfaceMetric(const std::string& key,
                                          const std::string& label,
                                          const std::string& help,
                                          const Parser::Map& format,
                                          std::function<std::any()> metric) {
    JST_CHECK(Interface::ValidateFormat(format, true));
    for (const auto& m : _interface->impl->metrics) {
        if (m.first == key) {
            JST_ERROR("[BLOCK] Metric '{}' already exists", key);
            return Result::ERROR;
        }
    }
    _interface->impl->metrics.push_back({key, {label, format, help, std::move(metric)}});
    return Result::SUCCESS;
}

Result Block::Impl::defineInterfaceAction(const std::string& key,
                                          const std::string& label,
                                          const std::string& help,
                                          const Parser::Map& format,
                                          std::function<Result(const Parser::Map&)> action) {
    JST_CHECK(Interface::ValidateActionFormat(format));
    if (!action) {
        JST_ERROR("[BLOCK] Action '{}' has no handler.", key);
        return Result::ERROR;
    }
    for (const auto& entry : _interface->impl->actions) {
        if (entry.first == key) {
            JST_ERROR("[BLOCK] Action '{}' already exists", key);
            return Result::ERROR;
        }
    }
    _interface->impl->actions.push_back({key, {label, format, help}});
    _interface->impl->handlers.emplace(key, std::move(action));
    return Result::SUCCESS;
}

Result Block::Impl::defineModuleTiming() {
    for (const auto& name : _moduleOrder) {
        const auto& module = _modules.at(name).module;
        JST_CHECK(defineInterfaceMetric("runtime:" + name,
                                        name,
                                        "Runtime timing collected by the scheduler.",
                                        {{"type", "timing"}, {"visibility", "internal"}},
                                        [module]() -> std::any {
            return module->timing();
        }));
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream
