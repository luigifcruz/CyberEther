#include <jetstream/detail/module_impl.hh>
#include <jetstream/detail/module_context_impl.hh>
#include <jetstream/detail/module_interface_impl.hh>
#include <jetstream/detail/module_surface_impl.hh>
#include <jetstream/scheduler_context.hh>

#include <mutex>
#include <utility>

#ifdef JST_OS_BROWSER
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#endif

namespace Jetstream {

#ifdef JST_OS_BROWSER
void Module::Impl::proxyCreate(void* arg) {
    auto* ctx = static_cast<ProxyCall*>(arg);
    JST_LOG_LAST_WARNING().clear();
    JST_LOG_LAST_ERROR().clear();
    JST_LOG_LAST_FATAL().clear();
    ctx->result = ctx->impl->create();
    ctx->lastWarning = JST_LOG_LAST_WARNING();
    ctx->lastError = JST_LOG_LAST_ERROR();
    ctx->lastFatal = JST_LOG_LAST_FATAL();
}

void Module::Impl::proxyDestroy(void* arg) {
    auto* ctx = static_cast<ProxyCall*>(arg);
    JST_LOG_LAST_WARNING().clear();
    JST_LOG_LAST_ERROR().clear();
    JST_LOG_LAST_FATAL().clear();
    ctx->result = ctx->impl->destroy();
    ctx->lastWarning = JST_LOG_LAST_WARNING();
    ctx->lastError = JST_LOG_LAST_ERROR();
    ctx->lastFatal = JST_LOG_LAST_FATAL();
}
#endif

Result Module::Impl::destroyImplementation() {
#ifdef JST_OS_BROWSER
    if ((_taint & Taint::BROWSER_MAIN_THREAD) == Taint::BROWSER_MAIN_THREAD) {
        ProxyCall ctx;
        ctx.impl = this;
        emscripten_proxy_sync(
            emscripten_proxy_get_system_queue(),
            emscripten_main_runtime_thread_id(),
            Impl::proxyDestroy,
            &ctx);
        if (!ctx.lastWarning.empty()) {
            JST_LOG_LAST_WARNING() = ctx.lastWarning;
        }
        if (!ctx.lastError.empty()) {
            JST_LOG_LAST_ERROR() = ctx.lastError;
        }
        if (!ctx.lastFatal.empty()) {
            JST_LOG_LAST_FATAL() = ctx.lastFatal;
        }
        return ctx.result;
    }
#endif

    return destroy();
}

Result Module::Impl::validate() {
    return Result::SUCCESS;
}

Result Module::Impl::define() {
    return Result::SUCCESS;
}

Result Module::Impl::create() {
    return Result::SUCCESS;
}

Result Module::Impl::destroy() {
    return Result::SUCCESS;
}

Result Module::Impl::reconfigure() {
    return Result::RECREATE;
}

Result Module::Impl::requestConfigChange(const Parser::Map& config) {
    std::lock_guard lock(_configChangeMutex);
    if (!_configChangesPending) {
        return Result::ERROR;
    }
    // Reject the whole patch if any field has not been explicitly bound.
    for (const auto& entry : config) {
        if (!_configChangeBindings.contains(entry.key)) {
            JST_ERROR("[MODULE] Configuration edit '{}' is not bound for '{}'.",
                      entry.key, _name);
            return Result::ERROR;
        }
    }
    for (const auto& entry : config) {
        _pendingConfigChanges[_configChangeBindings.at(entry.key)] = entry.value;
    }
    if (!config.empty()) {
        _configChangesPending->store(true);
        Scheduler::Context::NotifyPendingCompute();
    }
    return Result::SUCCESS;
}

bool Module::Impl::configChangeEnabled(const std::string& key) const {
    std::lock_guard lock(_configChangeMutex);
    return _configChangesPending && _configChangeBindings.contains(key);
}

bool Module::Impl::configChangePending() const {
    std::lock_guard lock(_configChangeMutex);
    return _configChangeInFlight || !_pendingConfigChanges.empty();
}

Result Module::Impl::configChangeResult() const {
    std::lock_guard lock(_configChangeMutex);
    return _configChangeResult;
}

void Module::Impl::invalidateConfigChanges() {
    std::unique_ptr<std::any> discardedState;
    std::lock_guard lock(_configChangeMutex);
    _configChangeBindings.clear();
    _pendingConfigChanges.clear();
    _configChangeInFlight = false;
    _configChangeResult = Result::ERROR;
    // Disconnect this module without clearing notifications from other modules.
    _configChangesPending.reset();

    std::lock_guard notificationLock(_notificationMutex);
    _notifications.clear();
    discardedState.swap(_pendingNotificationState);
    _notificationsPending.reset();
}

Result Module::Impl::notifyBlock(const std::string& key, const std::any& value, std::any state) {
    if (!Parser::Equal(value, value)) {
        JST_ERROR("[MODULE] Notification '{}' from '{}' has a type that cannot be compared.", key, _name);
        return Result::ERROR;
    }

    auto pendingState = state.has_value() ? std::make_unique<std::any>(std::move(state)) : nullptr;
    std::lock_guard lock(_notificationMutex);
    if (!_notificationsPending) {
        return pendingState ? Result::SKIP : Result::SUCCESS;
    }
    _notifications[key] = value;
    if (pendingState) {
        _pendingNotificationState.swap(pendingState);
    }
    _notificationsPending->store(true);
    Scheduler::Context::NotifyPendingCompute();

    return Result::SUCCESS;
}

std::any Module::Impl::takeNotificationState() {
    return std::exchange(_incomingNotificationState, {});
}

Result Module::Impl::defineTaint(const Taint& taint) {
    _taint = taint | _taint;

    return Result::SUCCESS;
}

Result Module::Impl::defineInterfaceInput(const std::string& key) {
    for (const auto& input : _interface->impl->inputs) {
        if (input == key) {
            JST_ERROR("[MODULE] Input '{}' already exists", key);
            return Result::ERROR;
        }
    }
    _interface->impl->inputs.push_back(key);
    return Result::SUCCESS;
}

Result Module::Impl::defineInterfaceOutput(const std::string& key) {
    for (const auto& output : _interface->impl->outputs) {
        if (output == key) {
            JST_ERROR("[MODULE] Output '{}' already exists", key);
            return Result::ERROR;
        }
    }
    _interface->impl->outputs.push_back(key);
    return Result::SUCCESS;
}

Result Module::Impl::defineReadout(const std::string& key, std::function<std::any()> source) {
    if (!source) {
        JST_ERROR("[MODULE] Readout '{}' has no source.", key);
        return Result::ERROR;
    }
    if (_readoutSources.contains(key)) {
        JST_ERROR("[MODULE] Readout '{}' already exists.", key);
        return Result::ERROR;
    }
    _interface->impl->readouts.push_back(key);
    _readoutSources.emplace(key, std::move(source));

    return Result::SUCCESS;
}

const TensorMap& Module::Impl::inputs() const {
    return _inputs;
}

TensorMap& Module::Impl::outputs() {
    return _outputs;
}

const std::string& Module::Impl::name() const {
    return _name;
}

const DeviceType& Module::Impl::device() const {
    return _device;
}

const RuntimeType& Module::Impl::runtime() const {
    return _runtime;
}

const ProviderType& Module::Impl::provider() const {
    return _provider;
}

const Module::Taint& Module::Impl::taint() const {
    return _taint;
}

const std::shared_ptr<Render::Window>& Module::Impl::render() {
    return _render;
}

const std::shared_ptr<Flowgraph::Environment>& Module::Impl::environment() {
    return _context->environment();
}

const std::shared_ptr<Flowgraph::Environment>& Module::Impl::environment() const {
    return _context->environment();
}

const std::shared_ptr<Flowgraph::View>& Module::Impl::view() {
    return _context->view();
}

const std::shared_ptr<Flowgraph::View>& Module::Impl::view() const {
    return _context->view();
}

Result Module::Impl::surfaceCreateManifest(SurfaceManifest&& manifest) {
    std::lock_guard<std::mutex> lock(_surface->impl->manifestMutex);
    if (manifest.id.empty()) {
        JST_ERROR("[MODULE] Surface ID cannot be empty in module '{}'.", name());
        return Result::ERROR;
    }
    for (const auto& existing : _surface->impl->manifests) {
        if (existing.id == manifest.id) {
            JST_ERROR("[MODULE] Surface '{}' already exists in module '{}'.", manifest.id, name());
            return Result::ERROR;
        }
    }

    _surface->impl->manifests.push_back(std::move(manifest));

    return Result::SUCCESS;
}

Result Module::Impl::surfaceUpdateManifestSize(const std::string& id, const Extent2D<U64>& size) {
    std::lock_guard<std::mutex> lock(_surface->impl->manifestMutex);
    for (auto& manifest : _surface->impl->manifests) {
        if (manifest.id == id) {
            manifest.size = size;
            return Result::SUCCESS;
        }
    }
    return Result::ERROR;
}

std::vector<InputEvent> Module::Impl::surfaceConsumeInputEvents() {
    std::lock_guard<std::mutex> lock(_surface->impl->eventMutex);
    return _surface->impl->eventBuffer.consumeInputEvents();
}

std::vector<SurfaceEvent> Module::Impl::surfaceConsumeSurfaceEvents() {
    std::lock_guard<std::mutex> lock(_surface->impl->eventMutex);
    return _surface->impl->eventBuffer.consumeSurfaceEvents();
}

void Module::Impl::surfaceSetCursor(const SurfaceCursor cursor) {
    _surface->impl->cursor.store(cursor, std::memory_order_relaxed);
}

}  // namespace Jetstream
