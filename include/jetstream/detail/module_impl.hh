#ifndef JETSTREAM_MODULE_IMPL_HH
#define JETSTREAM_MODULE_IMPL_HH

#include <any>
#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>

#include "jetstream/module.hh"
#include "jetstream/module_context.hh"
#include "jetstream/module_interface.hh"
#include "jetstream/module_surface.hh"
#include "jetstream/runtime.hh"
#include "jetstream/tools/snapshot.hh"

namespace Jetstream {

#ifndef JETSTREAM_DYNAMIC_CONFIG_DEFINED
#define JETSTREAM_DYNAMIC_CONFIG_DEFINED
template<typename ConfigType>
class DynamicConfig : public ConfigType {
 public:
    DynamicConfig() : ConfigType() {
        _candidate = std::make_shared<ConfigType>();
    }

    std::shared_ptr<ConfigType>& candidate() {
        return _candidate;
    }

 private:
    std::shared_ptr<ConfigType> _candidate;
};
#endif  // JETSTREAM_DYNAMIC_CONFIG_DEFINED

struct JETSTREAM_API Module::Impl {
 public:
    virtual ~Impl() = default;

#ifdef JST_OS_BROWSER
    struct ProxyCall {
        Impl* impl = nullptr;
        Result result = Result::ERROR;
        std::string lastWarning;
        std::string lastError;
        std::string lastFatal;
    };

    static void proxyCreate(void* arg);
    static void proxyDestroy(void* arg);
#endif

 protected:
    // Lifecycle

    virtual Result validate();
    virtual Result define();
    virtual Result create();
    virtual Result destroy();
    virtual Result reconfigure();

    // User-originated edits.

    Result requestConfigChange(const Parser::Map& config);
    bool configChangeEnabled(const std::string& key) const;
    bool configChangePending() const;
    Result configChangeResult() const;

    // Identity

    const std::string& name() const;
    const DeviceType& device() const;
    const RuntimeType& runtime() const;
    const ProviderType& provider() const;
    const Module::Taint& taint() const;

    Result defineTaint(const Taint& taint);

    // I/O

    const TensorMap& inputs() const;
    TensorMap& outputs();

    Result defineInterfaceInput(const std::string& key);
    Result defineInterfaceOutput(const std::string& key);
    Result defineReadout(const std::string& key, std::function<std::any()> source);
    Result notifyBlock(const std::string& key, const std::any& value);

    // Components

    const std::shared_ptr<Render::Window>& render();
    const std::shared_ptr<Flowgraph::Environment>& environment();
    const std::shared_ptr<Flowgraph::Environment>& environment() const;
    const std::shared_ptr<Flowgraph::View>& view();
    const std::shared_ptr<Flowgraph::View>& view() const;

    // Surface

    Result surfaceCreateManifest(SurfaceManifest&& manifest);
    Result surfaceUpdateManifestSize(const std::string& id, const Extent2D<U64>& size);
    std::vector<InputEvent> surfaceConsumeInputEvents();
    std::vector<SurfaceEvent> surfaceConsumeSurfaceEvents();
    void surfaceSetCursor(SurfaceCursor cursor);

 private:
    Result destroyImplementation();
    void invalidateConfigChanges();

    // Identity

    std::string _name;
    DeviceType _device = DeviceType::None;
    RuntimeType _runtime = RuntimeType::NONE;
    ProviderType _provider;
    Module::State _state = Module::State::NONE;
    Taint _taint = Taint::CLEAN;

    // Timing

    struct TimingSnapshot {
        Timing value;
        std::shared_ptr<Runtime::TimingControl> control;
        U64 session = 0;

        void selectSession(U64 current);
    };

    Tools::Snapshot<TimingSnapshot> _timing;
    std::atomic<bool> _settled = false;

    // I/O

    TensorMap _inputs;
    TensorMap _outputs;
    std::shared_ptr<Interface> _interface;
    std::unordered_map<std::string, std::function<std::any()>> _readoutSources;

    // Components

    std::shared_ptr<Render::Window> _render;
    std::shared_ptr<Module::Context> _context;
    std::shared_ptr<Module::Surface> _surface;

    // Configuration

    std::shared_ptr<Module::Config> _stagedConfig;
    std::shared_ptr<Module::Config> _candidateConfig;

    mutable std::mutex _configChangeMutex;
    std::unordered_map<std::string, std::string> _configChangeBindings;
    Parser::Map _pendingConfigChanges;
    bool _configChangeInFlight = false;
    Result _configChangeResult = Result::SUCCESS;
    std::shared_ptr<std::atomic<bool>> _configChangesPending;

    mutable std::mutex _notificationMutex;
    Parser::Map _notifications;
    std::shared_ptr<std::atomic<bool>> _notificationsPending;

    friend class Module;
    friend class Block;
    friend class Flowgraph;
};

}  // namespace Jetstream

#endif  // JETSTREAM_MODULE_IMPL_HH
