#ifndef JETSTREAM_BLOCK_IMPL_HH
#define JETSTREAM_BLOCK_IMPL_HH

#include <any>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>

#include "jetstream/block.hh"
#include "jetstream/block_context.hh"
#include "jetstream/block_interface.hh"
#include "jetstream/module_surface.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime_context.hh"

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

struct JETSTREAM_API Block::Impl {
 public:
    Impl() = default;
    virtual ~Impl() = default;

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

 protected:
    // Lifecycle

    virtual Result validate();
    virtual Result configure();
    virtual Result define();
    virtual Result create();
    virtual Result destroy();
    virtual Result reconfigure();

    // Identity

    const std::string& name() const;
    const DeviceType& device() const;
    const RuntimeType& runtime() const;
    const ProviderType& provider() const;

    // I/O

    const TensorMap& inputs() const;
    TensorMap& outputs();

    Result defineInterfaceInput(const std::string& key,
                                const std::string& label,
                                const std::string& help);
    Result defineInterfaceOutput(const std::string& key,
                                 const std::string& label,
                                 const std::string& help);
    Result defineInterfaceConfig(const std::string& key,
                                 const std::string& label,
                                 const std::string& help,
                                 const Parser::Map& format);
    Result defineInterfaceConfig(const std::string& key,
                                 const std::string& label,
                                 const std::string& help,
                                 const Parser::Map& format,
                                 std::function<Parser::Sequence()> options);
    Result updateInterfaceConfigFormat(const std::string& key,
                                       const Parser::Map& format);
    Result defineInterfaceMetric(const std::string& key,
                                 const std::string& label,
                                 const std::string& help,
                                 const Parser::Map& format,
                                 std::function<std::any()> metric);
    Result defineInterfaceAction(const std::string& key,
                                 const std::string& label,
                                 const std::string& help,
                                 const Parser::Map& format,
                                 std::function<Result(const Parser::Map&)> action);

    // Components

    const std::shared_ptr<Instance>& instance();
    const std::shared_ptr<Render::Window>& render();
    const std::shared_ptr<Scheduler>& scheduler();
    const std::shared_ptr<Flowgraph::Environment>& environment();
    const std::shared_ptr<Flowgraph::Environment>& environment() const;
    const std::shared_ptr<Flowgraph::View>& view();
    const std::shared_ptr<Flowgraph::View>& view() const;
    const std::vector<std::shared_ptr<Module::Surface>>& surfaces() const;
    const std::vector<std::string>& modules() const;

    // Modules

    Result moduleCreate(const std::string name,
                        const std::shared_ptr<Module::Config>& config,
                        const TensorMap& inputs);
    Result moduleCreate(const std::string name,
                        const std::shared_ptr<Module::Config>& config,
                        const TensorMap& inputs,
                        DeviceType device,
                        RuntimeType runtime,
                        const ProviderType& provider);
    Result moduleDestroy(const std::string name, bool retainOnFailure = true);
    Result moduleExposeOutput(const std::string blockPort,
                              const std::pair<std::string, std::string>& moduleOutput);
    TensorLink moduleGetOutput(const std::pair<std::string, std::string>& moduleOutput);
    Result moduleReconfigure(const std::string name, const bool& validateOnly = false);
    Result moduleBindConfigEdit(const std::string& module,
                                const std::string& moduleKey,
                                const std::string& blockKey);
    std::shared_ptr<Module> moduleHandle(const std::string& name);
    Runtime::Context::Diagnostic moduleDiagnostic(const std::string& name) const;

    template<typename T>
    std::optional<T> moduleReadout(const std::string& module, const std::string& key) {
        const auto handle = moduleHandle(module);
        if (!handle || handle->state() != Module::State::CREATED) {
            return std::nullopt;
        }

        T value{};
        if (handle->readout(key, value) != Result::SUCCESS) {
            return std::nullopt;
        }

        return value;
    }

    const Parser::Map& notices() const;

    template<typename T>
    T notice(const std::string& key, const T& defaultValue) const {
        if (!_notices.contains(key)) {
            return defaultValue;
        }
        const auto* value = std::any_cast<T>(&_notices.at(key));
        return value ? *value : defaultValue;
    }

 private:
    // Identity

    std::string _name;
    DeviceType _device = DeviceType::None;
    RuntimeType _runtime = RuntimeType::NONE;
    ProviderType _provider;
    Block::State _state = Block::State::None;
    std::string _diagnostic;
    bool _frozen = false;

    // I/O

    TensorMap _inputs;
    TensorMap _outputs;
    std::shared_ptr<Interface> _interface;

    // Components

    std::shared_ptr<Block::Context> _context;
    std::vector<std::shared_ptr<Module::Surface>> _surfaces;

    // Modules

    struct ModuleEntry {
        std::shared_ptr<Module> module;
        std::shared_ptr<Module::Config> config;
        bool scheduled = true;
    };
    std::unordered_map<std::string, ModuleEntry> _modules;
    std::vector<std::string> _moduleOrder;
    std::unordered_map<std::string, Runtime::Context::Diagnostic> _failedModuleDiagnostics;

    // Configuration

    std::shared_ptr<Block::Config> _stagedConfig;
    std::shared_ptr<Block::Config> _candidateConfig;
    std::shared_ptr<std::atomic<bool>> _configChangesPending;
    std::shared_ptr<std::atomic<bool>> _notificationsPending;
    Parser::Map _notices;
    std::unordered_map<std::string, std::unique_ptr<std::any>> _moduleNotificationStates;

    friend class Block;
    friend class Flowgraph;
};

}  // namespace Jetstream

#endif  // JETSTREAM_BLOCK_IMPL_HH
