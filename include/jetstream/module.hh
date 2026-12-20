#ifndef JETSTREAM_MODULE_HH
#define JETSTREAM_MODULE_HH

#include <any>
#include <chrono>
#include <memory>
#include <string>
#include <utility>

#include "jetstream/types.hh"
#include "jetstream/macros.hh"
#include "jetstream/parser.hh"
#include "jetstream/tensor_link.hh"
#include "jetstream/runtime.hh"
#include "jetstream/provider.hh"

namespace Jetstream::Render { class Window; }

namespace Jetstream {

class JETSTREAM_API Module {
 public:
    // Types & Nested Structs

    struct Impl;
    struct Context;
    struct Interface;
    struct Surface;

    struct Timing {
        std::string runtime;
        std::string device;
        std::string backend;
        U64 cycles = 0;
        U64 skippedCycles = 0;
        U64 fusedCycles = 0;
        U64 includedCycles = 0;
        U64 partnerCycles = 0;
        std::string fusionPartner;
        std::string fusionLauncher;
        F64 computeTime = 0.0;
        F32 lastComputeTime = 0.0f;
        F64 cyclesPerSecond = 0.0;
        std::chrono::steady_clock::time_point lastCycle;
        std::chrono::steady_clock::time_point rateWindowStart;
        U64 rateWindowCycles = 0;
        bool settled = false;
    };

    struct Config {
        virtual ~Config() = default;

        virtual std::string type() const = 0;

        virtual Result serialize(Parser::Map& data) const = 0;
        virtual Result deserialize(const Parser::Map& data) = 0;
        virtual std::size_t hash() const = 0;
    };

    enum class State : U8 {
        NONE = 0,
        CREATING,
        CREATED,
        INCOMPLETE,
        ERRORED,
        DESTROYING,
        DESTROYED,
    };

    enum class Taint : U64 {
        CLEAN               = 0 << 0, ///< No taint set, data is in its original state.
        IN_PLACE            = 1 << 0, ///< Module will overwrite input, modifying it directly.
        DISCONTIGUOUS       = 1 << 1, ///< Accepts non-contiguous data buffers for input tensors.
        SURFACE             = 1 << 2, ///< It renders a surface to be drawn on the screen.
        BROWSER_MAIN_THREAD = 1 << 3, ///< Requires main thread for create and destroy when running in the browser.
        CROSS_DEVICE        = 1 << 4, ///< Accepts input tensors living on a different device than the module.
        THROTTLED           = 1 << 5, ///< Compute runs at a slow fixed cadence instead of the loop rate.
        STATIC_OUTPUT       = 1 << 6, ///< Output remains valid and unchanged after a successful compute.
        STATELESS           = 1 << 7, ///< Deterministic and side-effect-free for fixed inputs and configuration.
        BUFFERED            = 1 << 8, ///< Decouples input and output rates behind an internal buffer or clock.
    };

    // Constructor

    Module(const DeviceType& device,
           const RuntimeType& runtime,
           const ProviderType& provider,
           const std::shared_ptr<Module::Impl>& impl,
           const std::shared_ptr<Module::Context>& context,
           const std::shared_ptr<Module::Config>& stagedConfig,
           const std::shared_ptr<Module::Config>& candidateConfig);

    // Lifecycle

    Result create(const std::string& name,
                  const Module::Config& config,
                  const TensorMap& inputs,
                  const std::shared_ptr<Render::Window>& render = nullptr);
    Result create(const std::string& name,
                  const Parser::Map& config,
                  const TensorMap& inputs,
                  const std::shared_ptr<Render::Window>& render = nullptr);
    Result destroy();

    // Configuration

    Result reconfigure(const Parser::Map& config, const bool& validateOnly = false);
    Result config(Parser::Map& config) const;
    const Module::Config& config() const;

    // Identity

    const std::string& name() const;
    const DeviceType& device() const;
    const RuntimeType& runtime() const;
    const ProviderType& provider() const;
    const State& state() const;
    const Module::Taint& taint() const;

    // Timing

    Timing timing() const;
    void timing(const Timing& timing, const std::shared_ptr<Runtime::TimingControl>& control = {});
    void setSettled(const bool& settled);
    void recordCycle(const F32& elapsedMs,
                     const bool& skipped,
                     const bool& fused = false,
                     const std::string& partner = {},
                     const bool& included = false,
                     const U64& session = 0);

    // I/O

    const TensorMap& inputs() const;
    const TensorMap& outputs() const;
    const std::shared_ptr<Module::Interface>& interface() const;
    Result readout(const std::string& key, std::any& value) const;

    template<typename T>
    Result readout(const std::string& key, T& value) const {
        std::any source;
        JST_CHECK(readout(key, source));
        auto* typed = std::any_cast<T>(&source);
        if (!typed) {
            return readoutTypeError(key, source);
        }
        value = std::move(*typed);

        return Result::SUCCESS;
    }

    // Components

    const std::shared_ptr<Module::Context>& context();
    const std::shared_ptr<Module::Surface>& surface();

    // Implementation access

    template<typename T>
    T* getImpl() {
        return dynamic_cast<T*>(impl.get());
    }

    template<typename T>
    const T* getImpl() const {
        return dynamic_cast<const T*>(impl.get());
    }

 private:
    Result readoutTypeError(const std::string& key, const std::any& value) const;

    std::shared_ptr<Impl> impl;

    friend class Block;
    friend class Flowgraph;
};

inline Module::Taint operator&(Module::Taint lhs, Module::Taint rhs) {
    return static_cast<Module::Taint>(static_cast<U64>(lhs) & static_cast<U64>(rhs));
}

inline Module::Taint operator|(Module::Taint lhs, Module::Taint rhs) {
    return static_cast<Module::Taint>(static_cast<U64>(lhs) | static_cast<U64>(rhs));
}

}  // namespace Jetstream

#ifndef JST_MODULE_TYPE
#define JST_MODULE_TYPE(TYPE) \
    std::string type() const override { \
        return #TYPE; \
    }
#endif  // JST_MODULE_TYPE

#ifndef JST_MODULE_PARAMS
#define JST_MODULE_PARAMS(...) \
    Result serialize(Parser::Map& data) const override { \
        (void)data; \
        FOR_EACH(JST_SERDES_SERIALIZE, __VA_ARGS__) \
        return Result::SUCCESS; \
    } \
    Result deserialize(const Parser::Map& data) override { \
        (void)data; \
        FOR_EACH(JST_SERDES_DESERIALIZE, __VA_ARGS__) \
        return Result::SUCCESS; \
    } \
    std::size_t hash() const override { \
        std::size_t h = 0; \
        FOR_EACH(JST_HASH_FIELD, __VA_ARGS__) \
        return h; \
    }
#endif  // JST_MODULE_PARAMS

#endif  // JETSTREAM_MODULE_HH
