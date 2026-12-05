#include "jetstream/registry.hh"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <utility>

namespace Jetstream {

namespace {

thread_local std::vector<std::function<Result()>>* target = nullptr;

class ActiveQueueScope {
 public:
    explicit ActiveQueueScope(std::vector<std::function<Result()>>* queue) : previousQueue(target) {
        target = queue;
    }

    ~ActiveQueueScope() {
        target = previousQueue;
    }

 private:
    std::vector<std::function<Result()>>* previousQueue;
};

template<typename Output, typename Factory>
Result InvokeFactory(const char* kind, Output& output, Factory&& factory) {
    try {
        auto candidate = factory();
        if (!candidate) {
            JST_ERROR("[REGISTRY] {} factory returned null.", kind);
            return Result::ERROR;
        }

        output = std::move(candidate);
        return Result::SUCCESS;
    } catch (const Result& status) {
        JST_ERROR("[REGISTRY] {} factory threw status {}.", kind, status);
    } catch (const std::exception& e) {
        JST_ERROR("[REGISTRY] {} factory threw an exception: {}", kind, e.what());
    } catch (...) {
        JST_ERROR("[REGISTRY] {} factory threw an unknown exception.", kind);
    }

    return Result::ERROR;
}

bool MatchesTarget(const Registry::ModuleRegistration& module,
                   const DeviceType device,
                   const RuntimeType runtime,
                   const ProviderType& provider) {
    return module.device == device &&
           module.runtime == runtime &&
           module.provider == provider;
}

bool ResolveModuleProvider(const std::vector<Registry::ModuleRegistration>& modules,
                           const std::string& type,
                           const DeviceType device,
                           const RuntimeType runtime,
                           const ProviderType& provider,
                           ProviderType& resolved) {
    for (const auto& candidate : {provider, ProviderType("generic")}) {
        const auto available = std::find_if(
            modules.begin(), modules.end(), [&](const auto& module) {
                return module.type == type && MatchesTarget(module, device, runtime, candidate);
            });
        if (available != modules.end()) {
            resolved = candidate;
            return true;
        }
    }

    return false;
}

bool ProvidesRequirements(const Registry::BlockRegistration& block,
                          const std::vector<Registry::ModuleRegistration>& modules,
                          const Registry::BlockTarget& target,
                          const bool includeConditional) {
    for (const auto& requirement : block.moduleRequirements) {
        if (requirement.conditional && !includeConditional) {
            continue;
        }

        const DeviceType requiredDevice =
            (requirement.device != DeviceType::None) ? requirement.device : target.device;
        const RuntimeType requiredRuntime =
            (requirement.runtime != RuntimeType::NONE) ? requirement.runtime : target.runtime;
        const ProviderType& requiredProvider =
            !requirement.provider.empty() ? requirement.provider : target.provider;

        ProviderType resolved;
        if (!ResolveModuleProvider(modules, requirement.type, requiredDevice,
                                   requiredRuntime, requiredProvider, resolved)) {
            return false;
        }
    }

    return true;
}

bool IsPreferredTarget(const Registry::BlockRegistration& block,
                       const std::vector<Registry::ModuleRegistration>& modules,
                       const Registry::BlockTarget& lhs,
                       const Registry::BlockTarget& rhs) {
    const bool lhsNative = lhs.runtime == RuntimeType::NATIVE;
    const bool rhsNative = rhs.runtime == RuntimeType::NATIVE;
    if (lhsNative != rhsNative) {
        return lhsNative;
    }

    const bool lhsComplete = ProvidesRequirements(block, modules, lhs, true);
    const bool rhsComplete = ProvidesRequirements(block, modules, rhs, true);
    if (lhsComplete != rhsComplete) {
        return lhsComplete;
    }

    const bool lhsGeneric = lhs.provider == "generic";
    const bool rhsGeneric = rhs.provider == "generic";
    if (lhsGeneric != rhsGeneric) {
        return lhsGeneric;
    }

    if (lhs.runtime != rhs.runtime) {
        return static_cast<U8>(lhs.runtime) < static_cast<U8>(rhs.runtime);
    }

    return lhs.provider < rhs.provider;
}

}  // namespace

struct Registry::Impl {
    Result queueStaticRegistration(std::function<Result()> callback);
    Result drainStaticRegistrations();
    Result discardStaticRegistrations();

    Result registerModule(const std::string& type,
                          DeviceType device,
                          RuntimeType runtime,
                          const ProviderType& provider,
                          Registry::ModuleFactory factory);
    Result registerBlock(const std::string& type,
                         const std::string& domain,
                         const std::string& title,
                         const std::string& summary,
                         const std::string& description,
                         Registry::BlockFactory factory,
                         const std::vector<Registry::BlockModuleRequirement>& moduleRequirements);
    Result registerBenchmark(const std::string& moduleType,
                             Registry::BenchmarkFactory factory,
                             const void* owner);

    Result unregisterModule(const std::string& type,
                            DeviceType device,
                            RuntimeType runtime,
                            const ProviderType& provider);
    Result unregisterBlock(const std::string& type);
    Result unregisterBenchmark(const std::string& moduleType,
                               const void* owner);

    std::vector<Registry::ModuleRegistration> listModules(const std::string& type,
                                                          std::optional<DeviceType> device,
                                                          std::optional<RuntimeType> runtime,
                                                          const ProviderType& provider);
    std::vector<Registry::BlockRegistration> listBlocks(const std::string& type);
    std::vector<Registry::BlockTarget> listBlockTargets(const std::string& type);
    std::vector<Registry::BenchmarkRegistration> listBenchmarks(const std::string& moduleType);

    Result buildModule(const std::string& type,
                       const DeviceType& device,
                       const RuntimeType& runtime,
                       const ProviderType& provider,
                       std::shared_ptr<Module>& module,
                       const std::shared_ptr<Flowgraph::Environment>& environment,
                       const std::shared_ptr<Flowgraph::View>& view);
    Result buildBlockModule(const std::string& type,
                            const DeviceType& device,
                            const RuntimeType& runtime,
                            const ProviderType& provider,
                            std::shared_ptr<Module>& module,
                            const std::shared_ptr<Flowgraph::Environment>& environment,
                            const std::shared_ptr<Flowgraph::View>& view);
    Result buildBlock(const std::string& type, std::shared_ptr<Block>& block);

    std::mutex pendingRegistrationMutex;
    std::recursive_mutex registrationDrainMutex;
    std::vector<std::function<Result()>> pendingRegistrations;

    std::mutex registrationsMutex;
    std::vector<Registry::ModuleRegistration> modules;
    std::vector<Registry::BlockRegistration> blocks;
    std::vector<Registry::BenchmarkRegistration> benchmarks;
};

Registry::Impl& Registry::registry() {
    static Impl impl;
    return impl;
}

Result Registry::Impl::queueStaticRegistration(std::function<Result()> callback) {
    if (!callback) {
        JST_ERROR("[REGISTRY] Cannot queue an empty static registration.");
        return Result::ERROR;
    }

    if (target != nullptr) {
        auto* queue = target;
        queue->push_back(std::move(callback));
        return Result::SUCCESS;
    }

    std::lock_guard<std::mutex> guard(pendingRegistrationMutex);
    pendingRegistrations.push_back(std::move(callback));
    return Result::SUCCESS;
}

Result Registry::Impl::drainStaticRegistrations() {
    std::lock_guard<std::recursive_mutex> guard(registrationDrainMutex);

    std::vector<std::function<Result()>> callbacks;
    {
        std::lock_guard<std::mutex> pendingGuard(pendingRegistrationMutex);
        callbacks.swap(pendingRegistrations);
    }

    ActiveQueueScope queueScope(&callbacks);

    while (!callbacks.empty()) {
        auto pending = std::move(callbacks);
        callbacks.clear();

        for (const auto& callback : pending) {
            try {
                if (callback() != Result::SUCCESS) {
                    return Result::ERROR;
                }
            } catch (const Result& status) {
                JST_ERROR("[REGISTRY] Exception while processing deferred registration: {}", status);
                return Result::ERROR;
            } catch (const std::exception& e) {
                JST_ERROR("[REGISTRY] Exception while processing deferred registration: {}", e.what());
                return Result::ERROR;
            } catch (...) {
                JST_ERROR("[REGISTRY] Unknown exception while processing deferred registration.");
                return Result::ERROR;
            }
        }
    }

    return Result::SUCCESS;
}

Result Registry::Impl::discardStaticRegistrations() {
    std::lock_guard<std::mutex> guard(pendingRegistrationMutex);
    pendingRegistrations.clear();
    return Result::SUCCESS;
}

Result Registry::Impl::registerModule(const std::string& type,
                                      DeviceType device,
                                      RuntimeType runtime,
                                      const ProviderType& provider,
                                      Registry::ModuleFactory factory) {
    JST_TRACE("[REGISTRY] Registering module [Type: {}, Runtime: {}, Device: {}, Provider: {}]", type, runtime, device, provider);

    if (type.empty()) {
        JST_ERROR("[REGISTRY] Empty type for module registration.");
        return Result::ERROR;
    }
    if (device == DeviceType::None) {
        JST_ERROR("[REGISTRY] Invalid device type ('{}') for module '{}'.", device, type);
        return Result::ERROR;
    }
    if (runtime == RuntimeType::NONE) {
        JST_ERROR("[REGISTRY] Invalid runtime type ('{}') for module '{}'.", runtime, type);
        return Result::ERROR;
    }
    if (provider.empty()) {
        JST_ERROR("[REGISTRY] Empty provider for module '{}'.", type);
        return Result::ERROR;
    }
    if (!factory) {
        JST_ERROR("[REGISTRY] Empty factory for module '{}'.", type);
        return Result::ERROR;
    }

    std::lock_guard<std::mutex> guard(registrationsMutex);

    const auto duplicate = std::find_if(modules.begin(), modules.end(), [&](const auto& entry) {
        return entry.type == type &&
               entry.device == device &&
               entry.runtime == runtime &&
               entry.provider == provider;
    });

    if (duplicate != modules.end()) {
        JST_ERROR("[REGISTRY] Module already registered [Type: {}, Device: {}, Runtime: {}, Provider: {}].", type, device, runtime, provider);
        return Result::ERROR;
    }

    modules.push_back({type, device, runtime, provider, std::move(factory)});
    return Result::SUCCESS;
}

Result Registry::Impl::registerBlock(const std::string& type,
                                     const std::string& domain,
                                     const std::string& title,
                                     const std::string& summary,
                                     const std::string& description,
                                     Registry::BlockFactory factory,
                                     const std::vector<Registry::BlockModuleRequirement>& moduleRequirements) {
    JST_TRACE("[REGISTRY] Registering block [Type: {}, Domain: {}]", type, domain);

    if (type.empty()) {
        JST_ERROR("[REGISTRY] Empty type for block registration.");
        return Result::ERROR;
    }
    if (domain.empty()) {
        JST_ERROR("[REGISTRY] Empty domain for block '{}'.", type);
        return Result::ERROR;
    }
    if (!factory) {
        JST_ERROR("[REGISTRY] Empty factory for block '{}'.", type);
        return Result::ERROR;
    }
    if (std::any_of(
            moduleRequirements.begin(),
            moduleRequirements.end(),
            [](const auto& requirement) {
                return requirement.type.empty();
            })) {
        JST_ERROR("[REGISTRY] Empty module requirement for block '{}'.", type);
        return Result::ERROR;
    }

    std::lock_guard<std::mutex> guard(registrationsMutex);

    const auto duplicate = std::find_if(blocks.begin(), blocks.end(), [&](const auto& entry) {
        return entry.type == type;
    });

    if (duplicate != blocks.end()) {
        if (duplicate->domain == domain &&
            duplicate->title == title &&
            duplicate->summary == summary &&
            duplicate->description == description &&
            duplicate->moduleRequirements == moduleRequirements) {
            return Result::SUCCESS;
        }

        JST_ERROR("[REGISTRY] Block already registered [Type: {}].", type);
        return Result::ERROR;
    }

    blocks.push_back({type,
                      domain,
                      title,
                      summary,
                      description,
                      moduleRequirements,
                      std::move(factory)});
    return Result::SUCCESS;
}

Result Registry::Impl::registerBenchmark(const std::string& moduleType,
                                         Registry::BenchmarkFactory factory,
                                         const void* owner) {
    JST_TRACE("[REGISTRY] Registering benchmark [Module: {}]", moduleType);

    if (moduleType.empty()) {
        JST_ERROR("[REGISTRY] Empty module type for benchmark spec registration.");
        return Result::ERROR;
    }
    if (!factory) {
        JST_ERROR("[REGISTRY] Empty benchmark factory for module '{}'.", moduleType);
        return Result::ERROR;
    }
    if (owner == nullptr) {
        JST_ERROR("[REGISTRY] Empty benchmark spec owner for module '{}'.", moduleType);
        return Result::ERROR;
    }

    std::lock_guard<std::mutex> guard(registrationsMutex);

    const auto duplicate = std::find_if(benchmarks.begin(), benchmarks.end(), [&](const auto& entry) {
        return entry.moduleType == moduleType && entry.owner == owner;
    });

    if (duplicate != benchmarks.end()) {
        JST_ERROR("[REGISTRY] Benchmark already registered [Module: {}].", moduleType);
        return Result::ERROR;
    }

    benchmarks.push_back({moduleType, owner, std::move(factory)});
    return Result::SUCCESS;
}

Result Registry::Impl::unregisterModule(const std::string& type,
                                        DeviceType device,
                                        RuntimeType runtime,
                                        const ProviderType& provider) {
    std::lock_guard<std::mutex> guard(registrationsMutex);
    const auto size = modules.size();
    modules.erase(
        std::remove_if(modules.begin(), modules.end(), [&](const auto& entry) {
            return entry.type == type &&
                   entry.device == device &&
                   entry.runtime == runtime &&
                   entry.provider == provider;
        }),
        modules.end());
    return modules.size() == size ? Result::ERROR : Result::SUCCESS;
}

Result Registry::Impl::unregisterBlock(const std::string& type) {
    std::lock_guard<std::mutex> guard(registrationsMutex);
    const auto size = blocks.size();
    blocks.erase(
        std::remove_if(blocks.begin(), blocks.end(), [&](const auto& entry) {
            return entry.type == type;
        }),
        blocks.end());
    return blocks.size() == size ? Result::ERROR : Result::SUCCESS;
}

Result Registry::Impl::unregisterBenchmark(const std::string& moduleType,
                                           const void* owner) {
    std::lock_guard<std::mutex> guard(registrationsMutex);
    const auto size = benchmarks.size();
    benchmarks.erase(
        std::remove_if(benchmarks.begin(), benchmarks.end(), [&](const auto& entry) {
            return entry.moduleType == moduleType && entry.owner == owner;
        }),
        benchmarks.end());
    return benchmarks.size() == size ? Result::ERROR : Result::SUCCESS;
}

std::vector<Registry::ModuleRegistration> Registry::Impl::listModules(const std::string& type,
                                                                      std::optional<DeviceType> device,
                                                                      std::optional<RuntimeType> runtime,
                                                                      const ProviderType& provider) {
    std::lock_guard<std::mutex> guard(registrationsMutex);

    std::vector<Registry::ModuleRegistration> filtered;
    filtered.reserve(modules.size());

    for (const auto& module : modules) {
        if (!type.empty() && module.type != type) {
            continue;
        }

        if (device && module.device != *device) {
            continue;
        }

        if (runtime && module.runtime != *runtime) {
            continue;
        }

        if (!provider.empty() && module.provider != provider) {
            continue;
        }

        filtered.push_back(module);
    }

    return filtered;
}

std::vector<Registry::BlockRegistration> Registry::Impl::listBlocks(const std::string& type) {
    JST_TRACE("[REGISTRY] Listing blocks.");
    std::lock_guard<std::mutex> guard(registrationsMutex);

    std::vector<Registry::BlockRegistration> filtered;
    filtered.reserve(blocks.size());

    for (const auto& block : blocks) {
        if (!type.empty() && block.type != type) {
            continue;
        }

        filtered.push_back(block);
    }

    return filtered;
}

std::vector<Registry::BlockTarget> Registry::Impl::listBlockTargets(const std::string& type) {
    JST_TRACE("[REGISTRY] Listing block targets [Type: {}].", type);
    std::lock_guard<std::mutex> guard(registrationsMutex);

    const auto block = std::find_if(
        blocks.begin(), blocks.end(), [&](const auto& entry) {
            return entry.type == type;
        });
    if (block == blocks.end()) {
        return {};
    }

    std::vector<Registry::BlockTarget> targets;
    auto addTarget = [&](const DeviceType device,
                         const RuntimeType runtime,
                         const ProviderType& provider) {
        const auto duplicate = std::find_if(
            targets.begin(), targets.end(), [&](const auto& target) {
                return target.device == device &&
                       target.runtime == runtime &&
                       target.provider == provider;
            });
        if (duplicate == targets.end()) {
            targets.push_back({device, runtime, provider});
        }
    };

    const bool hasUnconditional = std::any_of(block->moduleRequirements.begin(),
                                              block->moduleRequirements.end(),
                                              [](const auto& requirement) {
                                                  return !requirement.conditional;
                                              });
    if (!hasUnconditional) {
        addTarget(DeviceType::CPU, RuntimeType::NATIVE, "generic");
    }
    for (const auto& module : modules) {
        const auto required = std::find_if(block->moduleRequirements.begin(),
                                           block->moduleRequirements.end(),
                                           [&](const auto& requirement) {
                                               return requirement.type == module.type;
                                           });
        if (required != block->moduleRequirements.end()) {
            addTarget(module.device, module.runtime, module.provider);
        }
    }

    targets.erase(
        std::remove_if(targets.begin(), targets.end(), [&](const auto& target) {
            return !ProvidesRequirements(*block, modules, target, false);
        }),
        targets.end());

    std::vector<DeviceType> deviceOrder;
    for (const auto& target : targets) {
        if (std::find(deviceOrder.begin(), deviceOrder.end(), target.device) == deviceOrder.end()) {
            deviceOrder.push_back(target.device);
        }
    }
    const auto deviceRank = [&](const DeviceType device) {
        return std::find(deviceOrder.begin(), deviceOrder.end(), device) - deviceOrder.begin();
    };
    std::stable_sort(targets.begin(), targets.end(), [&](const auto& lhs, const auto& rhs) {
        if (lhs.device != rhs.device) {
            return deviceRank(lhs.device) < deviceRank(rhs.device);
        }
        return IsPreferredTarget(*block, modules, lhs, rhs);
    });

    return targets;
}

std::vector<Registry::BenchmarkRegistration> Registry::Impl::listBenchmarks(const std::string& moduleType) {
    std::lock_guard<std::mutex> guard(registrationsMutex);

    std::vector<Registry::BenchmarkRegistration> filtered;
    filtered.reserve(benchmarks.size());

    for (const auto& benchmark : benchmarks) {
        if (!moduleType.empty() && benchmark.moduleType != moduleType) {
            continue;
        }

        filtered.push_back(benchmark);
    }

    return filtered;
}

Result Registry::Impl::buildModule(const std::string& type,
                                   const DeviceType& device,
                                   const RuntimeType& runtime,
                                   const ProviderType& provider,
                                   std::shared_ptr<Module>& module,
                                   const std::shared_ptr<Flowgraph::Environment>& environment,
                                   const std::shared_ptr<Flowgraph::View>& view) {
    JST_TRACE("[REGISTRY] Creating module [Type: {}, Device: {}, Runtime: {}, Provider: {}].", type, device, runtime, provider);

    if (device == DeviceType::None) {
        JST_ERROR("[REGISTRY] Invalid device type ('{}') for module '{}'.", device, type);
        return Result::ERROR;
    }
    if (runtime == RuntimeType::NONE) {
        JST_ERROR("[REGISTRY] Invalid runtime type ('{}') for module '{}'.", runtime, type);
        return Result::ERROR;
    }
    if (provider.empty()) {
        JST_ERROR("[REGISTRY] Empty provider for module '{}'.", type);
        return Result::ERROR;
    }

    Registry::ModuleFactory factory;
    {
        std::lock_guard<std::mutex> guard(registrationsMutex);
        const auto it = std::find_if(modules.begin(), modules.end(), [&](const auto& entry) {
            return entry.type == type &&
                   entry.device == device &&
                   entry.runtime == runtime &&
                   entry.provider == provider;
        });
        if (it == modules.end()) {
            JST_ERROR("[REGISTRY] Module not found [Type: {}, Device: {}, Runtime: {}, Provider: {}].", type, device, runtime, provider);
            return Result::ERROR;
        }
        factory = it->factory;
    }

    return InvokeFactory("Module", module, [&]() { return factory(environment, view); });
}

Result Registry::Impl::buildBlockModule(const std::string& type,
                                        const DeviceType& device,
                                        const RuntimeType& runtime,
                                        const ProviderType& provider,
                                        std::shared_ptr<Module>& module,
                                        const std::shared_ptr<Flowgraph::Environment>& environment,
                                        const std::shared_ptr<Flowgraph::View>& view) {
    ProviderType resolved = provider;
    {
        std::lock_guard<std::mutex> guard(registrationsMutex);
        ResolveModuleProvider(modules, type, device, runtime, provider, resolved);
    }

    return buildModule(type, device, runtime, resolved, module, environment, view);
}

Result Registry::Impl::buildBlock(const std::string& type, std::shared_ptr<Block>& block) {
    JST_TRACE("[REGISTRY] Creating block [Type: {}]", type);
    Registry::BlockFactory factory;
    {
        std::lock_guard<std::mutex> guard(registrationsMutex);
        const auto it = std::find_if(blocks.begin(), blocks.end(), [&](const auto& entry) {
            return entry.type == type;
        });
        if (it == blocks.end()) {
            JST_ERROR("[REGISTRY] Block not found [Type: {}]", type);
            return Result::ERROR;
        }
        factory = it->factory;
    }

    return InvokeFactory("Block", block, [&]() { return factory(); });
}

Result Registry::QueueStaticRegistration(std::function<Result()> callback) {
    JST_CHECK(registry().queueStaticRegistration(std::move(callback)));
    return Result::SUCCESS;
}

Result Registry::DrainStaticRegistrations() {
    JST_CHECK(registry().drainStaticRegistrations());
    return Result::SUCCESS;
}

Result Registry::DiscardStaticRegistrations() {
    JST_CHECK(registry().discardStaticRegistrations());
    return Result::SUCCESS;
}

Result Registry::RegisterModule(const std::string& type,
                                DeviceType device,
                                RuntimeType runtime,
                                const ProviderType& provider,
                                ModuleFactory factory) {
    JST_CHECK(registry().registerModule(type, device, runtime, provider, std::move(factory)));
    return Result::SUCCESS;
}

Result Registry::RegisterBlock(const std::string& type,
                               const std::string& domain,
                               const std::string& title,
                               const std::string& summary,
                               const std::string& description,
                               BlockFactory factory,
                               const std::vector<Registry::BlockModuleRequirement>& moduleRequirements) {
    JST_CHECK(registry().registerBlock(type,
                                       domain,
                                       title,
                                       summary,
                                       description,
                                       std::move(factory),
                                       moduleRequirements));
    return Result::SUCCESS;
}

Result Registry::RegisterBenchmark(const std::string& moduleType,
                                   Registry::BenchmarkFactory factory,
                                   const void* owner) {
    JST_CHECK(registry().registerBenchmark(moduleType, std::move(factory), owner));
    return Result::SUCCESS;
}

Result Registry::UnregisterModule(const std::string& type,
                                  DeviceType device,
                                  RuntimeType runtime,
                                  const ProviderType& provider) {
    JST_CHECK(registry().unregisterModule(type, device, runtime, provider));
    return Result::SUCCESS;
}

Result Registry::UnregisterBlock(const std::string& type) {
    JST_CHECK(registry().unregisterBlock(type));
    return Result::SUCCESS;
}

Result Registry::UnregisterBenchmark(const std::string& moduleType,
                                     const void* owner) {
    JST_CHECK(registry().unregisterBenchmark(moduleType, owner));
    return Result::SUCCESS;
}

std::vector<Registry::ModuleRegistration> Registry::ListAvailableModules(const std::string& type,
                                                                         std::optional<DeviceType> device,
                                                                         std::optional<RuntimeType> runtime,
                                                                         const ProviderType& provider) {
    if (registry().drainStaticRegistrations() != Result::SUCCESS) {
        std::abort();
    }
    return registry().listModules(type, device, runtime, provider);
}

std::vector<Registry::BlockRegistration> Registry::ListAvailableBlocks(const std::string& type) {
    if (registry().drainStaticRegistrations() != Result::SUCCESS) {
        std::abort();
    }
    return registry().listBlocks(type);
}

std::vector<Registry::BlockTarget> Registry::ListAvailableBlockTargets(const std::string& type) {
    if (registry().drainStaticRegistrations() != Result::SUCCESS) {
        std::abort();
    }
    return registry().listBlockTargets(type);
}

std::vector<Registry::BenchmarkRegistration> Registry::ListAvailableBenchmarks(const std::string& moduleType) {
    if (registry().drainStaticRegistrations() != Result::SUCCESS) {
        std::abort();
    }
    return registry().listBenchmarks(moduleType);
}

Result Registry::BuildModule(const std::string& type,
                             const DeviceType& device,
                             const RuntimeType& runtime,
                             const ProviderType& provider,
                             std::shared_ptr<Module>& module,
                             const std::shared_ptr<Flowgraph::Environment>& environment,
                             const std::shared_ptr<Flowgraph::View>& view) {
    JST_CHECK(registry().drainStaticRegistrations());
    JST_CHECK(registry().buildModule(type, device, runtime, provider, module, environment, view));
    return Result::SUCCESS;
}

Result Registry::BuildBlockModule(const std::string& type,
                                  const DeviceType& device,
                                  const RuntimeType& runtime,
                                  const ProviderType& provider,
                                  std::shared_ptr<Module>& module,
                                  const std::shared_ptr<Flowgraph::Environment>& environment,
                                  const std::shared_ptr<Flowgraph::View>& view) {
    JST_CHECK(registry().drainStaticRegistrations());
    JST_CHECK(registry().buildBlockModule(type, device, runtime, provider, module, environment, view));
    return Result::SUCCESS;
}

Result Registry::BuildBlock(const std::string& type, std::shared_ptr<Block>& block) {
    JST_CHECK(registry().drainStaticRegistrations());
    JST_CHECK(registry().buildBlock(type, block));
    return Result::SUCCESS;
}

}  // namespace Jetstream
