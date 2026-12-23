#ifndef JETSTREAM_TESTS_SUPPORT_MODULE_GUARD_HH
#define JETSTREAM_TESTS_SUPPORT_MODULE_GUARD_HH

#include <catch2/catch_test_macros.hpp>

#include <memory>
#include <string>
#include <unordered_set>

#include "jetstream/module.hh"
#include "jetstream/runtime.hh"

namespace TestSupport {

struct ModuleGuard {
    std::shared_ptr<Jetstream::Module> module;
    std::unique_ptr<Jetstream::Runtime> runtime;

    ~ModuleGuard() {
        if (runtime) {
            static_cast<void>(runtime->destroy());
        }
        if (module && module->state() == Jetstream::Module::State::CREATED) {
            static_cast<void>(module->destroy());
        }
    }

    Jetstream::Result destroy() {
        if (runtime) {
            const auto runtimeResult = runtime->destroy();
            runtime.reset();
            if (runtimeResult != Jetstream::Result::SUCCESS) {
                return runtimeResult;
            }
        }
        if (module && module->state() == Jetstream::Module::State::CREATED) {
            const auto moduleResult = module->destroy();
            module.reset();
            return moduleResult;
        }
        module.reset();

        return Jetstream::Result::SUCCESS;
    }
};

inline bool StepRuntime(Jetstream::Runtime& runtime, const std::string& moduleName) {
    std::unordered_set<std::string> skipped;
    std::unordered_set<std::string> stalled;
    std::unordered_set<std::string> failed;
    REQUIRE(runtime.compute({moduleName}, skipped, stalled, failed) == Jetstream::Result::SUCCESS);
    REQUIRE(failed.empty());
    return !skipped.contains(moduleName) && !stalled.contains(moduleName);
}

}  // namespace TestSupport

#endif  // JETSTREAM_TESTS_SUPPORT_MODULE_GUARD_HH
