#ifndef JETSTREAM_RUNTIME_IMPL_HH
#define JETSTREAM_RUNTIME_IMPL_HH

#include <string>

#include "jetstream/runtime.hh"
#include "jetstream/runtime_context.hh"

#include <atomic>

namespace Jetstream {

struct JETSTREAM_API Runtime::Impl {
 public:
    virtual Result create(const Modules& modules) = 0;
    virtual Result destroy() = 0;

    virtual Result compute(const std::vector<std::string>& modules,
                           std::unordered_set<std::string>& skippedModules,
                           std::unordered_set<std::string>& stalledModules,
                           std::unordered_set<std::string>& failedModules,
                           U64 timingSession) = 0;

 protected:
    std::string name;
    DeviceType device;
    RuntimeType backend;
    std::atomic<bool> computeRunning{false};
    std::atomic<bool> presentRunning{false};
    std::shared_ptr<TimingControl> timingControl;

    static bool hasSkippedInputs(const std::shared_ptr<Module>& module,
                                 const std::unordered_set<std::string>& skippedModules,
                                 const std::unordered_set<std::string>& stalledModules);

    struct Execution {
        Module* module = nullptr;
        std::vector<Module*> partners;
        U64 included = 0;
        bool planned = false;
        bool continuation = false;
        std::vector<Context::Dispatch> stages;

        template<typename Context, typename Handle>
        Result submit(const std::shared_ptr<Context>& context, const Handle& handle, U64 timingSession) {
            if (planned) {
                return context->submitPlan(handle);
            }
            if (!timingSession) {
                return context->computeSubmit(handle);
            }

            struct Reset {
                std::vector<Runtime::Context::Dispatch>*& trace;
                ~Reset() { trace = nullptr; }
            } reset{context->trace};
            context->trace = &stages;
            return context->computeSubmit(handle);
        }

        void fail(std::unordered_set<std::string>& failed) const;
        void commit() const;
    };

    void record(const Execution& execution, U64 session, F32 elapsedMs, bool skipped, bool estimated = false);
    void recordRetry(const std::string& module, U64 session, Result result);
    void recordWait(U64 session, const char* label, F64 elapsedMs);

    struct Sequence {
        const Modules& modules;
        const std::vector<std::string>& names;
        const std::unordered_set<std::string>& skipped;
        const std::unordered_set<std::string>& stalled;
        U64 timingSession;

        Execution next(U64& index);

        std::vector<Context::Plan::Step> steps;
        std::vector<Context::Dispatch> stages;
        U64 cursor = 0;
    };

    friend class Runtime;
};

}  // namespace Jetstream

#endif  // JETSTREAM_RUNTIME_IMPL_HH
