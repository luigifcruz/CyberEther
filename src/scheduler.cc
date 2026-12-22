#include "jetstream/scheduler.hh"
#include "jetstream/detail/scheduler_impl.hh"
#include "jetstream/module.hh"
#include "runtime/timing.hh"

namespace Jetstream {

std::shared_ptr<Scheduler::Impl> SynchronousSchedulerFactory();

Scheduler::Scheduler(const SchedulerType& type) {
    switch (type) {
        case SchedulerType::SYNCHRONOUS:
            impl = SynchronousSchedulerFactory();
            break;
        default:
            JST_FATAL("[SHEDULER] Unknown scheduler type.");
            throw Result::FATAL;
    }
}

Result Scheduler::create(const std::shared_ptr<Instance>& instance) {
    impl->instance = instance;
    impl->timingControl = std::make_shared<Runtime::TimingControl>();

    return impl->create();
}

Result Scheduler::destroy() {
    return impl->destroy();
}

Result Scheduler::start() {
    return impl->start();
}

Result Scheduler::stop() {
    return impl->stop();
}

Result Scheduler::pause() {
    return impl->pause();
}

Result Scheduler::resume() {
    return impl->resume();
}

bool Scheduler::paused() const {
    return impl->paused();
}

std::shared_ptr<Runtime::TimingRequest> Scheduler::requestTiming() {
    return impl->timingControl ? std::make_shared<Runtime::TimingRequest>(impl->timingControl) : nullptr;
}

U64 Scheduler::timingSession() const {
    return impl->timingControl ? impl->timingControl->session.load(std::memory_order_acquire) : 0;
}

Runtime::Timing Scheduler::timing(const std::string& block) const {
    return impl->timingControl ? impl->timingControl->snapshot(block) : Runtime::Timing{};
}

Result Scheduler::add(const std::shared_ptr<Module>& module, const std::string& block, const std::string& localName) {
    JST_DEBUG("[SCHEDULER] Adding module '{}'.", module->name());
    return impl->add(module, block, localName);
}

Result Scheduler::remove(const std::shared_ptr<Module>& module) {
    JST_DEBUG("[SCHEDULER] Removing module '{}'.", module->name());
    return impl->remove(module);
}

Result Scheduler::reload(const std::shared_ptr<Module>& module) {
    JST_DEBUG("[SCHEDULER] Reloading module '{}'.", module->name());
    return impl->reload(module);
}

Result Scheduler::synchronize(const std::function<Result()>& fn) {
    return impl->synchronize(fn);
}

Result Scheduler::read(const std::function<Result()>& fn) {
    return impl->read(fn);
}

Result Scheduler::present(std::unordered_set<std::string>& failedModules) {
    return impl->present(failedModules);
}

Result Scheduler::compute(std::unordered_set<std::string>& failedModules) {
    return impl->compute(failedModules);
}

const char* GetSchedulerName(const SchedulerType& scheduler) {
    switch (scheduler) {
        case SchedulerType::SYNCHRONOUS:
            return "synchronous";
        default:
            return "none";
    }
}

const char* GetSchedulerPrettyName(const SchedulerType& scheduler) {
    switch (scheduler) {
        case SchedulerType::SYNCHRONOUS:
            return "Synchronous";
        default:
            return "None";
    }
}

SchedulerType StringToScheduler(const std::string& scheduler) {
    if (scheduler == "synchronous") {
        return SchedulerType::SYNCHRONOUS;
    } else {
        return SchedulerType::NONE;
    }
}

}  // namespace Jetstream
