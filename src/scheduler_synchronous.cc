// Synchronous Scheduler Implementation
//
// Coordinates compute and present threads with the following guarantees:
//   - Present waits at most kPresentWait for compute to reach a segment boundary, then
//     skips the frame. It always withdraws its request before returning.
//   - Present has priority: compute parks at segment boundaries while present wants in,
//     and never waits for a later frame. Pause releases a park before the first segment,
//     a cycle that already started keeps yielding until it completes.
//   - Present capture copies compute data under each surface domain's data lock within
//     one shared kPresentWait budget; submit runs every frame without it and is only
//     excluded by state modifications.
//   - State modifications (add/remove/reload) safely quiesce worker domains and halt
//     compute and present before mutating topology.
//   - Compute polling (hasPendingCompute) doesn't hold locks, allowing fast state changes.
//   - Branches run independently: a module runs only when every input is fresh, and a
//     producer waits until every consumer has read its output.
//   - Every output carries the source frames it derives from, and a join only pairs inputs
//     whose shared sources agree. Outputs only move forward, so an input older than what
//     another input has already delivered can never pair and is discarded, emitting an
//     empty output for the discarded frames.
//   - A skip emits an empty output that flows downstream without compute. A module that
//     receives one waits for a frame on every input and drops them all together, so every
//     module consumes exactly one frame per input per step. A throttled module that is not
//     due drops its frames the same way.
//   - Graphs are partitioned into independent clock domains cut at BUFFERED boundaries.
//     Domain 0 runs on the Instance::compute() thread; extra domains run on parked
//     Platform::WorkerThreads when started, crossing boundaries via an offer/ack channel.
//   - Idle cycles report their next throttle deadline instead of sleeping, so each
//     compute thread sleeps once per round only when idle.

#include <jetstream/detail/scheduler_impl.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/runtime.hh>
#include <jetstream/module.hh>
#include <jetstream/instance.hh>
#include <jetstream/logger.hh>
#include <jetstream/platform.hh>
#include <jetstream/viewport/adapters/generic.hh>
#include "runtime/timing.hh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <ranges>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Jetstream {

namespace {

constexpr auto kPresentWait = std::chrono::milliseconds(2);
constexpr auto kPresentPoll = std::chrono::microseconds(250);
constexpr auto kReadWait = std::chrono::milliseconds(500);
constexpr auto kWorkerIdleTimeout = std::chrono::milliseconds(100);
constexpr U64 kNoDomain = ~static_cast<U64>(0);

thread_local SynchronousScheduler* activeSchedulerCall = nullptr;

struct SchedulerCallScope {
    SynchronousScheduler* previous = nullptr;
    explicit SchedulerCallScope(SynchronousScheduler* current) : previous(activeSchedulerCall) {
        activeSchedulerCall = current;
    }
    ~SchedulerCallScope() {
        activeSchedulerCall = previous;
    }
};

}  // namespace

struct SynchronousScheduler : public Scheduler::Impl {
 public:
    ~SynchronousScheduler() override;

    Result create() override;
    Result destroy() override;
    Result start() override;
    Result stop() override;
    Result pause() override;
    Result resume() override;
    bool paused() const override;

    Result add(const std::shared_ptr<Module>& module, const std::string& block, const std::string& localName) override;
    Result remove(const std::shared_ptr<Module>& module) override;
    Result reload(const std::shared_ptr<Module>& module) override;
    Result synchronize(const std::function<Result()>& fn) override;
    Result read(const std::function<Result()>& fn) override;

    Result present(std::unordered_set<std::string>& failedModules) override;
    Result compute(std::unordered_set<std::string>& failedModules) override;

 private:
    using Clock = std::chrono::steady_clock;
    using Stamp = std::vector<std::pair<U64, U64>>;

    struct BoundaryChannel {
        std::atomic<U64> offeredSequence{0};
        std::atomic<U64> ackedSequence{0};
        U64 producer = 0;
        U64 timingLink = 0;
    };

    struct Node {
        std::string name;
        U64 timingIndex = 0;
        U64 firstLink = 0;
        std::vector<U64> producers;
        std::vector<U64> reads;
        std::vector<U64> aliases;
        std::vector<U64> consumers;
        std::vector<U64> views;
        BoundaryChannel* incomingChannel = nullptr;
        std::vector<BoundaryChannel*> outgoingChannels;
        U64 pendingAckSequence = 0;
        bool constant = false;
        bool fixed = false;
        bool settled = false;
        bool throttled = false;
        bool async = false;
        bool ranWithFreshInputs = false;
        bool retrying = false;
        bool empty = true;
        bool skipped = false;
        bool surface = false;
        U64 sequence = 0;
        U64 frame = 0;
        Stamp stamp;
        Clock::time_point deadline{};
    };

    struct RuntimeSegment {
        std::shared_ptr<Runtime> runtime;
        std::vector<U64> nodes;
    };

    struct Domain {
        U64 timingSession = 0;
        std::shared_mutex dataMutex;
        std::mutex sharedMutex;
        std::condition_variable computeCond;
        bool presentSync = false;
        bool computeSync = false;
        std::atomic<bool> presentWantsIn{false};
        std::atomic<bool> retired{false};
        std::atomic<bool> errored{false};

        std::vector<Node> nodes;
        std::vector<U64> sourceNodes;
        std::vector<std::string> presentModules;
        std::vector<U8> selectedNodes;
        std::vector<Stamp> projectedStamps;
        Stamp newestStamp;
        Stamp lostStamp;
        U64 stateVersion = 1;
        mutable std::vector<U64> heldVersions;
        mutable std::vector<U8> heldValues;
        mutable std::vector<U64> currentVersions;
        mutable std::vector<U8> currentValues;
        std::vector<RuntimeSegment> runtimes;
    };

    struct Worker {
        Platform::WorkerThread thread;
        std::atomic<U64> assignedDomain{kNoDomain};
        bool active = false;
    };

    struct PendingError {
        Result result = Result::SUCCESS;
        U64 generation = 0;
        std::unordered_set<std::string> failedModules;
        std::string diagnostic;
    };

    Result capture(std::unordered_set<std::string>& failedModules);
    Result submit(std::unordered_set<std::string>& failedModules);
    Result computeDomain(U64 domainIndex,
                         std::unordered_set<std::string>& failedModules,
                         bool reportRound,
                         bool serialMode,
                         bool& domainProgressed,
                         Clock::time_point& domainDeadline);
    void workerLoop(Worker& worker);
    void quiesceWorkers();
    void resumeWorkers(U64 domainCount);
    Result syncWorkerCount(U64 neededWorkers);
    void stopWorkers();
    bool isWorkerQuiesceRequested() const;
    void recordPendingError(Result result,
                            U64 errorGeneration,
                            std::unordered_set<std::string> failed,
                            const std::string& diagnostic);
    bool consumePendingError(Result& result, std::unordered_set<std::string>& failedModules);
    void clearPendingErrors();

    void haltAll();
    void resumeAll();
    bool isComputeHalted() const;
    bool isPresentHalted() const;
    void waitComputeHalt();
    U64 currentGeneration() const;
    void incrementGeneration();
    void requestDomainPresentEntry(Domain& domain);
    void clearDomainPresentRequest(Domain& domain);
    void clearAllPresentRequestsLocked();
    void wakeAllHandoffs();
    void requestRead();
    void clearReadRequest();
    bool isReadRequested() const;
    bool isStopping() const;
    void waitForPresentToFinish(Domain& domain, std::unique_lock<std::mutex>& lock);
    bool waitForPresentTurn(Clock::time_point deadline);
    bool waitForReadTurn(Clock::time_point deadline);
    void yieldToWaiters(Domain& domain, bool cycleStarted);
    void notifyPresentWaiters();
    void wakePresent();
    void wakeSurface();
    Result lockState(const std::function<Result()>& func);

    Result rebuildOrder();
    Result rebuildRuntimes();
    void destroyRuntimes();
    void touch(Domain& domain);
    bool isDue(const Node& node, const Clock::time_point& now) const;
    bool isCurrent(const Domain& domain, U64 index) const;
    bool isFresh(const Domain& domain, const Node& node, U64 slot) const;
    bool isAvailable(const Domain& domain, const Node& node, U64 slot) const;
    bool isHeld(const Domain& domain, U64 index, const Clock::time_point& now) const;
    const Stamp& stampOf(const Domain& domain, U64 index) const;
    bool align(Domain& domain, U64 index, const Clock::time_point& now, bool& progressed);
    bool hasEmptyInput(const Domain& domain, const Node& node) const;
    bool bubble(Domain& domain, U64 index, bool whole);
    bool isRunnable(Domain& domain,
                    U64 index,
                    const std::vector<U8>& readyNodes,
                    const std::vector<U8>& acceptInputNodes,
                    const Clock::time_point& now,
                    bool& progressed);
    void project(Domain& domain, U64 index);
    bool advance(Domain& domain,
                 const RuntimeSegment& segment,
                 const std::unordered_set<std::string>& skippedModules,
                 const std::unordered_set<std::string>& stalledModules,
                 const Clock::time_point& now);
    void settle(Domain& domain, Node& node);
    Clock::time_point domainIdleDeadline(Domain& domain, const Clock::time_point& cycleStart);

    std::mutex stateMutex;
    std::shared_mutex topologyMutex;
    std::mutex surfaceMutex;

    std::atomic_flag computeHalt = ATOMIC_FLAG_INIT;
    std::atomic_flag presentHalt = ATOMIC_FLAG_INIT;
    std::atomic<U64> readRequests{0};
    std::atomic<bool> presentable{false};
    std::mutex handoffMutex;
    std::condition_variable handoffCond;
    std::mutex presentWaitMutex;
    std::condition_variable presentWaitCond;
    std::atomic<bool> stopping{false};
    std::atomic<bool> started{false};
    std::atomic<bool> pausing{false};
    std::atomic<U64> generation{0};
    std::weak_ptr<Viewport::Generic> viewport;

    std::mutex workerMutex;
    std::condition_variable workerCond;
    std::condition_variable quiesceCond;
    std::atomic<bool> workerQuiesceFlag{false};
    bool workerQuiesceRequested = false;
    bool workerShutdown = false;
    U64 activeWorkerCount = 0;
    std::vector<std::unique_ptr<Worker>> workers;

    std::mutex errorMutex;
    std::deque<PendingError> pendingErrors;

    std::unordered_map<std::string, std::shared_ptr<Module>> modules;
    std::vector<std::shared_ptr<Domain>> domains;
    std::vector<std::unique_ptr<BoundaryChannel>> channels;
    std::vector<std::string> presentModules;

    static constexpr std::chrono::milliseconds throttleInterval{100};
};

SynchronousScheduler::~SynchronousScheduler() {
    stopping.store(true, std::memory_order_release);
    started.store(false, std::memory_order_release);
    stopWorkers();
}

Result SynchronousScheduler::create() {
    JST_DEBUG("[SCHEDULER_SYNCHRONOUS] Creating scheduler.");
    stopping.store(false, std::memory_order_release);
    started.store(false, std::memory_order_release);

    if (instance) {
        std::shared_ptr<Viewport::Generic> instanceViewport;
        JST_CHECK(instance->viewportGet(instanceViewport));
        viewport = instanceViewport;
    }

    return Result::SUCCESS;
}

Result SynchronousScheduler::destroy() {
    {
        std::lock_guard stateLock(stateMutex);
        stopping.store(true, std::memory_order_release);
        started.store(false, std::memory_order_release);
        stopWorkers();
    }

    JST_CHECK(lockState([&] {
        JST_DEBUG("[SCHEDULER_SYNCHRONOUS] Destroying scheduler.");

        Result result = Result::SUCCESS;
        for (auto& domain : std::ranges::reverse_view(domains)) {
            for (auto& segment : std::ranges::reverse_view(domain->runtimes)) {
                if (segment.runtime) {
                    const auto destroyResult = segment.runtime->destroy();
                    if (result == Result::SUCCESS &&
                        destroyResult != Result::SUCCESS &&
                        destroyResult != Result::RELOAD) {
                        result = destroyResult;
                    }
                }
            }
            domain->runtimes.clear();
        }

        domains.clear();
        channels.clear();
        presentModules.clear();
        modules.clear();
        clearPendingErrors();

        return result;
    }));

    return Result::SUCCESS;
}

Result SynchronousScheduler::start() {
    std::lock_guard stateLock(stateMutex);

    quiesceWorkers();
    haltAll();

    struct ResumeGuard {
        SynchronousScheduler& scheduler;
        U64 domainCount = 0;

        ~ResumeGuard() {
            scheduler.resumeAll();
            scheduler.resumeWorkers(domainCount);
        }
    } resumeGuard{*this, 0};

    U64 domainCount = 0;
    {
        std::unique_lock topoLock(topologyMutex);
        domainCount = domains.size();
    }

    {
        std::lock_guard lock(workerMutex);
        workerShutdown = false;
    }

    if (domainCount > 1) {
        JST_CHECK(syncWorkerCount(domainCount - 1));
    }

    {
        std::unique_lock topoLock(topologyMutex);
        stopping.store(false, std::memory_order_release);
        started.store(true, std::memory_order_release);
        incrementGeneration();
        domainCount = domains.size();

        for (const auto& domain : domains) {
            clearDomainPresentRequest(*domain);
            {
                std::lock_guard lock(domain->sharedMutex);
                domain->presentSync = false;
                domain->computeSync = false;
            }
            domain->errored.store(false, std::memory_order_release);
        }
    }

    clearPendingErrors();
    resumeGuard.domainCount = domainCount;

    Scheduler::Context::NotifyPendingCompute();

    return Result::SUCCESS;
}

Result SynchronousScheduler::stop() {
    stopping.store(true, std::memory_order_release);
    started.store(false, std::memory_order_release);

    wakeAllHandoffs();
    notifyPresentWaiters();
    workerCond.notify_all();
    Scheduler::Context::NotifyPendingCompute();

    if (activeSchedulerCall == this) {
        return Result::SUCCESS;
    }

    std::lock_guard stateLock(stateMutex);

    stopping.store(true, std::memory_order_release);
    started.store(false, std::memory_order_release);

    {
        std::shared_lock topoLock(topologyMutex, std::try_to_lock);
        if (topoLock.owns_lock()) {
            for (const auto& domain : domains) {
                clearDomainPresentRequest(*domain);
                domain->computeCond.notify_all();
            }
        }
    }

    stopWorkers();

    return Result::SUCCESS;
}

Result SynchronousScheduler::pause() {
    {
        std::lock_guard lock(handoffMutex);
        pausing.store(true, std::memory_order_release);
    }
    handoffCond.notify_all();
    Scheduler::Context::NotifyPendingCompute();

    return Result::SUCCESS;
}

Result SynchronousScheduler::resume() {
    pausing.store(false, std::memory_order_release);
    {
        std::lock_guard lock(workerMutex);
    }
    workerCond.notify_all();
    Scheduler::Context::NotifyPendingCompute();

    return Result::SUCCESS;
}

bool SynchronousScheduler::paused() const {
    return pausing.load(std::memory_order_acquire);
}

Result SynchronousScheduler::add(const std::shared_ptr<Module>& module,
                                 const std::string& block,
                                 const std::string& localName) {
    if ((module->taint() & Module::Taint::SURFACE) != Module::Taint::CLEAN) {
        const auto& ctx = module->context();
        if (!ctx || !ctx->scheduler()) {
            JST_ERROR("[SCHEDULER_SYNCHRONOUS] Surface module '{}' requires a scheduler context.", module->name());
            return Result::ERROR;
        }
        JST_CHECK(ctx->scheduler()->presentInitialize());
    }

    bool inserted = false;
    const Result addResult = lockState([&] {
        if (modules.contains(module->name())) {
            JST_ERROR("[SCHEDULER_SYNCHRONOUS] Module '{}' already exists.", module->name());
            return Result::ERROR;
        }

        modules[module->name()] = module;
        timingControl->assign(module->name(), {block, localName, module});

        const auto rollback = [&]() -> Result {
            modules.erase(module->name());
            timingControl->release(module->name());
            JST_CHECK(this->rebuildOrder());
            return this->rebuildRuntimes();
        };

        auto result = this->rebuildOrder();
        if (result == Result::SUCCESS) {
            result = this->rebuildRuntimes();
        }

        if (result != Result::SUCCESS) {
            const auto rollbackResult = rollback();
            if (rollbackResult != Result::SUCCESS) {
                JST_ERROR("[SCHEDULER_SYNCHRONOUS] Failed to rollback add for module '{}'.", module->name());
                return rollbackResult;
            }

            return result;
        }

        inserted = true;

        return Result::SUCCESS;
    });

    if (addResult != Result::SUCCESS) {
        if (inserted) {
            (void)remove(module);
        }
        return addResult;
    }

    return Result::SUCCESS;
}

Result SynchronousScheduler::remove(const std::shared_ptr<Module>& module) {
    JST_CHECK(lockState([&] {
        if (!modules.contains(module->name())) {
            return Result::SUCCESS;
        }

        modules.erase(module->name());
        const Result orderResult = this->rebuildOrder();
        timingControl->release(module->name());
        if (orderResult != Result::SUCCESS) {
            destroyRuntimes();
            return orderResult;
        }
        JST_CHECK(this->rebuildRuntimes());

        return Result::SUCCESS;
    }));

    return Result::SUCCESS;
}

Result SynchronousScheduler::reload(const std::shared_ptr<Module>&) {
    JST_CHECK(lockState([&] {
        const Result orderResult = this->rebuildOrder();
        if (orderResult != Result::SUCCESS) {
            destroyRuntimes();
            return orderResult;
        }
        JST_CHECK(this->rebuildRuntimes());

        return Result::SUCCESS;
    }));

    return Result::SUCCESS;
}

Result SynchronousScheduler::synchronize(const std::function<Result()>& fn) {
    if (!fn) {
        return Result::SUCCESS;
    }

    return lockState(fn);
}

Result SynchronousScheduler::read(const std::function<Result()>& fn) {
    if (!fn) {
        return Result::SUCCESS;
    }

    SchedulerCallScope callScope(this);

    struct ReadRequest {
        SynchronousScheduler& scheduler;
        explicit ReadRequest(SynchronousScheduler& scheduler) : scheduler(scheduler) {
            scheduler.requestRead();
        }
        ~ReadRequest() {
            scheduler.clearReadRequest();
        }
    } request(*this);

    const auto deadline = Clock::now() + kReadWait;

    while (true) {
        {
            std::shared_lock topoLock(topologyMutex, std::try_to_lock);
            if (topoLock.owns_lock()) {
                std::vector<std::shared_lock<std::shared_mutex>> dataLocks;
                std::vector<std::unique_lock<std::mutex>> sharedLocks;
                dataLocks.reserve(domains.size());
                sharedLocks.reserve(domains.size());

                bool acquiredAll = true;
                for (const auto& domain : domains) {
                    std::shared_lock dataLock(domain->dataMutex, std::try_to_lock);
                    if (!dataLock.owns_lock()) {
                        acquiredAll = false;
                        break;
                    }
                    std::unique_lock sharedLock(domain->sharedMutex, std::try_to_lock);
                    if (!sharedLock.owns_lock()) {
                        acquiredAll = false;
                        break;
                    }
                    dataLocks.push_back(std::move(dataLock));
                    sharedLocks.push_back(std::move(sharedLock));
                }

                if (acquiredAll) {
                    return fn();
                }
            }
        }

        if (!waitForReadTurn(deadline)) {
            return Result::TIMEOUT;
        }
    }
}

Result SynchronousScheduler::present(std::unordered_set<std::string>& failedModules) {
    SchedulerCallScope callScope(this);
    failedModules.clear();

    if (isStopping() || isPresentHalted() || !presentable.load(std::memory_order_acquire)) {
        return Result::SUCCESS;
    }

    JST_CHECK(capture(failedModules));

    return submit(failedModules);
}

Result SynchronousScheduler::capture(std::unordered_set<std::string>& failedModules) {
    const auto deadline = Clock::now() + kPresentWait;

    U64 localGeneration = 0;
    std::vector<std::shared_ptr<Domain>> surfaceDomains;
    {
        std::shared_lock topoLock(topologyMutex, std::try_to_lock);
        if (!topoLock.owns_lock() || isStopping() || isPresentHalted()) {
            return Result::SUCCESS;
        }

        localGeneration = currentGeneration();
        for (const auto& domain : domains) {
            if (!domain->presentModules.empty()) {
                surfaceDomains.push_back(domain);
            }
        }
    }

    if (surfaceDomains.empty()) {
        return Result::SUCCESS;
    }

    std::vector<U8> captured(surfaceDomains.size(), 0);
    U64 remaining = surfaceDomains.size();

    struct RequestWithdrawGuard {
        SynchronousScheduler& scheduler;
        const std::vector<std::shared_ptr<Domain>>& domains;
        const std::vector<U8>& captured;

        ~RequestWithdrawGuard() {
            for (U64 i = 0; i < domains.size(); ++i) {
                if (captured[i] == 0) {
                    scheduler.clearDomainPresentRequest(*domains[i]);
                }
            }
        }
    } withdrawGuard{*this, surfaceDomains, captured};

    bool firstPass = true;

    while (remaining > 0) {
        if (!firstPass && Clock::now() >= deadline) {
            wakePresent();
            return Result::SUCCESS;
        }
        firstPass = false;

        bool madeProgress = false;
        {
            std::shared_lock topoLock(topologyMutex, std::try_to_lock);
            if (!topoLock.owns_lock() || isStopping() || isPresentHalted() ||
                currentGeneration() != localGeneration) {
                return Result::SUCCESS;
            }

            for (U64 i = 0; i < surfaceDomains.size(); ++i) {
                if (captured[i] != 0) {
                    continue;
                }

                auto& domain = *surfaceDomains[i];
                std::shared_lock dataLock(domain.dataMutex, std::try_to_lock);
                std::unique_lock sharedLock = dataLock.owns_lock()
                    ? std::unique_lock(domain.sharedMutex, std::try_to_lock)
                    : std::unique_lock<std::mutex>();

                if (!sharedLock.owns_lock() || domain.computeSync) {
                    continue;
                }

                if (isStopping() || isPresentHalted()) {
                    return Result::SUCCESS;
                }

                domain.presentSync = true;
                clearDomainPresentRequest(domain);

                struct CaptureGuard {
                    Domain& domain;
                    std::unique_lock<std::mutex>& sharedLock;
                    std::shared_lock<std::shared_mutex>& dataLock;

                    ~CaptureGuard() {
                        domain.presentSync = false;
                        if (sharedLock.owns_lock()) {
                            sharedLock.unlock();
                        }
                        if (dataLock.owns_lock()) {
                            dataLock.unlock();
                        }
                        domain.computeCond.notify_all();
                    }
                } captureGuard{domain, sharedLock, dataLock};

                Result result = Result::SUCCESS;
                for (const auto& name : domain.presentModules) {
                    const auto& mod = modules.at(name);
                    result = mod->context()->scheduler()->presentCapture();
                    if (result != Result::SUCCESS && result != Result::RELOAD) {
                        failedModules.insert(name);
                        break;
                    }
                }

                captured[i] = 1;
                remaining -= 1;
                madeProgress = true;

                if (result != Result::SUCCESS && result != Result::RELOAD) {
                    return result;
                }
            }

            if (remaining == 0) {
                break;
            }

            if (Clock::now() >= deadline || isStopping() || isPresentHalted()) {
                topoLock.unlock();
                wakePresent();
                return Result::SUCCESS;
            }

            for (U64 i = 0; i < surfaceDomains.size(); ++i) {
                if (captured[i] == 0) {
                    requestDomainPresentEntry(*surfaceDomains[i]);
                }
            }
        }

        if (!madeProgress && !waitForPresentTurn(deadline)) {
            wakePresent();
            return Result::SUCCESS;
        }
    }

    return Result::SUCCESS;
}

Result SynchronousScheduler::submit(std::unordered_set<std::string>& failedModules) {
    std::unique_lock surfaceLock(surfaceMutex, std::try_to_lock);
    std::shared_lock topoLock(topologyMutex, std::try_to_lock);
    if (!surfaceLock.owns_lock() || !topoLock.owns_lock() || isStopping() || isPresentHalted()) {
        return Result::SUCCESS;
    }

    for (const auto& name : presentModules) {
        const auto& mod = modules.at(name);
        const Result result = mod->context()->scheduler()->presentSubmit();
        if (result != Result::SUCCESS && result != Result::RELOAD) {
            failedModules.insert(name);
            return result;
        }
    }

    return Result::SUCCESS;
}

Result SynchronousScheduler::compute(std::unordered_set<std::string>& failedModules) {
    SchedulerCallScope callScope(this);
    failedModules.clear();

    {
        Result pendingResult = Result::SUCCESS;
        if (consumePendingError(pendingResult, failedModules)) {
            return pendingResult;
        }
    }

    if (isComputeHalted()) {
        waitComputeHalt();
        return Result::SUCCESS;
    }

    if (isStopping()) {
        std::shared_lock topoLock(topologyMutex, std::try_to_lock);
        if (topoLock.owns_lock()) {
            clearAllPresentRequestsLocked();
        }
        return Result::SUCCESS;
    }

    if (paused()) {
        return Result::SUCCESS;
    }

    const bool threaded = started.load(std::memory_order_acquire);

    if (threaded) {
        JST_LOG_LAST_ERROR().clear();
        bool progressed = false;
        Clock::time_point deadline = Clock::time_point::max();
        const Result result = computeDomain(0, failedModules, true, false, progressed, deadline);
        if (result != Result::SUCCESS) {
            return result;
        }

        Result pendingResult = Result::SUCCESS;
        if (consumePendingError(pendingResult, failedModules)) {
            return pendingResult;
        }

        return Result::SUCCESS;
    }

    // Serial stepping mode (when start() was not called).

    U64 domainCount = 0;
    U64 serialGeneration = 0;
    {
        std::shared_lock topoLock(topologyMutex);
        if (started.load(std::memory_order_acquire)) {
            return Result::SUCCESS;
        }
        serialGeneration = currentGeneration();
        domainCount = domains.size();
    }

    if (domainCount == 0) {
        return Result::SUCCESS;
    }

    bool anyProgressed = false;
    Clock::time_point minDeadline = Clock::time_point::max();

    for (U64 domainIndex = 0; domainIndex < domainCount; ++domainIndex) {
        if (started.load(std::memory_order_acquire) || currentGeneration() != serialGeneration) {
            break;
        }

        bool domainProgressed = false;
        Clock::time_point domainDeadline = Clock::time_point::max();
        const Result result = computeDomain(domainIndex,
                                            failedModules,
                                            false,
                                            true,
                                            domainProgressed,
                                            domainDeadline);
        anyProgressed |= domainProgressed;
        minDeadline = std::min(minDeadline, domainDeadline);

        if (result != Result::SUCCESS) {
            if (anyProgressed) {
                ReportComputeProgress();
            }
            return result;
        }

        if (isStopping() || isComputeHalted() || paused() ||
            started.load(std::memory_order_acquire) || currentGeneration() != serialGeneration) {
            break;
        }
    }

    if (anyProgressed) {
        ReportComputeProgress();
        return Result::SUCCESS;
    }

    if (isStopping()) {
        std::shared_lock topoLock(topologyMutex, std::try_to_lock);
        if (topoLock.owns_lock()) {
            clearAllPresentRequestsLocked();
        }
        return Result::SUCCESS;
    }

    if (minDeadline < Clock::time_point::max()) {
        ReportComputeDeadline(minDeadline);
    }

    return Result::SUCCESS;
}

Result SynchronousScheduler::computeDomain(const U64 domainIndex,
                                           std::unordered_set<std::string>& failedModules,
                                           const bool reportRound,
                                           const bool serialMode,
                                           bool& domainProgressed,
                                           Clock::time_point& domainDeadline) {
    domainProgressed = false;
    domainDeadline = Clock::time_point::max();

    // Phase 1: Snapshot source modules.

    struct SourcePoll {
        U64 index;
        U64 timingIndex;
        std::shared_ptr<Module> module;
        bool async;
    };

    std::shared_ptr<Domain> domain;
    std::vector<SourcePoll> localSourceModules;
    std::vector<U8> readyNodes;
    std::vector<U8> acceptInputNodes;
    U64 localGeneration = 0;
    U64 pollSession = 0;
    U64 localRuntimeCount = 0;
    {
        std::shared_lock topoLock(topologyMutex);

        if (isComputeHalted() || isWorkerQuiesceRequested() || domainIndex >= domains.size()) {
            return Result::SUCCESS;
        }

        if (serialMode && started.load(std::memory_order_acquire)) {
            return Result::SUCCESS;
        }

        domain = domains[domainIndex];
        localGeneration = currentGeneration();
        pollSession = timingControl->session.load(std::memory_order_acquire);

        std::shared_lock dataLock(domain->dataMutex);

        localRuntimeCount = domain->runtimes.size();
        if (localRuntimeCount == 0) {
            return Result::SUCCESS;
        }

        if (isComputeHalted() || isWorkerQuiesceRequested()) {
            return Result::SUCCESS;
        }

        readyNodes.assign(domain->nodes.size(), 0);
        acceptInputNodes.assign(domain->nodes.size(), 1);

        for (const auto index : domain->sourceNodes) {
            if (!domain->nodes[index].settled) {
                localSourceModules.push_back({
                    index,
                    domain->nodes[index].timingIndex,
                    modules.at(domain->nodes[index].name),
                    domain->nodes[index].async,
                });
            }
        }
    }

    // Phase 2: Poll source modules (no lock held, must return promptly).

    for (const auto& entry : localSourceModules) {
        const U64 index = entry.index;
        const auto& mod = entry.module;

        if (isStopping()) {
            clearDomainPresentRequest(*domain);
            return Result::SUCCESS;
        }

        if (isComputeHalted() || isWorkerQuiesceRequested()) {
            return Result::SUCCESS;
        }

        if (currentGeneration() != localGeneration || paused() ||
            (serialMode && started.load(std::memory_order_acquire))) {
            return Result::SUCCESS;
        }

        const auto& ctx = mod->context();

        if (!ctx || !ctx->scheduler()) {
            if (entry.async) {
                acceptInputNodes[index] = 0;
            } else {
                readyNodes[index] = 1;
            }
            continue;
        }

        if (entry.async) {
            try {
                acceptInputNodes[index] = ctx->scheduler()->bufferAcceptsInput() ? 1 : 0;
            } catch (...) {
                failedModules.insert(mod->name());
                throw;
            }

            if (isComputeHalted() || isWorkerQuiesceRequested()) {
                return Result::SUCCESS;
            }

            if (currentGeneration() != localGeneration || paused() ||
                (serialMode && started.load(std::memory_order_acquire))) {
                return Result::SUCCESS;
            }
        }

        Result result = Result::SUCCESS;
        try {
            result = ctx->scheduler()->hasPendingCompute();
        } catch (...) {
            failedModules.insert(mod->name());
            throw;
        }

        if (isComputeHalted() || isWorkerQuiesceRequested()) {
            return Result::SUCCESS;
        }

        if (currentGeneration() != localGeneration || paused() ||
            (serialMode && started.load(std::memory_order_acquire))) {
            return Result::SUCCESS;
        }

        if (result == Result::YIELD || result == Result::TIMEOUT) {
            timingControl->recordPoll(pollSession, entry.timingIndex);
            continue;
        }

        if (result != Result::SUCCESS && result != Result::RELOAD) {
            failedModules.insert(mod->name());
            return result;
        }

        readyNodes[index] = 1;
    }

    // Phase 3: Execute runnable modules with priority yield mechanism.

    Result result = Result::SUCCESS;
    std::unordered_set<std::string> skippedModules;
    std::unordered_set<std::string> stalledModules;
    bool progressed = false;
    bool cycleStarted = false;
    const auto now = Clock::now();

    {
        std::shared_lock topoLock(topologyMutex);
        if (currentGeneration() != localGeneration || isComputeHalted() || isWorkerQuiesceRequested() ||
            (serialMode && started.load(std::memory_order_acquire))) {
            return Result::SUCCESS;
        }
        std::unique_lock dataLock(domain->dataMutex);
        touch(*domain);
    }

    for (U64 i = 0; i < localRuntimeCount; ++i) {
        std::vector<std::string> pendingModules;

        // Priority Yield: Check if present or a reader wants in before each segment.

        if (domain->presentWantsIn.load(std::memory_order_acquire) || isReadRequested()) {
            yieldToWaiters(*domain, cycleStarted);

            if (isStopping()) {
                return Result::SUCCESS;
            }

            if (isComputeHalted() || isWorkerQuiesceRequested() ||
                domain->retired.load(std::memory_order_acquire) ||
                (!cycleStarted && paused()) ||
                (serialMode && started.load(std::memory_order_acquire))) {
                return Result::SUCCESS;
            }
        }

        {
            std::shared_lock topoLock(topologyMutex);
            if (currentGeneration() != localGeneration || (!cycleStarted && paused()) ||
                (serialMode && started.load(std::memory_order_acquire))) {
                return Result::SUCCESS;
            }

            if (isComputeHalted() || isWorkerQuiesceRequested() || domain->nodes.empty()) {
                return Result::SUCCESS;
            }

            std::unique_lock dataLock(domain->dataMutex);

            if (currentGeneration() != localGeneration || (!cycleStarted && paused()) ||
                (serialMode && started.load(std::memory_order_acquire))) {
                return Result::SUCCESS;
            }

            if (isComputeHalted() || isWorkerQuiesceRequested() || domain->nodes.empty()) {
                return Result::SUCCESS;
            }

            const auto& segment = domain->runtimes[i];
            domain->timingSession = timingControl->session.load(std::memory_order_acquire);
            pendingModules.reserve(segment.nodes.size());

            for (const auto index : segment.nodes) {
                if (isRunnable(*domain, index, readyNodes, acceptInputNodes, now, progressed)) {
                    domain->selectedNodes[index] = 1;
                    project(*domain, index);
                    pendingModules.push_back(domain->nodes[index].name);
                }
            }

            if (pendingModules.empty()) {
                continue;
            }

            struct SegmentGuard {
                Domain& domain;
                const RuntimeSegment& segment;
                const std::unordered_map<std::string, std::shared_ptr<Module>>& modules;

                ~SegmentGuard() {
                    for (const auto index : segment.nodes) {
                        domain.selectedNodes[index] = 0;
                        if (domain.nodes[index].async) {
                            modules.at(domain.nodes[index].name)->context()->scheduler()->setBufferHasInput(true);
                        }
                    }
                    domain.computeSync = false;
                }
            } segmentGuard{*domain, segment, modules};

            std::unique_lock sharedLock(domain->sharedMutex);
            waitForPresentToFinish(*domain, sharedLock);

            if (isStopping()) {
                clearDomainPresentRequest(*domain);
                return Result::SUCCESS;
            }

            if (isComputeHalted() || isWorkerQuiesceRequested()) {
                return Result::SUCCESS;
            }

            domain->computeSync = true;
            cycleStarted = true;

            try {
                result = segment.runtime->compute(pendingModules,
                                                  skippedModules,
                                                  stalledModules,
                                                  failedModules);
            } catch (...) {
                if (failedModules.empty()) {
                    for (const auto& name : pendingModules) {
                        failedModules.insert(name);
                    }
                }
                throw;
            }

            if (result == Result::SUCCESS) {
                progressed |= advance(*domain, segment, skippedModules, stalledModules, now);
            }
        }

        notifyPresentWaiters();

        if (result != Result::SUCCESS) {
            if (result == Result::ERROR && failedModules.empty()) {
                for (const auto& name : pendingModules) {
                    failedModules.insert(name);
                }
            }
            break;
        }
    }

    domainProgressed = progressed;

    if (pollSession && domainIndex == 0 && cycleStarted && progressed && result == Result::SUCCESS) {
        std::lock_guard lock(timingControl->mutex);
        if (pollSession == timingControl->session.load(std::memory_order_acquire)) {
            ++timingControl->workCycles;
        }
    }

    if (reportRound && progressed) {
        ReportComputeProgress();
    }

    if (result != Result::SUCCESS || progressed) {
        return result;
    }

    if (isStopping()) {
        clearDomainPresentRequest(*domain);
        return Result::SUCCESS;
    }

    {
        std::shared_lock topoLock(topologyMutex);
        if (currentGeneration() == localGeneration) {
            domainDeadline = domainIdleDeadline(*domain, now);
        }
    }

    if (reportRound && domainDeadline < Clock::time_point::max()) {
        ReportComputeDeadline(domainDeadline);
    }

    return Result::SUCCESS;
}

void SynchronousScheduler::workerLoop(Worker& worker) {
    SchedulerCallScope callScope(this);

    while (true) {
        U64 domainIndex = kNoDomain;
        {
            std::unique_lock lock(workerMutex);
            if (worker.active) {
                worker.active = false;
                activeWorkerCount -= 1;
                if (activeWorkerCount == 0) {
                    quiesceCond.notify_all();
                }
            }

            workerCond.wait(lock, [&] {
                if (workerShutdown) {
                    return true;
                }
                if (workerQuiesceRequested || pausing.load(std::memory_order_acquire) || isStopping()) {
                    return false;
                }
                return worker.assignedDomain.load(std::memory_order_acquire) != kNoDomain;
            });

            if (workerShutdown) {
                return;
            }

            domainIndex = worker.assignedDomain.load(std::memory_order_acquire);
            worker.active = true;
            activeWorkerCount += 1;
        }

        while (!isStopping() && !paused() && !isWorkerQuiesceRequested()) {
            const U64 epoch = BeginComputeRound();

            std::unordered_set<std::string> failedModules;
            U64 domainGeneration = 0;
            bool domainErrored = false;

            {
                std::shared_lock topoLock(topologyMutex);
                domainGeneration = currentGeneration();
                if (domainIndex >= domains.size()) {
                    break;
                }
                if (domains[domainIndex]->errored.load(std::memory_order_acquire)) {
                    domainErrored = true;
                }
            }

            if (domainErrored) {
                std::unique_lock lock(workerMutex);
                if (worker.active) {
                    worker.active = false;
                    activeWorkerCount -= 1;
                    if (activeWorkerCount == 0) {
                        quiesceCond.notify_all();
                    }
                }

                workerCond.wait(lock, [&] {
                    return workerShutdown ||
                           workerQuiesceRequested ||
                           isStopping() ||
                           currentGeneration() != domainGeneration;
                });

                if (workerShutdown) {
                    return;
                }
                break;
            }

            JST_LOG_LAST_ERROR().clear();

            bool progressed = false;
            Clock::time_point deadline = Clock::time_point::max();
            Result result = Result::SUCCESS;
            try {
                result = computeDomain(domainIndex,
                                       failedModules,
                                       true,
                                       false,
                                       progressed,
                                       deadline);
            } catch (const Result& err) {
                result = err == Result::SUCCESS ? Result::ERROR : err;
                if (JST_LOG_LAST_ERROR().empty()) {
                    JST_ERROR("[SCHEDULER_SYNCHRONOUS] Worker domain {} threw result {}.", domainIndex, result);
                }
            } catch (const std::exception& err) {
                result = Result::ERROR;
                JST_ERROR("[SCHEDULER_SYNCHRONOUS] Worker domain {} threw exception: {}.", domainIndex, err.what());
            } catch (...) {
                result = Result::ERROR;
                JST_ERROR("[SCHEDULER_SYNCHRONOUS] Worker domain {} threw an unknown exception.", domainIndex);
            }

            if (result != Result::SUCCESS && result != Result::RELOAD) {
                std::string diagnostic = JST_LOG_LAST_ERROR();
                {
                    std::shared_lock topoLock(topologyMutex);
                    if (domainIndex < domains.size() && currentGeneration() == domainGeneration) {
                        auto& domain = *domains[domainIndex];
                        domain.errored.store(true, std::memory_order_release);
                        if (failedModules.empty()) {
                            for (const auto& node : domain.nodes) {
                                failedModules.insert(node.name);
                            }
                        }
                    }
                }
                if (diagnostic.empty()) {
                    if (!failedModules.empty()) {
                        diagnostic = jst::fmt::format("[SCHEDULER_SYNCHRONOUS] Module '{}' failed with result {}.",
                                                      *failedModules.begin(), result);
                    } else {
                        diagnostic = jst::fmt::format("[SCHEDULER_SYNCHRONOUS] Worker domain {} failed with result {}.",
                                                      domainIndex, result);
                    }
                }
                recordPendingError(result, domainGeneration, std::move(failedModules), diagnostic);
                notifyPresentWaiters();
                Scheduler::Context::NotifyPendingCompute();
                continue;
            }

            if (isStopping() || paused() || isWorkerQuiesceRequested()) {
                break;
            }

            WaitComputeRound(epoch, kWorkerIdleTimeout);
        }
    }
}

void SynchronousScheduler::quiesceWorkers() {
    {
        std::lock_guard lock(workerMutex);
        workerQuiesceRequested = true;
        workerQuiesceFlag.store(true, std::memory_order_release);
    }

    wakeAllHandoffs();
    workerCond.notify_all();
    Scheduler::Context::NotifyPendingCompute();

    std::unique_lock lock(workerMutex);
    quiesceCond.wait(lock, [&] {
        return activeWorkerCount == 0;
    });
}

void SynchronousScheduler::resumeWorkers(const U64 domainCount) {
    {
        std::lock_guard lock(workerMutex);
        const U64 neededWorkers = domainCount > 1 ? domainCount - 1 : 0;
        for (U64 i = 0; i < workers.size(); ++i) {
            if (i < neededWorkers && started.load(std::memory_order_acquire) && !isStopping()) {
                workers[i]->assignedDomain.store(i + 1, std::memory_order_release);
            } else {
                workers[i]->assignedDomain.store(kNoDomain, std::memory_order_release);
            }
        }
        workerQuiesceRequested = false;
        workerQuiesceFlag.store(false, std::memory_order_release);
    }

    workerCond.notify_all();
}

Result SynchronousScheduler::syncWorkerCount(const U64 neededWorkers) {
    if (workers.size() >= neededWorkers) {
        return Result::SUCCESS;
    }

    workers.reserve(neededWorkers);

    while (workers.size() < neededWorkers) {
        auto worker = std::make_unique<Worker>();
        Worker* workerPtr = worker.get();
        try {
            worker->thread.start([this, workerPtr] {
                workerLoop(*workerPtr);
            });
        } catch (const std::exception& err) {
            JST_ERROR("[SCHEDULER_SYNCHRONOUS] Failed to start worker thread: {}.", err.what());
            return Result::ERROR;
        } catch (...) {
            JST_ERROR("[SCHEDULER_SYNCHRONOUS] Failed to start worker thread.");
            return Result::ERROR;
        }
        workers.push_back(std::move(worker));
    }

    return Result::SUCCESS;
}

void SynchronousScheduler::stopWorkers() {
    {
        std::lock_guard lock(workerMutex);
        workerShutdown = true;
        workerQuiesceRequested = true;
        workerQuiesceFlag.store(true, std::memory_order_release);
        for (const auto& worker : workers) {
            worker->assignedDomain.store(kNoDomain, std::memory_order_release);
        }
    }

    wakeAllHandoffs();
    workerCond.notify_all();
    Scheduler::Context::NotifyPendingCompute();

    for (const auto& worker : workers) {
        if (worker->thread.joinable()) {
            worker->thread.join();
        }
    }
    workers.clear();

    {
        std::lock_guard lock(workerMutex);
        workerShutdown = false;
        workerQuiesceRequested = false;
        workerQuiesceFlag.store(false, std::memory_order_release);
        activeWorkerCount = 0;
    }
}

bool SynchronousScheduler::isWorkerQuiesceRequested() const {
    return workerQuiesceFlag.load(std::memory_order_acquire);
}

void SynchronousScheduler::recordPendingError(const Result result,
                                              const U64 errorGeneration,
                                              std::unordered_set<std::string> failed,
                                              const std::string& diagnostic) {
    std::lock_guard lock(errorMutex);
    for (const auto& existing : pendingErrors) {
        if (existing.generation == errorGeneration && existing.failedModules == failed) {
            return;
        }
    }

    pendingErrors.push_back({
        result,
        errorGeneration,
        std::move(failed),
        diagnostic,
    });
}

bool SynchronousScheduler::consumePendingError(Result& result,
                                               std::unordered_set<std::string>& failedModules) {
    std::lock_guard lock(errorMutex);
    const U64 expectedGeneration = currentGeneration();

    while (!pendingErrors.empty()) {
        auto entry = std::move(pendingErrors.front());
        pendingErrors.pop_front();

        if (entry.generation != expectedGeneration || entry.failedModules.empty()) {
            continue;
        }

        result = entry.result;
        failedModules = std::move(entry.failedModules);
        JST_LOG_LAST_ERROR() = entry.diagnostic;
        return true;
    }

    return false;
}

void SynchronousScheduler::clearPendingErrors() {
    std::lock_guard lock(errorMutex);
    pendingErrors.clear();
}

std::shared_ptr<Scheduler::Impl> SynchronousSchedulerFactory() {
    return std::make_shared<SynchronousScheduler>();
}

Result SynchronousScheduler::rebuildOrder() {
    std::unordered_map<std::string, Clock::time_point> deadlines;
    for (const auto& domain : domains) {
        for (const auto& node : domain->nodes) {
            deadlines[node.name] = node.deadline;
        }
    }

    destroyRuntimes();
    domains.clear();
    channels.clear();
    presentModules.clear();

    // Build adjacency lists and calculate in-degrees for topological sort.

    std::unordered_map<std::string, std::vector<std::string>> consumerNames;
    std::unordered_map<std::string, std::size_t> inDegree;

    for (const auto& [name, _] : modules) {
        inDegree[name] = 0;
        consumerNames[name];
    }

    for (const auto& [consumerName, mod] : modules) {
        for (const auto& [slot, link] : mod->inputs()) {
            (void)slot;

            if (!link.producer.has_value() || !modules.contains(link.producer->module)) {
                continue;
            }

            consumerNames[link.producer->module].push_back(consumerName);
            inDegree[consumerName] += 1;
        }

        if ((mod->taint() & Module::Taint::SURFACE) != Module::Taint::CLEAN) {
            presentModules.push_back(consumerName);
        }
    }

    // Kahn's algorithm for topological sort.

    std::queue<std::string> q;
    std::vector<std::string> order;

    for (const auto& [name, deg] : inDegree) {
        if (deg == 0) {
            q.push(name);
        }
    }

    while (!q.empty()) {
        auto u = q.front();
        q.pop();
        order.push_back(u);

        for (const auto& v : consumerNames[u]) {
            if (--inDegree[v] == 0) {
                q.push(v);
            }
        }
    }

    if (order.size() != modules.size()) {
        JST_ERROR("[SCHEDULER_SYNCHRONOUS] Detected cycle or unresolved dependencies in the module DAG.");
        presentModules.clear();
        return Result::ERROR;
    }

    if (order.empty()) {
        return Result::SUCCESS;
    }

    // Lay out global nodes in topological order and validate contracts.

    const U64 count = order.size();
    std::unordered_map<std::string, U64> indices;
    std::vector<Node> globalNodes(count);

    for (U64 index = 0; index < count; ++index) {
        indices[order[index]] = index;
        globalNodes[index].name = order[index];
    }

    for (U64 index = 0; index < count; ++index) {
        auto& node = globalNodes[index];
        const auto& mod = modules.at(node.name);
        const auto taint = mod->taint();

        node.async = (taint & Module::Taint::BUFFERED) != Module::Taint::CLEAN;
        node.throttled = (taint & Module::Taint::THROTTLED) != Module::Taint::CLEAN;
        node.surface = (taint & Module::Taint::SURFACE) != Module::Taint::CLEAN;

        if (node.async) {
            const auto& ctx = mod->context();
            if (!ctx || !ctx->scheduler()) {
                JST_ERROR("[SCHEDULER_SYNCHRONOUS] Buffered module '{}' requires a scheduler context.", node.name);
                presentModules.clear();
                return Result::ERROR;
            }

            const auto disallowed = Module::Taint::IN_PLACE |
                                    Module::Taint::STATIC_OUTPUT |
                                    Module::Taint::STATELESS |
                                    Module::Taint::THROTTLED;
            if ((taint & disallowed) != Module::Taint::CLEAN) {
                JST_ERROR("[SCHEDULER_SYNCHRONOUS] Buffered module '{}' cannot combine BUFFERED with IN_PLACE, STATIC_OUTPUT, STATELESS, or THROTTLED.",
                          node.name);
                presentModules.clear();
                return Result::ERROR;
            }
            if (mod->inputs().size() > 1) {
                JST_ERROR("[SCHEDULER_SYNCHRONOUS] Buffered module '{}' supports at most one input ({}).",
                          node.name, mod->inputs().size());
                presentModules.clear();
                return Result::ERROR;
            }
        }

        for (const auto& [slot, link] : mod->inputs()) {
            (void)slot;

            if (node.async) {
                const bool aliasesStorageOrAttributes = std::ranges::any_of(mod->outputs(), [&tensor = link.tensor](const auto& entry) {
                    return entry.second.tensor.sharesStorage(tensor) ||
                           entry.second.tensor.inheritsAttributes(tensor);
                });

                if (aliasesStorageOrAttributes) {
                    JST_ERROR("[SCHEDULER_SYNCHRONOUS] Buffered module '{}' cannot share storage with or inherit attributes from its input.",
                              node.name);
                    presentModules.clear();
                    return Result::ERROR;
                }
            }

            if (!link.producer.has_value() || !modules.contains(link.producer->module)) {
                continue;
            }

            const U64 producer = indices.at(link.producer->module);

            if (!node.async) {
                const bool aliasesInput = std::ranges::any_of(mod->outputs(), [&tensor = link.tensor](const auto& entry) {
                    return entry.second.tensor.sharesStorage(tensor) ||
                           entry.second.tensor.inheritsAttributes(tensor) ||
                           entry.second.tensor.derivesAttributes();
                });

                if (aliasesInput) {
                    node.aliases.push_back(node.producers.size());

                    auto& views = globalNodes[producer].views;
                    if (std::ranges::find(views, index) == views.end()) {
                        views.push_back(index);
                    }
                }
            }

            node.producers.push_back(producer);
            node.reads.push_back(0);

            auto& consumers = globalNodes[producer].consumers;
            if (std::ranges::find(consumers, index) == consumers.end()) {
                consumers.push_back(index);
            }
        }

        if (node.producers.empty()) {
            node.constant = (taint & Module::Taint::STATIC_OUTPUT) != Module::Taint::CLEAN;
        }

        if (node.throttled && deadlines.contains(node.name)) {
            node.deadline = deadlines.at(node.name);
        }
    }

    // Input mutation can invalidate retained or aliased static buffers. Disable
    // settling until the scheduler has enough alias information to prove safety.

    const bool hasInPlaceModule = std::ranges::any_of(modules, [](const auto& entry) {
        return (entry.second->taint() & Module::Taint::IN_PLACE) != Module::Taint::CLEAN;
    });

    if (!hasInPlaceModule) {
        // Derive static descendants from explicit roots. STATELESS modules only inherit
        // staticness when every input has a known static producer in this graph.

        for (auto& node : globalNodes) {
            if (node.async) {
                continue;
            }

            const auto& mod = modules.at(node.name);

            if ((mod->taint() & Module::Taint::STATIC_OUTPUT) != Module::Taint::CLEAN) {
                node.fixed = true;
                continue;
            }

            if ((mod->taint() & Module::Taint::STATELESS) == Module::Taint::CLEAN ||
                mod->inputs().empty()) {
                continue;
            }

            node.fixed = std::ranges::all_of(mod->inputs(), [&](const auto& entry) {
                const auto& link = entry.second;
                return link.producer.has_value() &&
                       indices.contains(link.producer->module) &&
                       globalNodes[indices.at(link.producer->module)].fixed;
            });
        }
    }

    // Reject joins that reconverge branches across a BUFFERED boundary.

    const bool hasAsyncNode = std::ranges::any_of(globalNodes, [](const Node& node) {
        return node.async;
    });

    if (hasAsyncNode) {
        std::vector<std::vector<U8>> directAncestors(count, std::vector<U8>(count, 0));
        std::vector<std::vector<U8>> asyncAncestors(count, std::vector<U8>(count, 0));

        for (U64 index = 0; index < count; ++index) {
            const auto& node = globalNodes[index];
            if (node.fixed) {
                continue;
            }
            directAncestors[index][index] = 1;

            if (node.async) {
                for (const auto producer : node.producers) {
                    for (U64 ancestor = 0; ancestor < count; ++ancestor) {
                        if (directAncestors[producer][ancestor] || asyncAncestors[producer][ancestor]) {
                            asyncAncestors[index][ancestor] = 1;
                        }
                    }
                }
                continue;
            }

            if (node.producers.size() >= 2) {
                for (U64 left = 0; left < node.producers.size(); ++left) {
                    for (U64 right = left + 1; right < node.producers.size(); ++right) {
                        const U64 leftProducer = node.producers[left];
                        const U64 rightProducer = node.producers[right];
                        for (U64 ancestor = 0; ancestor < count; ++ancestor) {
                            const bool leftReaches = directAncestors[leftProducer][ancestor] ||
                                                     asyncAncestors[leftProducer][ancestor];
                            const bool rightReaches = directAncestors[rightProducer][ancestor] ||
                                                      asyncAncestors[rightProducer][ancestor];
                            const bool crossesBuffered = asyncAncestors[leftProducer][ancestor] ||
                                                         asyncAncestors[rightProducer][ancestor];
                            if (!leftReaches || !rightReaches || !crossesBuffered) {
                                continue;
                            }

                            bool sharedBufferedDominator = false;
                            for (U64 mid = 0; mid < count; ++mid) {
                                if (globalNodes[mid].async &&
                                    directAncestors[leftProducer][mid] &&
                                    directAncestors[rightProducer][mid] &&
                                    (directAncestors[mid][ancestor] || asyncAncestors[mid][ancestor])) {
                                    sharedBufferedDominator = true;
                                    break;
                                }
                            }

                            if (!sharedBufferedDominator) {
                                JST_ERROR("[SCHEDULER_SYNCHRONOUS] Module '{}' joins reconvergent branches across a BUFFERED boundary from '{}'.",
                                          node.name, globalNodes[ancestor].name);
                                presentModules.clear();
                                return Result::ERROR;
                            }
                        }
                    }
                }
            }

            for (const auto producer : node.producers) {
                for (U64 ancestor = 0; ancestor < count; ++ancestor) {
                    if (directAncestors[producer][ancestor]) {
                        directAncestors[index][ancestor] = 1;
                    }
                    if (asyncAncestors[producer][ancestor]) {
                        asyncAncestors[index][ancestor] = 1;
                    }
                }
            }
        }
    }

    // Partition nodes into clock domains by cutting incoming edges to BUFFERED nodes.
    // All non-BUFFERED components share Domain 0 so graphs without BUFFERED remain
    // single-threaded. Co-locate a BUFFERED consumer with its producer if a sibling
    // IN_PLACE writer can mutate the offered storage.

    std::vector<U64> parent(count);
    for (U64 i = 0; i < count; ++i) {
        parent[i] = i;
    }

    const auto findRoot = [&](U64 node) {
        while (parent[node] != node) {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        return node;
    };

    const auto unite = [&](const U64 a, const U64 b) {
        const U64 rootA = findRoot(a);
        const U64 rootB = findRoot(b);
        if (rootA != rootB) {
            if (rootA < rootB) {
                parent[rootB] = rootA;
            } else {
                parent[rootA] = rootB;
            }
        }
    };

    if (hasAsyncNode) {
        const auto hasInPlaceStorageWriter = [&](const U64 producer) {
            if (!hasInPlaceModule) {
                return false;
            }

            std::vector<U8> visited(count, 0);
            std::queue<U64> queue;
            queue.push(producer);
            visited[producer] = 1;

            while (!queue.empty()) {
                const U64 current = queue.front();
                queue.pop();

                for (const auto consumer : globalNodes[current].consumers) {
                    const auto& mod = modules.at(globalNodes[consumer].name);
                    if ((mod->taint() & Module::Taint::IN_PLACE) != Module::Taint::CLEAN) {
                        return true;
                    }
                }

                for (const auto view : globalNodes[current].views) {
                    if (visited[view] == 0) {
                        visited[view] = 1;
                        queue.push(view);
                    }
                }

                for (const auto slot : globalNodes[current].aliases) {
                    const U64 base = globalNodes[current].producers[slot];
                    if (visited[base] == 0) {
                        visited[base] = 1;
                        queue.push(base);
                    }
                }
            }

            return false;
        };

        for (U64 index = 0; index < count; ++index) {
            if (globalNodes[index].async) {
                for (const auto producer : globalNodes[index].producers) {
                    if (hasInPlaceStorageWriter(producer)) {
                        unite(producer, index);
                    }
                }
                continue;
            }

            for (const auto producer : globalNodes[index].producers) {
                unite(producer, index);
            }
        }
    } else {
        for (U64 index = 1; index < count; ++index) {
            unite(0, index);
        }
    }

    std::vector<U8> rootHasAsync(count, 0);
    for (U64 index = 0; index < count; ++index) {
        if (globalNodes[index].async) {
            rootHasAsync[findRoot(index)] = 1;
        }
    }

    std::vector<U64> nodeDomain(count, 0);
    std::unordered_map<U64, U64> rootToDomain;
    bool hasBaseDomain = false;
    for (U64 index = 0; index < count; ++index) {
        if (rootHasAsync[findRoot(index)] == 0) {
            hasBaseDomain = true;
            break;
        }
    }

    U64 nextDomain = hasBaseDomain ? 1 : 0;
    for (U64 index = 0; index < count; ++index) {
        const U64 root = findRoot(index);
        if (rootHasAsync[root] == 0) {
            nodeDomain[index] = 0;
        } else {
            auto [it, inserted] = rootToDomain.emplace(root, nextDomain);
            if (inserted) {
                nextDomain += 1;
            }
            nodeDomain[index] = it->second;
        }
    }

    const U64 domainCount = nextDomain;
    domains.reserve(domainCount);
    for (U64 domainIndex = 0; domainIndex < domainCount; ++domainIndex) {
        domains.push_back(std::make_shared<Domain>());
    }

    // Assign local node indices within each domain (preserving topological order).

    std::vector<U64> localIndex(count, 0);
    for (U64 index = 0; index < count; ++index) {
        auto& domain = *domains[nodeDomain[index]];
        localIndex[index] = domain.nodes.size();

        Node localNode;
        localNode.name = globalNodes[index].name;
        localNode.timingIndex = index;
        localNode.constant = globalNodes[index].constant;
        localNode.fixed = globalNodes[index].fixed;
        localNode.throttled = globalNodes[index].throttled;
        localNode.async = globalNodes[index].async;
        localNode.surface = globalNodes[index].surface;
        localNode.deadline = globalNodes[index].deadline;
        domain.nodes.push_back(std::move(localNode));

        if (globalNodes[index].surface) {
            domain.presentModules.push_back(globalNodes[index].name);
        }
    }

    // Wire intra-domain edges and cross-domain boundary channels.

    for (U64 index = 0; index < count; ++index) {
        const U64 consumerDomainIndex = nodeDomain[index];
        const U64 consumerLocal = localIndex[index];
        auto& consumerDomain = *domains[consumerDomainIndex];
        auto& consumerNode = consumerDomain.nodes[consumerLocal];

        for (U64 slot = 0; slot < globalNodes[index].producers.size(); ++slot) {
            const U64 producerGlobal = globalNodes[index].producers[slot];
            const U64 producerDomainIndex = nodeDomain[producerGlobal];
            const U64 producerLocal = localIndex[producerGlobal];

            if (producerDomainIndex == consumerDomainIndex) {
                const U64 localSlot = consumerNode.producers.size();
                consumerNode.producers.push_back(producerLocal);
                consumerNode.reads.push_back(0);

                auto& producerConsumers = consumerDomain.nodes[producerLocal].consumers;
                if (std::ranges::find(producerConsumers, consumerLocal) == producerConsumers.end()) {
                    producerConsumers.push_back(consumerLocal);
                }

                if (std::ranges::find(globalNodes[index].aliases, slot) != globalNodes[index].aliases.end()) {
                    consumerNode.aliases.push_back(localSlot);
                    auto& producerViews = consumerDomain.nodes[producerLocal].views;
                    if (std::ranges::find(producerViews, consumerLocal) == producerViews.end()) {
                        producerViews.push_back(consumerLocal);
                    }
                }
            } else {
                auto channel = std::make_unique<BoundaryChannel>();
                channel->producer = producerGlobal;
                BoundaryChannel* channelPtr = channel.get();
                channels.push_back(std::move(channel));

                domains[producerDomainIndex]->nodes[producerLocal].outgoingChannels.push_back(channelPtr);
                consumerNode.incomingChannel = channelPtr;
            }
        }

        if (consumerNode.producers.empty() || consumerNode.async) {
            consumerDomain.sourceNodes.push_back(consumerLocal);
        }
    }

    for (const auto& domain : domains) {
        const U64 domainSize = domain->nodes.size();
        domain->selectedNodes.assign(domainSize, 0);
        domain->projectedStamps.resize(domainSize);
        domain->heldVersions.assign(domainSize, 0);
        domain->heldValues.assign(domainSize, 0);
        domain->currentVersions.assign(domainSize, 0);
        domain->currentValues.assign(domainSize, 0);
        touch(*domain);
    }

    return Result::SUCCESS;
}

void SynchronousScheduler::destroyRuntimes() {
    if (timingControl) {
        std::lock_guard lock(timingControl->mutex);
        timingControl->nodes.clear();
        timingControl->links.clear();
        timingControl->indices.clear();
        if (timingControl->requests) {
            timingControl->begin();
        }
    }
    for (auto& domain : std::ranges::reverse_view(domains)) {
        for (auto& segment : std::ranges::reverse_view(domain->runtimes)) {
            if (segment.runtime) {
                segment.runtime->destroy();
            }
        }
        domain->runtimes.clear();
    }
}

Result SynchronousScheduler::rebuildRuntimes() {
    destroyRuntimes();

    std::vector<Runtime::Timing::Node> nodes(modules.size());
    std::vector<Runtime::Timing::Link> links;
    std::unordered_map<std::string, U64> indices;
    for (U64 domainIndex = 0; domainIndex < domains.size(); ++domainIndex) {
        const auto& domain = domains[domainIndex];
        if (domain->nodes.empty()) {
            continue;
        }

        U64 segmentIndex = 0;
        DeviceType currentDevice = modules.at(domain->nodes.front().name)->device();
        RuntimeType currentRuntime = modules.at(domain->nodes.front().name)->runtime();
        Runtime::Modules segmentModules;
        std::vector<U64> segmentNodes;

        auto flushSegment = [&]() -> Result {
            if (segmentModules.empty()) {
                return Result::SUCCESS;
            }

            const bool isBuffered = segmentNodes.size() == 1 && domain->nodes[segmentNodes[0]].async;
            const std::string runtimeName = isBuffered
                ? jst::fmt::format("T{}:{}, Buffered", domainIndex, segmentIndex++)
                : jst::fmt::format("T{}:{}", domainIndex, segmentIndex++);
            auto runtime = std::make_shared<Runtime>(runtimeName, currentDevice, currentRuntime);
            JST_CHECK(runtime->create(segmentModules, timingControl));

            for (const auto index : segmentNodes) {
                auto& node = domain->nodes[index];
                indices.emplace(node.name, node.timingIndex);
                nodes[node.timingIndex] = {
                    .module = node.name,
                    .runtime = runtimeName,
                    .device = GetDevicePrettyName(currentDevice),
                    .backend = GetRuntimePrettyName(currentRuntime),
                    .domain = domainIndex,
                    .segment = domain->runtimes.size(),
                    .buffered = isBuffered,
                };
                node.firstLink = links.size();
                for (const auto producer : node.producers) {
                    links.push_back({.from = domain->nodes[producer].timingIndex, .to = node.timingIndex});
                }
                if (node.incomingChannel) {
                    node.incomingChannel->timingLink = links.size();
                    links.push_back({.from = node.incomingChannel->producer, .to = node.timingIndex, .handoff = true});
                }
            }
            domain->runtimes.push_back({std::move(runtime), std::move(segmentNodes)});
            segmentModules.clear();
            segmentNodes.clear();

            return Result::SUCCESS;
        };

        for (U64 index = 0; index < domain->nodes.size(); ++index) {
            const auto& mod = modules.at(domain->nodes[index].name);
            const DeviceType dev = mod->device();
            const RuntimeType run = mod->runtime();

            if (dev != currentDevice || run != currentRuntime || domain->nodes[index].async) {
                JST_CHECK(flushSegment());
                currentDevice = dev;
                currentRuntime = run;
            }

            segmentModules[domain->nodes[index].name] = mod;
            segmentNodes.push_back(index);

            if (domain->nodes[index].async) {
                JST_CHECK(flushSegment());
            }
        }

        JST_CHECK(flushSegment());
    }

    {
        std::lock_guard lock(timingControl->mutex);
        timingControl->nodes = std::move(nodes);
        timingControl->links = std::move(links);
        timingControl->indices = std::move(indices);
    }

    return Result::SUCCESS;
}

void SynchronousScheduler::touch(Domain& domain) {
    domain.stateVersion += 1;
}

bool SynchronousScheduler::isDue(const Node& node, const Clock::time_point& now) const {
    return !node.throttled || now >= node.deadline;
}

bool SynchronousScheduler::isCurrent(const Domain& domain, const U64 index) const {
    if (domain.currentVersions[index] == domain.stateVersion) {
        return domain.currentValues[index];
    }

    const auto& node = domain.nodes[index];
    const bool current = !node.empty && std::ranges::all_of(node.aliases, [&](const auto slot) {
        const U64 producer = node.producers[slot];
        return isCurrent(domain, producer) && node.reads[slot] == domain.nodes[producer].sequence;
    });

    domain.currentVersions[index] = domain.stateVersion;
    domain.currentValues[index] = current;
    return current;
}

bool SynchronousScheduler::isFresh(const Domain& domain, const Node& node, const U64 slot) const {
    const U64 producer = node.producers[slot];
    return node.reads[slot] != domain.nodes[producer].sequence &&
           (domain.nodes[producer].empty || isCurrent(domain, producer));
}

bool SynchronousScheduler::isAvailable(const Domain& domain, const Node& node, const U64 slot) const {
    const U64 producer = node.producers[slot];
    return domain.nodes[producer].settled || domain.selectedNodes[producer] || isFresh(domain, node, slot);
}

bool SynchronousScheduler::isHeld(const Domain& domain, const U64 index, const Clock::time_point& now) const {
    if (domain.heldVersions[index] == domain.stateVersion) {
        return domain.heldValues[index];
    }

    const auto direct = [&]() {
        for (const auto consumer : domain.nodes[index].consumers) {
            const auto& node = domain.nodes[consumer];

            if (node.settled) {
                continue;
            }

            for (U64 slot = 0; slot < node.producers.size(); ++slot) {
                if (node.producers[slot] == index && isFresh(domain, node, slot)) {
                    return true;
                }
            }
        }

        for (const auto* channel : domain.nodes[index].outgoingChannels) {
            if (channel->offeredSequence.load(std::memory_order_acquire) !=
                channel->ackedSequence.load(std::memory_order_acquire)) {
                return true;
            }
        }

        return false;
    };

    const bool held = direct() || std::ranges::any_of(domain.nodes[index].views, [&](const auto view) {
        return isHeld(domain, view, now);
    });

    domain.heldVersions[index] = domain.stateVersion;
    domain.heldValues[index] = held;
    return held;
}

const SynchronousScheduler::Stamp& SynchronousScheduler::stampOf(const Domain& domain, const U64 index) const {
    return domain.selectedNodes[index] ? domain.projectedStamps[index] : domain.nodes[index].stamp;
}

bool SynchronousScheduler::align(Domain& domain,
                                 const U64 index,
                                 const Clock::time_point& now,
                                 bool& progressed) {
    auto& node = domain.nodes[index];

    if (node.producers.size() < 2 || isHeld(domain, index, now)) {
        return node.producers.size() < 2;
    }

    const auto raise = [](Stamp& stamp, const U64 source, const U64 frame) {
        const auto entry = std::ranges::find(stamp, source, &Stamp::value_type::first);
        if (entry == stamp.end()) {
            stamp.emplace_back(source, frame);
        } else {
            entry->second = std::max(entry->second, frame);
        }
    };

    domain.lostStamp.clear();
    bool discarded = false;

    while (true) {
        domain.newestStamp.clear();

        for (U64 slot = 0; slot < node.producers.size(); ++slot) {
            const U64 producer = node.producers[slot];
            const bool available = isAvailable(domain, node, slot);

            for (const auto& [source, frame] : stampOf(domain, producer)) {
                raise(domain.newestStamp, source, available ? frame : frame + 1);
            }
        }

        bool aligned = true;
        bool changed = false;

        for (U64 slot = 0; slot < node.producers.size(); ++slot) {
            if (!isAvailable(domain, node, slot)) {
                continue;
            }

            const U64 producer = node.producers[slot];
            const bool behind = std::ranges::any_of(stampOf(domain, producer), [&](const auto& entry) {
                return std::ranges::find(domain.newestStamp, entry.first, &Stamp::value_type::first)->second > entry.second;
            });

            if (!behind) {
                continue;
            }

            aligned = false;

            if (!domain.nodes[producer].settled && !domain.selectedNodes[producer]) {
                for (const auto& [source, frame] : domain.nodes[producer].stamp) {
                    raise(domain.lostStamp, source, frame);
                }
                node.reads[slot] = domain.nodes[producer].sequence;
                timingControl->recordLink(domain.timingSession, node.firstLink + slot, &Runtime::Timing::Link::discarded);
                discarded = true;
                changed = true;
                touch(domain);
            }
        }

        if (changed) {
            continue;
        }

        if (!discarded) {
            return aligned;
        }

        node.stamp = domain.lostStamp;
        node.sequence += 1;
        node.empty = true;
        node.skipped = false;
        node.retrying = false;
        progressed = true;
        touch(domain);

        return false;
    }
}

bool SynchronousScheduler::hasEmptyInput(const Domain& domain, const Node& node) const {
    for (U64 slot = 0; slot < node.producers.size(); ++slot) {
        const U64 producer = node.producers[slot];
        if (!domain.selectedNodes[producer] && domain.nodes[producer].empty && isFresh(domain, node, slot)) {
            return true;
        }
    }

    return false;
}

bool SynchronousScheduler::bubble(Domain& domain, const U64 index, const bool whole) {
    auto& node = domain.nodes[index];

    bool lost = whole;

    for (U64 slot = 0; slot < node.producers.size(); ++slot) {
        const U64 producer = node.producers[slot];
        if (domain.nodes[producer].settled) {
            continue;
        }

        if (domain.selectedNodes[producer] || !isFresh(domain, node, slot)) {
            return false;
        }

        if (!whole && domain.nodes[producer].empty && isFresh(domain, node, slot)) {
            lost = true;
        }
    }

    if (!lost) {
        return false;
    }

    auto& stamp = domain.projectedStamps[index];
    stamp.clear();

    lost = false;

    for (U64 slot = 0; slot < node.producers.size(); ++slot) {
        const U64 producer = node.producers[slot];
        if (domain.nodes[producer].settled || !isFresh(domain, node, slot)) {
            continue;
        }

        for (const auto& [source, frame] : domain.nodes[producer].stamp) {
            const auto entry = std::ranges::find(stamp, source, &Stamp::value_type::first);
            if (entry == stamp.end()) {
                stamp.emplace_back(source, frame);
            } else {
                entry->second = std::max(entry->second, frame);
            }
        }

        node.reads[slot] = domain.nodes[producer].sequence;
        timingControl->recordLink(domain.timingSession, node.firstLink + slot,
                                  whole ? &Runtime::Timing::Link::throttled :
                                  domain.nodes[producer].empty ? &Runtime::Timing::Link::empty : &Runtime::Timing::Link::discarded,
                                  !whole && domain.nodes[producer].skipped);
        lost = true;
    }

    if (!lost) {
        return false;
    }

    node.stamp = stamp;
    node.sequence += 1;
    node.empty = true;
    node.skipped = false;
    node.retrying = false;
    touch(domain);

    return true;
}

bool SynchronousScheduler::isRunnable(Domain& domain,
                                      const U64 index,
                                      const std::vector<U8>& readyNodes,
                                      const std::vector<U8>& acceptInputNodes,
                                      const Clock::time_point& now,
                                      bool& progressed) {
    auto& node = domain.nodes[index];

    if (node.settled || isHeld(domain, index, now)) {
        return false;
    }

    if (node.async) {
        bool inputsFresh = false;
        if (node.incomingChannel != nullptr) {
            const U64 offered = node.incomingChannel->offeredSequence.load(std::memory_order_acquire);
            const U64 acked = node.incomingChannel->ackedSequence.load(std::memory_order_relaxed);
            if (offered != acked && acceptInputNodes[index] != 0) {
                inputsFresh = true;
                node.pendingAckSequence = offered;
            }
        } else if (!node.producers.empty()) {
            const U64 producer = node.producers[0];
            if (isFresh(domain, node, 0)) {
                if (domain.nodes[producer].empty) {
                    node.reads[0] = domain.nodes[producer].sequence;
                    timingControl->recordLink(domain.timingSession, node.firstLink,
                                              &Runtime::Timing::Link::empty, domain.nodes[producer].skipped);
                    progressed = true;
                    touch(domain);
                } else if (acceptInputNodes[index] != 0) {
                    inputsFresh = true;
                }
            }
        }

        const bool pendingOutput = readyNodes[index] != 0;
        if (!inputsFresh && !pendingOutput) {
            return false;
        }

        node.ranWithFreshInputs = inputsFresh;
        modules.at(node.name)->context()->scheduler()->setBufferHasInput(inputsFresh);
        return true;
    }

    if (node.producers.empty()) {
        return isDue(node, now) && readyNodes[index];
    }

    if (!isDue(node, now)) {
        if (!node.retrying) {
            progressed |= bubble(domain, index, true);
        }
        return false;
    }

    if (hasEmptyInput(domain, node) && bubble(domain, index, false)) {
        progressed = true;
        return false;
    }

    const bool aligned = align(domain, index, now, progressed);

    if (isHeld(domain, index, now)) {
        return false;
    }

    for (U64 slot = 0; slot < node.producers.size(); ++slot) {
        if (!isAvailable(domain, node, slot)) {
            return false;
        }

        const U64 producer = node.producers[slot];
        if (!domain.selectedNodes[producer] && !domain.nodes[producer].settled && domain.nodes[producer].empty) {
            return false;
        }
    }

    return aligned;
}

void SynchronousScheduler::project(Domain& domain, const U64 index) {
    const auto& node = domain.nodes[index];
    auto& stamp = domain.projectedStamps[index];
    stamp.clear();

    if (node.fixed) {
        return;
    }

    if (node.async) {
        stamp.emplace_back(index, node.frame + 1);
        return;
    }

    if (node.producers.empty()) {
        if (!node.constant) {
            stamp.emplace_back(index, node.frame + 1);
        }
        return;
    }

    for (const auto producer : node.producers) {
        for (const auto& [source, frame] : stampOf(domain, producer)) {
            const auto entry = std::ranges::find(stamp, source, &Stamp::value_type::first);
            if (entry == stamp.end()) {
                stamp.emplace_back(source, frame);
            } else {
                entry->second = std::max(entry->second, frame);
            }
        }
    }

    if (stamp.empty() && !node.fixed) {
        stamp.emplace_back(index, node.frame + 1);
    }
}

bool SynchronousScheduler::advance(Domain& domain,
                                   const RuntimeSegment& segment,
                                   const std::unordered_set<std::string>& skippedModules,
                                   const std::unordered_set<std::string>& stalledModules,
                                   const Clock::time_point& now) {
    bool progressed = false;
    bool freshSurface = false;
    bool boundaryActivity = false;
    const auto submitted = Clock::now();

    for (const auto index : segment.nodes) {
        auto& node = domain.nodes[index];

        if (!domain.selectedNodes[index]) {
            if (node.settled || node.async) {
                continue;
            }

            if (isHeld(domain, index, now)) {
                continue;
            }

            if (!isDue(node, now)) {
                if (!node.retrying) {
                    progressed |= bubble(domain, index, true);
                }
            } else if (hasEmptyInput(domain, node) && bubble(domain, index, false)) {
                progressed = true;
            } else {
                align(domain, index, now, progressed);
            }
            continue;
        }

        domain.selectedNodes[index] = 0;
        touch(domain);

        if (node.async) {
            const bool ingested = node.ranWithFreshInputs;
            node.ranWithFreshInputs = false;

            if (stalledModules.contains(node.name)) {
                continue;
            }

            if (ingested) {
                if (node.incomingChannel != nullptr) {
                    node.incomingChannel->ackedSequence.store(node.pendingAckSequence, std::memory_order_release);
                    timingControl->recordLink(domain.timingSession, node.incomingChannel->timingLink, &Runtime::Timing::Link::consumed);
                    boundaryActivity = true;
                } else {
                    for (U64 slot = 0; slot < node.producers.size(); ++slot) {
                        node.reads[slot] = domain.nodes[node.producers[slot]].sequence;
                        timingControl->recordLink(domain.timingSession, node.firstLink + slot, &Runtime::Timing::Link::consumed);
                    }
                }
                progressed = true;
            }

            if (skippedModules.contains(node.name)) {
                continue;
            }

            progressed = true;
            node.frame += 1;
            node.stamp = domain.projectedStamps[index];
            node.sequence += 1;
            node.empty = false;
            freshSurface |= node.surface;

            for (auto* channel : node.outgoingChannels) {
                timingControl->recordLink(domain.timingSession, channel->timingLink, &Runtime::Timing::Link::offered);
                channel->offeredSequence.store(node.sequence, std::memory_order_release);
                boundaryActivity = true;
            }

            continue;
        }

        if (stalledModules.contains(node.name)) {
            const bool attempted = std::ranges::none_of(node.producers, [&](const auto producer) {
                return skippedModules.contains(domain.nodes[producer].name) ||
                       stalledModules.contains(domain.nodes[producer].name);
            });

            if (attempted) {
                node.retrying = true;
                if (node.throttled) {
                    node.deadline = submitted + throttleInterval;
                }
            }

            progressed |= bubble(domain, index, false);
            continue;
        }

        progressed = true;

        if (node.throttled) {
            node.deadline = submitted + throttleInterval;
        }

        for (U64 slot = 0; slot < node.producers.size(); ++slot) {
            node.reads[slot] = domain.nodes[node.producers[slot]].sequence;
            timingControl->recordLink(domain.timingSession, node.firstLink + slot, &Runtime::Timing::Link::consumed);
        }

        node.frame += 1;
        node.stamp = domain.projectedStamps[index];
        node.sequence += 1;
        node.retrying = false;
        node.empty = skippedModules.contains(node.name);
        node.skipped = node.empty;
        freshSurface |= node.surface && !node.empty;

        if (!node.empty && !node.outgoingChannels.empty()) {
            for (auto* channel : node.outgoingChannels) {
                timingControl->recordLink(domain.timingSession, channel->timingLink, &Runtime::Timing::Link::offered);
                channel->offeredSequence.store(node.sequence, std::memory_order_release);
                boundaryActivity = true;
            }
        }

        if (!node.empty && node.fixed) {
            settle(domain, node);
        }
    }

    if (boundaryActivity) {
        Scheduler::Context::NotifyPendingCompute();
    }

    if (freshSurface) {
        wakeSurface();
    }

    return progressed;
}

void SynchronousScheduler::settle(Domain& domain, Node& node) {
    node.settled = true;
    touch(domain);
    modules.at(node.name)->setSettled(true);
}

SynchronousScheduler::Clock::time_point SynchronousScheduler::domainIdleDeadline(Domain& domain,
                                                                                 const Clock::time_point& cycleStart) {
    std::shared_lock dataLock(domain.dataMutex);

    const auto now = Clock::now();
    auto deadline = now + throttleInterval;

    for (const auto& node : domain.nodes) {
        if (node.throttled && !node.settled && node.deadline > cycleStart) {
            deadline = std::min(deadline, node.deadline);
        }
    }

    return deadline;
}

void SynchronousScheduler::haltAll() {
    computeHalt.test_and_set();
    presentHalt.test_and_set();
    wakeAllHandoffs();
    notifyPresentWaiters();
}

void SynchronousScheduler::resumeAll() {
    computeHalt.clear();
    computeHalt.notify_all();
    presentHalt.clear();
    presentHalt.notify_all();
}

bool SynchronousScheduler::isComputeHalted() const {
    return computeHalt.test();
}

bool SynchronousScheduler::isPresentHalted() const {
    return presentHalt.test();
}

void SynchronousScheduler::waitComputeHalt() {
    computeHalt.wait(true);
}

U64 SynchronousScheduler::currentGeneration() const {
    return generation.load(std::memory_order_acquire);
}

void SynchronousScheduler::incrementGeneration() {
    generation.fetch_add(1, std::memory_order_release);
}

void SynchronousScheduler::requestDomainPresentEntry(Domain& domain) {
    std::lock_guard lock(handoffMutex);
    domain.presentWantsIn.store(true, std::memory_order_release);
}

void SynchronousScheduler::clearDomainPresentRequest(Domain& domain) {
    {
        std::lock_guard lock(handoffMutex);
        domain.presentWantsIn.store(false, std::memory_order_release);
    }
    handoffCond.notify_all();
}

void SynchronousScheduler::clearAllPresentRequestsLocked() {
    {
        std::lock_guard lock(handoffMutex);
        for (const auto& domain : domains) {
            domain->presentWantsIn.store(false, std::memory_order_release);
        }
    }
    handoffCond.notify_all();
}

void SynchronousScheduler::wakeAllHandoffs() {
    {
        std::lock_guard lock(handoffMutex);
    }
    handoffCond.notify_all();
}

void SynchronousScheduler::requestRead() {
    std::lock_guard lock(handoffMutex);
    readRequests.fetch_add(1, std::memory_order_release);
}

void SynchronousScheduler::clearReadRequest() {
    {
        std::lock_guard lock(handoffMutex);
        readRequests.fetch_sub(1, std::memory_order_release);
    }
    handoffCond.notify_all();
}

bool SynchronousScheduler::isReadRequested() const {
    return readRequests.load(std::memory_order_acquire) != 0;
}

bool SynchronousScheduler::isStopping() const {
    return stopping.load(std::memory_order_acquire);
}

void SynchronousScheduler::waitForPresentToFinish(Domain& domain, std::unique_lock<std::mutex>& lock) {
    domain.computeCond.wait(lock, [&] {
        return !domain.presentSync || computeHalt.test() || isWorkerQuiesceRequested() || isStopping();
    });
}

bool SynchronousScheduler::waitForPresentTurn(const Clock::time_point deadline) {
    if (isStopping() || isPresentHalted() || Clock::now() >= deadline) {
        return false;
    }

    std::unique_lock lock(presentWaitMutex);
    presentWaitCond.wait_until(lock, std::min(deadline, Clock::now() + kPresentPoll));
    return !isStopping() && !isPresentHalted();
}

bool SynchronousScheduler::waitForReadTurn(const Clock::time_point deadline) {
    if (Clock::now() >= deadline) {
        return false;
    }

    std::unique_lock lock(presentWaitMutex);
    presentWaitCond.wait_until(lock, std::min(deadline, Clock::now() + kPresentPoll));
    return true;
}

void SynchronousScheduler::yieldToWaiters(Domain& domain, const bool cycleStarted) {
    std::unique_lock lock(handoffMutex);
    handoffCond.wait(lock, [&] {
        return (!domain.presentWantsIn.load(std::memory_order_acquire) && !isReadRequested()) ||
               domain.retired.load(std::memory_order_acquire) ||
               isStopping() || isComputeHalted() || isWorkerQuiesceRequested() || (!cycleStarted && paused());
    });
}

void SynchronousScheduler::notifyPresentWaiters() {
    {
        std::lock_guard lock(presentWaitMutex);
    }
    presentWaitCond.notify_all();
}

void SynchronousScheduler::wakePresent() {
    if (const auto target = viewport.lock()) {
        target->input().wake();
    }
}

void SynchronousScheduler::wakeSurface() {
    if (const auto target = viewport.lock()) {
        target->input().wakeSurface();
    }
}

Result SynchronousScheduler::lockState(const std::function<Result()>& func) {
    std::lock_guard stateLock(stateMutex);
    SchedulerCallScope callScope(this);

    quiesceWorkers();
    haltAll();

    struct ResumeGuard {
        SynchronousScheduler& scheduler;
        U64 domainCount = 0;

        ~ResumeGuard() {
            scheduler.resumeAll();
            scheduler.resumeWorkers(domainCount);
            Scheduler::Context::NotifyPendingCompute();
        }
    } resumeGuard{*this, 0};

    Result result = Result::SUCCESS;
    {
        std::unique_lock topoLock(topologyMutex);
        std::unique_lock surfaceLock(surfaceMutex);

        std::vector<std::shared_ptr<Domain>> oldDomains = domains;

        for (const auto& domain : domains) {
            domain->presentSync = true;
            domain->computeSync = true;
            domain->errored.store(false, std::memory_order_release);

            for (auto& node : domain->nodes) {
                if (node.settled && modules.contains(node.name)) {
                    modules.at(node.name)->setSettled(false);
                }
                node.settled = false;
                node.retrying = false;
                for (U64 slot = 0; slot < node.producers.size(); ++slot) {
                    node.reads[slot] = domain->nodes[node.producers[slot]].sequence;
                }
            }
            touch(*domain);
        }

        for (const auto& channel : channels) {
            const U64 offered = channel->offeredSequence.load(std::memory_order_relaxed);
            channel->ackedSequence.store(offered, std::memory_order_relaxed);
        }

        struct TopologyExitGuard {
            SynchronousScheduler& scheduler;
            std::vector<std::shared_ptr<Domain>>& oldDomains;
            U64& resumeDomainCount;

            ~TopologyExitGuard() {
                {
                    std::lock_guard handoffLock(scheduler.handoffMutex);
                    for (const auto& oldDomain : oldDomains) {
                        if (std::ranges::find(scheduler.domains, oldDomain) == scheduler.domains.end()) {
                            oldDomain->retired.store(true, std::memory_order_release);
                            oldDomain->presentWantsIn.store(false, std::memory_order_release);
                        }
                    }
                    for (const auto& domain : scheduler.domains) {
                        domain->presentWantsIn.store(false, std::memory_order_release);
                    }
                }
                scheduler.handoffCond.notify_all();

                scheduler.presentable.store(!scheduler.presentModules.empty(), std::memory_order_release);

                for (const auto& domain : scheduler.domains) {
                    domain->computeSync = false;
                    domain->presentSync = false;
                    domain->errored.store(false, std::memory_order_release);
                    domain->computeCond.notify_all();
                }

                {
                    std::lock_guard errorLock(scheduler.errorMutex);
                    scheduler.incrementGeneration();
                    const U64 newGeneration = scheduler.currentGeneration();
                    std::deque<PendingError> preserved;

                    for (auto& entry : scheduler.pendingErrors) {
                        std::unordered_set<std::string> remaining;
                        for (const auto& name : entry.failedModules) {
                            if (scheduler.modules.contains(name)) {
                                remaining.insert(name);
                            }
                        }

                        if (remaining.empty()) {
                            continue;
                        }

                        for (const auto& domain : scheduler.domains) {
                            for (const auto& node : domain->nodes) {
                                if (remaining.contains(node.name)) {
                                    domain->errored.store(true, std::memory_order_release);
                                    break;
                                }
                            }
                        }

                        entry.failedModules = std::move(remaining);
                        entry.generation = newGeneration;
                        preserved.push_back(std::move(entry));
                    }

                    scheduler.pendingErrors = std::move(preserved);
                }

                resumeDomainCount = scheduler.domains.size();
            }
        } topologyGuard{*this, oldDomains, resumeGuard.domainCount};

        result = func();
    }

    notifyPresentWaiters();

    if (started.load(std::memory_order_acquire) && !isStopping() && resumeGuard.domainCount > 1) {
        const Result workerResult = syncWorkerCount(resumeGuard.domainCount - 1);
        if (result == Result::SUCCESS && workerResult != Result::SUCCESS) {
            result = workerResult;
        }
    }

    return result;
}

}  // namespace Jetstream
