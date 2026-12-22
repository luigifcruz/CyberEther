#ifndef JETSTREAM_RUNTIME_TIMING_HH
#define JETSTREAM_RUNTIME_TIMING_HH

#include <atomic>
#include <chrono>
#include <mutex>
#include <utility>

#include "jetstream/runtime.hh"

namespace Jetstream {

struct Runtime::TimingControl {
    struct Owner {
        std::string block;
        std::string localName;
        std::weak_ptr<Module> module;
    };

    std::atomic<U64> session = 0;
    std::mutex mutex;
    U64 requests = 0;
    U64 nextId = 0;
    U64 workCycles = 0;
    std::chrono::steady_clock::time_point started;
    std::unordered_map<std::string, Owner> owners;
    std::unordered_map<std::string, std::vector<Timing::Entry>> entries;
    std::unordered_map<std::string, Timing::Totals> unlisted;
    std::vector<Timing::Node> nodes;
    std::vector<Timing::Link> links;
    std::unordered_map<std::string, U64> indices;
    std::unordered_map<std::string, Timing::Wait> waits;

    void assign(const std::string& name, Owner owner) {
        std::lock_guard lock(mutex);
        owners[name] = std::move(owner);
    }

    void release(const std::string& name) {
        std::lock_guard lock(mutex);
        owners.erase(name);
    }

    void recordLink(U64 current, U64 index, U64 Timing::Link::*counter, bool skipped = false) {
        if (!current) {
            return;
        }
        std::lock_guard lock(mutex);
        if (current == session.load(std::memory_order_acquire) && index < links.size()) {
            ++(links[index].*counter);
            links[index].skipped += skipped;
        }
    }

    void recordPoll(U64 current, U64 index) {
        if (!current) {
            return;
        }
        std::lock_guard lock(mutex);
        if (current == session.load(std::memory_order_acquire) && index < nodes.size()) {
            ++nodes[index].activity.pendingPolls;
        }
    }

    void begin() {
        static std::atomic<U64> sessions{0};
        entries.clear();
        unlisted.clear();
        waits.clear();
        for (auto& node : nodes) {
            node.firstGroup = 0;
            node.lastGroup = 0;
            node.activity = {};
        }
        for (auto& link : links) {
            link = {.from = link.from, .to = link.to, .handoff = link.handoff};
        }
        nextId = 0;
        workCycles = 0;
        started = std::chrono::steady_clock::now();
        session.store(++sessions, std::memory_order_release);
    }

    Timing snapshot(const std::string& block = {});
};

struct Runtime::TimingRequest {
    explicit TimingRequest(const std::shared_ptr<TimingControl>& control) : control(control) {
        std::lock_guard lock(control->mutex);
        if (++control->requests == 1) {
            control->begin();
        }
    }

    ~TimingRequest() {
        std::lock_guard lock(control->mutex);
        if (--control->requests == 0) {
            control->session.store(0, std::memory_order_release);
            control->entries.clear();
            control->unlisted.clear();
            control->waits.clear();
        }
    }

    TimingRequest(const TimingRequest&) = delete;
    TimingRequest& operator=(const TimingRequest&) = delete;

 private:
    std::shared_ptr<TimingControl> control;
};

}  // namespace Jetstream

#endif  // JETSTREAM_RUNTIME_TIMING_HH
