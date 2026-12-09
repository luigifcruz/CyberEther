#ifndef JETSTREAM_SCHEDULER_CONTEXT_HH
#define JETSTREAM_SCHEDULER_CONTEXT_HH

#include <chrono>

#include "jetstream/scheduler.hh"

namespace Jetstream {

struct SynchronousScheduler;

struct JETSTREAM_API Scheduler::Context {
 public:
    virtual Result presentInitialize();
    virtual Result presentCapture();
    virtual Result presentSubmit();

    virtual Result hasPendingCompute();

    virtual bool bufferAcceptsInput();
    bool bufferHasInput() const;

    static void NotifyPendingCompute();
    static void NotifyPendingComputeAt(std::chrono::steady_clock::time_point deadline);

 private:
    void setBufferHasInput(bool fresh);

    bool bufferInput = true;

    friend struct SynchronousScheduler;
};

}  // namespace Jetstream

#endif  // JETSTREAM_SCHEDULER_CONTEXT_HH
