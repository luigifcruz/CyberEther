#ifndef JETSTREAM_RUNTIME_CONTEXT_HH
#define JETSTREAM_RUNTIME_CONTEXT_HH

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "jetstream/runtime.hh"

namespace Jetstream {

struct JETSTREAM_API Runtime::Context {
 public:
    struct Plan {
        struct Step {
            Plan* plan;
            U64 index;
        };

        virtual ~Plan() = default;
        virtual U64 size() const = 0;
        virtual std::string kernelName(U64 index) const = 0;
        virtual U64 prepare(std::span<const Step> steps) = 0;
    };

    struct Diagnostic {
        bool healthy = true;
        std::string status;
        std::vector<std::string> console;
        std::optional<U64> line;
        std::optional<U64> column;
    };

    virtual ~Context() = default;

    virtual Plan* preparePlan();
    virtual void computeCommit();

    virtual Diagnostic diagnostic() const;

 protected:
    void recordKernel(const std::string& name);

 private:
    struct Dispatch {
        const Module* module = nullptr;
        std::string kernel;
        U64 launch = 0;
    };

    std::vector<Dispatch>* trace = nullptr;

    friend struct Runtime::Impl;
};

}  // namespace Jetstream

#endif  // JETSTREAM_RUNTIME_CONTEXT_HH
