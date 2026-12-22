#ifndef JETSTREAM_RUNTIME_HH
#define JETSTREAM_RUNTIME_HH

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "jetstream/types.hh"

namespace Jetstream {

class Module;

enum class JETSTREAM_API RuntimeType : uint8_t {
    NONE = 0,
    NATIVE = 1 << 0,
    MLIR   = 1 << 1,
    PYTHON = 1 << 2,
};

class JETSTREAM_API Runtime {
 public:
    struct Impl;
    struct Context;
    struct TimingControl;
    struct TimingRequest;

    struct Timing {
        struct Stage {
            std::string block;
            std::string module;
            std::string kernel;
            U64 launch = 0;

            bool operator==(const Stage&) const = default;
        };

        struct Entry {
            U64 id = 0;
            std::string runtime;
            std::string device;
            std::string backend;
            std::vector<Stage> stages;
            bool estimated = false;
            U64 calls = 0;
            U64 skipped = 0;
            F64 totalMs = 0.0;
            F32 lastMs = 0.0f;
            F32 peakMs = 0.0f;
            F64 lastAtMs = 0.0;

            U64 launches() const {
                return stages.empty() ? 0 : stages.back().launch;
            }

            bool fused() const {
                return launches() && launches() < stages.size();
            }
        };

        struct Totals {
            F64 totalMs = 0.0;
            U64 calls = 0;
            U64 skipped = 0;
            U64 launches = 0;
            U64 savedLaunches = 0;
        };

        struct Activity {
            U64 yields = 0;
            U64 timeouts = 0;
            U64 pendingPolls = 0;
        };

        struct Node {
            std::string block;
            std::string module;
            std::string runtime;
            std::string device;
            std::string backend;
            U64 domain = 0;
            U64 segment = 0;
            bool buffered = false;
            bool settled = false;
            U64 firstGroup = 0;
            U64 lastGroup = 0;
            Activity activity;
        };

        struct Link {
            U64 from = 0;
            U64 to = 0;
            bool handoff = false;
            U64 offered = 0;
            U64 consumed = 0;
            U64 empty = 0;
            U64 skipped = 0;
            U64 throttled = 0;
            U64 discarded = 0;
        };

        struct Wait {
            std::string label;
            U64 calls = 0;
            F64 totalMs = 0.0;
            F64 peakMs = 0.0;
        };

        U64 session = 0;
        F64 elapsedMs = 0.0;
        U64 workCycles = 0;
        F64 totalMs = 0.0;
        U64 calls = 0;
        U64 skipped = 0;
        U64 launches = 0;
        U64 savedLaunches = 0;
        U64 settled = 0;
        Totals unlisted;
        std::vector<Entry> entries;
        std::vector<Node> nodes;
        std::vector<Link> links;
        std::unordered_map<std::string, Wait> waits;

        JETSTREAM_API void summarize();
    };

    typedef std::unordered_map<std::string, std::shared_ptr<Module>> Modules;

    Runtime(const std::string& name, const DeviceType& device, const RuntimeType& type);

    Result create(const Modules& modules, const std::shared_ptr<TimingControl>& timing = {});
    Result destroy();
    [[nodiscard]] std::shared_ptr<TimingRequest> requestTiming();
    Timing timing() const;

    Result compute(const std::vector<std::string>& modules,
                   std::unordered_set<std::string>& skippedModules,
                   std::unordered_set<std::string>& stalledModules,
                   std::unordered_set<std::string>& failedModules);

 private:
    std::shared_ptr<Impl> impl;
};

JETSTREAM_API const char* GetRuntimeName(const RuntimeType& runtime);
JETSTREAM_API const char* GetRuntimePrettyName(const RuntimeType& runtime);
JETSTREAM_API RuntimeType StringToRuntime(const std::string& runtime);

inline constexpr RuntimeType operator|(RuntimeType lhs, RuntimeType rhs) {
    return static_cast<RuntimeType>(static_cast<uint8_t>(lhs) | static_cast<uint8_t>(rhs));
}

inline constexpr RuntimeType operator&(RuntimeType lhs, RuntimeType rhs) {
    return static_cast<RuntimeType>(static_cast<uint8_t>(lhs) & static_cast<uint8_t>(rhs));
}

inline std::ostream& operator<<(std::ostream& os, const RuntimeType& runtime) {
    return os << GetRuntimePrettyName(runtime);
}

}  // namespace Jetstream

template <> struct jst::fmt::formatter<Jetstream::RuntimeType> : ostream_formatter {};

#endif  // JETSTREAM_RUNTIME_HH
