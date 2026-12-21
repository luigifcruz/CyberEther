#ifndef JETSTREAM_SAMURAI_BACKEND_HH
#define JETSTREAM_SAMURAI_BACKEND_HH

#include "jetstream/samurai.hh"
#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

struct TargetCaps {
    bool nativeDp4a = false;
    bool nativePrmt = false;
    bool nativeHypot = false;
    bool nativeFrexp = false;
    bool nativeMulAdd = false;
    bool scheduleReads = false;
};

class Backend {
 public:
    virtual ~Backend() = default;

    virtual TargetCaps caps(const Samurai::Options&) const {
        return {};
    }

    virtual Result lower(const KernelIR& ir,
                         const Samurai::Options& options,
                         Samurai::Artifact& artifact) = 0;
};

Result LowerIR(KernelIR& ir, const Samurai::Options& options, Samurai::Artifact& artifact);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_BACKEND_HH
