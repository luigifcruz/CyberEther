#ifndef JETSTREAM_SRC_SAMURAI_BACKEND_HH
#define JETSTREAM_SRC_SAMURAI_BACKEND_HH

#include "jetstream/samurai.hh"
#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

class Backend {
 public:
    virtual ~Backend() = default;

    virtual Result lower(const KernelIR& ir,
                         const Samurai::Options& options,
                         Samurai::Artifact& artifact) = 0;
};

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SRC_SAMURAI_BACKEND_HH
