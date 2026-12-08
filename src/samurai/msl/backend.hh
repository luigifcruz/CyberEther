#ifndef JETSTREAM_SAMURAI_MSL_BACKEND_HH
#define JETSTREAM_SAMURAI_MSL_BACKEND_HH

#include "samurai/backend.hh"

namespace Jetstream::detail::samurai::Msl {

class Backend final : public samurai::Backend {
 public:
    Result lower(const KernelIR& ir,
                 const Samurai::Options& options,
                 Samurai::Artifact& artifact) override;
};

}  // namespace Jetstream::detail::samurai::Msl

#endif  // JETSTREAM_SAMURAI_MSL_BACKEND_HH
