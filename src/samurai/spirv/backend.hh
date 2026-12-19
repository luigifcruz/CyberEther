#ifndef JETSTREAM_SAMURAI_SPIRV_BACKEND_HH
#define JETSTREAM_SAMURAI_SPIRV_BACKEND_HH

#include "samurai/backend.hh"

namespace Jetstream::detail::samurai::Spirv {

class Backend final : public samurai::Backend {
 public:
    TargetCaps caps(const Samurai::Options& options) const override;

    Result lower(const KernelIR& ir,
                 const Samurai::Options& options,
                 Samurai::Artifact& artifact) override;
};

}  // namespace Jetstream::detail::samurai::Spirv

#endif  // JETSTREAM_SAMURAI_SPIRV_BACKEND_HH
