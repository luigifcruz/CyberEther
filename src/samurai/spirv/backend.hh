#ifndef JETSTREAM_SRC_SAMURAI_SPIRV_BACKEND_HH
#define JETSTREAM_SRC_SAMURAI_SPIRV_BACKEND_HH

#include "samurai/backend.hh"

namespace Jetstream::detail::samurai::Spirv {

class SpirvBackend final : public Backend {
 public:
    Result lower(const KernelIR& ir,
                 const Samurai::Options& options,
                 Samurai::Artifact& artifact) override;
};

}  // namespace Jetstream::detail::samurai::Spirv

#endif  // JETSTREAM_SRC_SAMURAI_SPIRV_BACKEND_HH
