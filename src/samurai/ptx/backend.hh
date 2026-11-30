#ifndef JETSTREAM_SRC_SAMURAI_PTX_BACKEND_HH
#define JETSTREAM_SRC_SAMURAI_PTX_BACKEND_HH

#include "samurai/backend.hh"

namespace Jetstream::detail::samurai::Ptx {

class PtxBackend final : public Backend {
 public:
    Result lower(const KernelIR& ir,
                 const Samurai::Options& options,
                 Samurai::Artifact& artifact) override;
};

}  // namespace Jetstream::detail::samurai::Ptx

#endif  // JETSTREAM_SRC_SAMURAI_PTX_BACKEND_HH
