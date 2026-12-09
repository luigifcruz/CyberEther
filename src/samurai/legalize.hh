#ifndef JETSTREAM_SAMURAI_LEGALIZE_HH
#define JETSTREAM_SAMURAI_LEGALIZE_HH

#include "samurai/backend.hh"
#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

Result LegalizeIR(KernelIR& ir, const TargetCaps& caps, bool& changed);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_LEGALIZE_HH
