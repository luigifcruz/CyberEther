#ifndef JETSTREAM_SRC_SAMURAI_OPTIMIZER_HH
#define JETSTREAM_SRC_SAMURAI_OPTIMIZER_HH

#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

Result OptimizeIR(KernelIR& ir);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SRC_SAMURAI_OPTIMIZER_HH
