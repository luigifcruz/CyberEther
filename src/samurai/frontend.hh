#ifndef JETSTREAM_SRC_SAMURAI_FRONTEND_HH
#define JETSTREAM_SRC_SAMURAI_FRONTEND_HH

#include <string>

#include "jetstream/samurai.hh"
#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

KernelIR CompileToIR(const std::string& source,
                     const Samurai::SpecMap& specs,
                     bool optimize = true);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SRC_SAMURAI_FRONTEND_HH
