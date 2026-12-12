#ifndef JETSTREAM_SAMURAI_FRONTEND_HH
#define JETSTREAM_SAMURAI_FRONTEND_HH

#include <string>

#include "jetstream/samurai.hh"
#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

Result CompileToIR(const std::string& source,
                   const Samurai::SpecMap& specs,
                   bool optimize,
                   KernelIR& ir,
                   Samurai::Diagnostic& diagnostic);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_FRONTEND_HH
