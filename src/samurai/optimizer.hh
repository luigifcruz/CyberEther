#ifndef JETSTREAM_SAMURAI_OPTIMIZER_HH
#define JETSTREAM_SAMURAI_OPTIMIZER_HH

#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

Result OptimizeIR(KernelIR& ir);
Result ContractMulAdds(KernelIR& ir);
Result ScheduleReads(KernelIR& ir);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_OPTIMIZER_HH
