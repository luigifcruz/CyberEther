#ifndef JETSTREAM_SRC_SAMURAI_PTX_LOWER_HH
#define JETSTREAM_SRC_SAMURAI_PTX_LOWER_HH

#include "samurai/ir.hh"
#include "samurai/ptx/analysis.hh"
#include "samurai/ptx/context.hh"

namespace Jetstream::detail::samurai::Ptx {

// Modular domain lowering units. Each returns true if it handled the instruction.
bool LowerArith(PtxContext& ctx, const PtxAnalysis& analysis, const Inst& in);
bool LowerMemory(PtxContext& ctx, const PtxAnalysis& analysis, const Inst& in);
bool LowerWarp(PtxContext& ctx, const PtxAnalysis& analysis, const Inst& in);
bool LowerIntrinsic(PtxContext& ctx, const PtxAnalysis& analysis, const Inst& in);

// Control-flow and block dispatch.
Result LowerInst(PtxContext& ctx, const PtxAnalysis& analysis, const Inst& in);
Result LowerBlock(PtxContext& ctx, const PtxAnalysis& analysis, const Block& blk);

}  // namespace Jetstream::detail::samurai::Ptx

#endif  // JETSTREAM_SRC_SAMURAI_PTX_LOWER_HH
