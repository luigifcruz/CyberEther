#ifndef JETSTREAM_SAMURAI_PTX_LOWER_HH
#define JETSTREAM_SAMURAI_PTX_LOWER_HH

#include "samurai/ir.hh"
#include "samurai/ptx/analysis.hh"
#include "samurai/ptx/context.hh"

namespace Jetstream::detail::samurai::Ptx {

// Modular domain lowering units. Each returns true if it handled the instruction.
void EmitNarrowWrap(Context& ctx, IRType type, const std::string& reg);
bool LowerArith(Context& ctx, const Analysis& analysis, const Inst& in);
bool LowerMemory(Context& ctx, const Analysis& analysis, const Inst& in);
bool LowerWarp(Context& ctx, const Analysis& analysis, const Inst& in);
bool LowerIntrinsic(Context& ctx, const Analysis& analysis, const Inst& in);

// Control-flow and block dispatch.
Result LowerInst(Context& ctx, const Analysis& analysis, const Inst& in);
Result LowerBlock(Context& ctx, const Analysis& analysis, const Block& blk);

}  // namespace Jetstream::detail::samurai::Ptx

#endif  // JETSTREAM_SAMURAI_PTX_LOWER_HH
