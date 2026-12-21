#ifndef JETSTREAM_SAMURAI_PTX_ANALYSIS_HH
#define JETSTREAM_SAMURAI_PTX_ANALYSIS_HH

#include <string>
#include <unordered_map>
#include <utility>

#include "samurai/ir.hh"
#include "samurai/ptx/context.hh"

namespace Jetstream::detail::samurai::Ptx {

// Pre-lowering PTX analysis: immediate operand table and [%base + imm] addressing-mode splitting.
class Analysis {
 public:
    explicit Analysis(const KernelIR& ir);

    U64 constantOrZero(const ValueId id) const {
        const auto it = intConsts.find(id);
        if (it == intConsts.end()) {
            return 0;
        }
        return it->second.second == IRType::U32 ? static_cast<U32>(it->second.first) : it->second.first;
    }

    bool isIntConst(ValueId id) const { return intConsts.contains(id); }

    std::string immOrReg(const Context& ctx, ValueId id) const;

    // Split an element index into (baseIdx, byteOffset) for PTX [%reg + imm] addressing.
    std::pair<ValueId, I64> splitAddrOffset(ValueId idx, U32 elemSize) const;

    static std::string MemOperand(const char* baseReg, I64 byteOff);

 private:
    std::unordered_map<ValueId, std::pair<U64, IRType>> intConsts;
    std::unordered_map<ValueId, std::pair<ValueId, I64>> addImms;

    void collectBlock(const Block& blk);
};

}  // namespace Jetstream::detail::samurai::Ptx

#endif  // JETSTREAM_SAMURAI_PTX_ANALYSIS_HH
