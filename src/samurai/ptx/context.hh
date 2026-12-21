#ifndef JETSTREAM_SAMURAI_PTX_CONTEXT_HH
#define JETSTREAM_SAMURAI_PTX_CONTEXT_HH

#include <sstream>
#include <string>

#include "jetstream/types.hh"
#include "samurai/ir.hh"

namespace Jetstream::detail::samurai::Ptx {

U32 ParseSmVersion(const std::string& arch);

class Context {
 public:
    Context(const KernelIR& ir, std::string targetArch, bool optimize = true);

    const KernelIR& ir() const { return kernelIr; }
    const std::string& targetArch() const { return arch; }
    const std::string& ptxVersion() const { return ptxVer; }
    U32 smVersion() const { return smVer; }
    bool supportsSm(U32 minSm) const { return smVer >= minSm; }
    bool optimize() const { return optimizeEnabled; }

    std::ostringstream& out() { return stream; }
    std::string str() const { return stream.str(); }

    U32 nextLabelId() { return labelCounter++; }

    bool usesWarpMask() const {
        return kernelIr.usesShfl || kernelIr.usesBallot || kernelIr.usesSubgroupArith;
    }

    std::string warpMaskReg(const U32 depth) const {
        return "%wm" + std::to_string(depth);
    }

    std::string currentWarpMask() const {
        return warpMaskReg(warpMaskDepth);
    }

    U32 currentWarpMaskDepth() const { return warpMaskDepth; }
    void setWarpMaskDepth(const U32 depth) { warpMaskDepth = depth; }

    std::string reg(ValueId id) const;

    // Type helpers for scalar IR types. An unsupported type is reported once,
    // and status() returns ERROR from then on.
    std::string regType(IRType t);
    std::string memSuffix(IRType t);
    std::string arithSuffix(IRType t);
    Result status() const;

    static std::string ParamType(IRType t);
    static std::string BitSuffix(IRType t);
    static std::string HexF32(F32 f);
    static std::string HexF64(F64 d);

 private:
    const KernelIR& kernelIr;
    std::string arch;
    std::string ptxVer = "8.0";
    U32 smVer = 80;
    std::ostringstream stream;
    U32 labelCounter = 0;
    U32 warpMaskDepth = 0;
    bool optimizeEnabled = true;
    bool unsupportedType = false;

    std::string unsupported(const char* kind, IRType t);
};

}  // namespace Jetstream::detail::samurai::Ptx

#endif  // JETSTREAM_SAMURAI_PTX_CONTEXT_HH
