#include "samurai/backend.hh"

#include <memory>
#include <utility>

#include "jetstream/macros.hh"
#include "samurai/legalize.hh"
#include "samurai/msl/backend.hh"
#include "samurai/optimizer.hh"
#include "samurai/ptx/backend.hh"
#include "samurai/spirv/backend.hh"

namespace Jetstream::detail::samurai {

namespace {

std::unique_ptr<Backend> CreateBackend(const Samurai::Target target) {
    switch (target) {
        case Samurai::Target::PTX:
            return std::make_unique<Ptx::Backend>();
        case Samurai::Target::SPIRV:
            return std::make_unique<Spirv::Backend>();
        case Samurai::Target::MSL:
            return std::make_unique<Msl::Backend>();
    }

    return nullptr;
}

}  // namespace

Result LowerIR(KernelIR& ir, const Samurai::Options& options, Samurai::Artifact& artifact) {
    auto backend = CreateBackend(options.target);
    if (!backend) {
        JST_ERROR("[SAMURAI] Unsupported compilation target.");
        return Result::ERROR;
    }

    const auto caps = backend->caps(options);
    bool legalized = false;
    JST_CHECK(LegalizeIR(ir, caps, legalized));
    if (options.optimize && legalized) {
        JST_CHECK(OptimizeIR(ir));
    }
    // Count uses in the final kernel, after dispatch fusion and legalization.
    if (options.optimize && caps.nativeMulAdd) {
        JST_CHECK(ContractMulAdds(ir));
    }

    if (options.optimize && caps.scheduleReads) {
        JST_CHECK(ScheduleReads(ir));
    }

    artifact.kernelName = ir.name;
    artifact.target = options.target;
    artifact.workgroupSize = {ir.wgX, ir.wgY, ir.wgZ};
    artifact.sharedMemoryBytes = ir.totalSharedBytes();
    artifact.pushConstantBytes = ir.pushConstantBytes;
    artifact.usesSubgroupOps = ir.usesShfl || ir.usesBallot || ir.usesSubgroupArith;
    artifact.usesPointerMemory = ir.usesPtrMemory;

    artifact.params.reserve(ir.bufParams.size() + ir.scalarParams.size());
    for (const auto& buffer : ir.bufParams) {
        Samurai::ParamLayout param;
        param.name = buffer.name;
        param.dataType = buffer.originalDataType;
        param.isBuffer = true;
        param.isMutable = buffer.isMut;
        param.binding = buffer.binding;
        param.elementAlignment = IRTypeAlign(buffer.elemType);
        param.cudaArgIndex = buffer.cudaArgIndex;
        artifact.params.push_back(std::move(param));
    }
    for (const auto& scalar : ir.scalarParams) {
        Samurai::ParamLayout param;
        param.name = scalar.name;
        param.dataType = scalar.originalDataType;
        param.pushConstantOffset = scalar.pushOffset;
        param.cudaArgIndex = scalar.cudaArgIndex;
        artifact.params.push_back(std::move(param));
    }

    return backend->lower(ir, options, artifact);
}

}  // namespace Jetstream::detail::samurai
