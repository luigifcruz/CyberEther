#ifndef JETSTREAM_SAMURAI_FUSION_HH
#define JETSTREAM_SAMURAI_FUSION_HH

#include <optional>

#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

struct Kernel {
    struct Input {
        bool pointwise = false;
        std::vector<U32> zeroOffsets;
    };

    static std::shared_ptr<const Kernel> FromArtifact(const Samurai::Artifact& artifact) {
        return artifact.program;
    }

    KernelIR ir;
    Samurai::Options options;
    U32 scalarAlignment = 1;
    bool barrier = false;
    bool elementwise = false;
    std::optional<U64> bound;
    std::optional<U32> output;
    std::vector<Input> inputs;
};

struct Fusion {
    static constexpr U32 MaxBuffers = 16;
    static constexpr U32 MaxStages = 16;
    static constexpr U32 MaxMappedElements = 32768;

    // Stage::bind omits exactly one buffer for each forwarded input. Only
    // extend chains of elementwise maps; keep the original limit otherwise.
    struct BufferBudget {
        U64 original = 0;
        U32 forwarded = 0;
        bool mapsOnly = true;

        bool append(const Kernel& program, bool forwardsInput) {
            original += program.ir.bufParams.size();
            forwarded += forwardsInput;
            mapsOnly &= program.elementwise;
            return original <= MaxBuffers || (mapsOnly && original <= MaxBuffers + forwarded);
        }
    };

    struct Dispatch {
        std::shared_ptr<const Kernel> program;
        U32 groups;
        std::optional<U32> input;
        std::optional<U32> output;

        bool operator==(const Dispatch&) const = default;
    };

    std::vector<Dispatch> dispatches;
    bool operator==(const Fusion&) const = default;
};

std::shared_ptr<const Kernel> PrepareFusion(const KernelIR& ir, const Samurai::Options& options);
U32 ScalarBase(U32 bytes, const Kernel& program);
Result CompileFusion(const Fusion& fusion, Samurai::Artifact& artifact);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_FUSION_HH
