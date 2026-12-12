#ifndef JETSTREAM_SAMURAI_FUSION_HH
#define JETSTREAM_SAMURAI_FUSION_HH

#include <optional>

#include "samurai/ir.hh"

namespace Jetstream::detail::samurai {

struct Program {
    struct Input {
        bool pointwise = false;
        std::vector<U32> zeroOffsets;
    };

    static std::shared_ptr<const Program> FromArtifact(const Samurai::Artifact& artifact) {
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
    static constexpr U32 MaxMappedElements = 32768;

    struct Dispatch {
        std::shared_ptr<const Program> program;
        U32 groups;
        std::optional<U32> input;
        std::optional<U32> output;

        bool operator==(const Dispatch&) const = default;
    };

    std::vector<Dispatch> dispatches;
    bool operator==(const Fusion&) const = default;
};

std::shared_ptr<const Program> PrepareFusion(const KernelIR& ir, const Samurai::Options& options);
U32 ScalarBase(U32 bytes, const Program& program);
Result CompileFusion(const Fusion& fusion, Samurai::Artifact& artifact);

}  // namespace Jetstream::detail::samurai

#endif  // JETSTREAM_SAMURAI_FUSION_HH
