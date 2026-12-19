#ifndef JETSTREAM_SAMURAI_HH
#define JETSTREAM_SAMURAI_HH

#include <memory>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "jetstream/types.hh"
#include "jetstream/logger.hh"

namespace Jetstream {

namespace detail::samurai {
struct Kernel;
}

class JETSTREAM_API Samurai {
 public:
    enum class Target : U8 {
        PTX   = 0,
        SPIRV = 1,
        MSL   = 2,
    };

    using SpecValue = std::variant<
        bool,
        I64,
        U64,
        F64,
        DataType,
        std::vector<U64>
    >;
    using SpecMap = std::unordered_map<std::string, SpecValue>;

    struct Options {
        Target target = Target::PTX;
        std::string arch = "sm_80";
        bool optimize = true;
        bool useCache = true;
        bool preserveFloat16Denorms = false;
        bool shaderIntegerDotProduct = false;
    };

    struct Diagnostic {
        // One-based source coordinates, or zero for errors outside the source.
        U64 line = 0;
        U64 column = 0;
        std::string message;
    };

    struct ParamLayout {
        std::string name;
        DataType dataType = DataType::None;
        bool isBuffer = false;
        bool isMutable = false;
        U32 binding = 0;
        U32 pushConstantOffset = 0;
        U32 cudaArgIndex = 0;
        U32 elementAlignment = 0;
    };

    struct Plan;

    struct Artifact {
        std::string kernelName;
        Target target = Target::PTX;
        std::string ptx;
        std::vector<U32> spirv;
        std::string msl;
        Extent3D<U32> workgroupSize = {1, 1, 1};
        U32 sharedMemoryBytes = 0;
        U32 pushConstantBytes = 0;
        bool usesSubgroupOps = false;
        bool usesPointerMemory = false;
        std::vector<ParamLayout> params;
        U64 hash = 0;

     private:
        std::shared_ptr<const detail::samurai::Kernel> program;

        friend class Samurai;
        friend struct detail::samurai::Kernel;
    };

    struct CacheStats {
        U64 hits = 0;
        U64 misses = 0;
        U64 entries = 0;
    };

    struct FusionStats {
        U64 launches = 0;
        U64 horizontal = 0;
        U64 vertical = 0;
    };

    Samurai();
    ~Samurai();

    Samurai(const Samurai&) = delete;
    Samurai& operator=(const Samurai&) = delete;

    Result compile(const std::string& source,
                   const SpecMap& specs,
                   const Options& options,
                   Artifact& artifact);
    Result compile(const std::string& source,
                   const SpecMap& specs,
                   const Options& options,
                   Artifact& artifact,
                   Diagnostic& diagnostic);
    Result compileFile(const std::string& path,
                       const SpecMap& specs,
                       const Options& options,
                       Artifact& artifact);
    Result compileFile(const std::string& path,
                       const SpecMap& specs,
                       const Options& options,
                       Artifact& artifact,
                       Diagnostic& diagnostic);
    Result clearCache();
    CacheStats cacheStats() const;

    static Result Compile(const std::string& source,
                          const SpecMap& specs,
                          const Options& options,
                          Artifact& artifact);
    static Result Compile(const std::string& source,
                          const SpecMap& specs,
                          const Options& options,
                          Artifact& artifact,
                          Diagnostic& diagnostic);
    static Result CompileFile(const std::string& path,
                              const SpecMap& specs,
                              const Options& options,
                              Artifact& artifact);
    static Result CompileFile(const std::string& path,
                              const SpecMap& specs,
                              const Options& options,
                              Artifact& artifact,
                              Diagnostic& diagnostic);
    static Result ClearCache();
    static CacheStats GetCacheStats();
    static FusionStats GetFusionStats();

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;

    static Samurai& DefaultInstance();
};

}  // namespace Jetstream

#endif  // JETSTREAM_SAMURAI_HH
