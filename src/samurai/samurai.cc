#include "jetstream/samurai.hh"

#include <algorithm>
#include <bit>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "samurai/backend.hh"
#include "samurai/frontend.hh"
#include "samurai/ptx/backend.hh"
#include "samurai/spirv/backend.hh"

namespace Jetstream {

namespace {

void HashMix(U64& h, const U64 v) {
    h ^= v;
    h *= 1099511628211ULL;
}

void HashString(U64& h, const std::string& s) {
    HashMix(h, s.size());
    for (const char c : s) {
        HashMix(h, static_cast<U8>(c));
    }
}

U64 ComputeCompileHash(const std::string& source,
                       const Samurai::SpecMap& specs,
                       const Samurai::Options& options) {
    U64 h = 14695981039346656037ULL;
    HashString(h, source);
    HashMix(h, static_cast<U64>(options.target));
    HashString(h, options.arch);
    HashMix(h, options.optimize ? 1ULL : 0ULL);

    std::vector<std::string> keys;
    keys.reserve(specs.size());
    for (const auto& [k, _] : specs) {
        keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end());

    for (const auto& key : keys) {
        HashString(h, key);
        const auto& val = specs.at(key);
        HashMix(h, val.index());
        std::visit([&](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, bool>) {
                HashMix(h, v ? 1ULL : 0ULL);
            } else if constexpr (std::is_same_v<T, I64>) {
                HashMix(h, static_cast<U64>(v));
            } else if constexpr (std::is_same_v<T, U64>) {
                HashMix(h, v);
            } else if constexpr (std::is_same_v<T, F64>) {
                HashMix(h, std::bit_cast<U64>(v));
            } else if constexpr (std::is_same_v<T, DataType>) {
                HashMix(h, static_cast<U64>(v));
            } else if constexpr (std::is_same_v<T, std::vector<U64>>) {
                HashMix(h, v.size());
                for (const U64 elem : v) {
                    HashMix(h, elem);
                }
            }
        }, val);
    }

    return h;
}

std::unique_ptr<detail::samurai::Backend> CreateBackend(const Samurai::Target target) {
    switch (target) {
        case Samurai::Target::PTX:
            return std::make_unique<detail::samurai::Ptx::PtxBackend>();
        case Samurai::Target::SPIRV:
            return std::make_unique<detail::samurai::Spirv::SpirvBackend>();
    }
    return nullptr;
}

}  // namespace

struct Samurai::Impl {
    struct CacheEntry {
        std::string source;
        Samurai::SpecMap specs;
        Samurai::Target target = Samurai::Target::PTX;
        std::string arch;
        bool optimize = true;
        Artifact artifact;
    };

    mutable std::mutex mutex;
    std::unordered_map<U64, std::vector<CacheEntry>> cache;
    U64 hits = 0;
    U64 misses = 0;
    U64 entryCount = 0;
};

Samurai::Samurai()
    : pimpl(std::make_unique<Impl>()) {}

Samurai::~Samurai() = default;

Samurai& Samurai::DefaultInstance() {
    static Samurai instance;
    return instance;
}

Result Samurai::compile(const std::string& source,
                        const SpecMap& specs,
                        const Options& options,
                        Artifact& artifact) {
    const U64 hash = ComputeCompileHash(source, specs, options);

    if (options.useCache) {
        std::lock_guard<std::mutex> lock(pimpl->mutex);
        if (const auto it = pimpl->cache.find(hash); it != pimpl->cache.end()) {
            for (const auto& entry : it->second) {
                if (entry.target == options.target &&
                    entry.arch == options.arch &&
                    entry.optimize == options.optimize &&
                    entry.source == source &&
                    entry.specs == specs) {
                    artifact = entry.artifact;
                    ++pimpl->hits;
                    return Result::SUCCESS;
                }
            }
        }
    }

    try {
        const detail::samurai::KernelIR ir = detail::samurai::CompileToIR(source, specs, options.optimize);

        auto backend = CreateBackend(options.target);
        if (!backend) {
            JST_ERROR("[SAMURAI] Unsupported compilation target.");
            return Result::ERROR;
        }

        Artifact out;
        out.kernelName = ir.name;
        out.target = options.target;
        out.workgroupSize = {ir.wgX, ir.wgY, ir.wgZ};
        out.sharedMemoryBytes = ir.totalSharedBytes();
        out.pushConstantBytes = ir.pushConstantBytes;
        out.usesSubgroupOps = ir.usesShfl || ir.usesBallot;
        out.usesPointerMemory = ir.usesPtrMemory;
        out.hash = hash;

        out.params.reserve(ir.bufParams.size() + ir.scalarParams.size());
        for (const auto& bp : ir.bufParams) {
            ParamLayout p;
            p.name = bp.name;
            p.dataType = bp.originalDataType;
            p.isBuffer = true;
            p.isMutable = bp.isMut;
            p.binding = bp.binding;
            p.cudaArgIndex = bp.cudaArgIndex;
            out.params.push_back(std::move(p));
        }
        for (const auto& sp : ir.scalarParams) {
            ParamLayout p;
            p.name = sp.name;
            p.dataType = sp.originalDataType;
            p.isBuffer = false;
            p.isMutable = false;
            p.pushConstantOffset = sp.pushOffset;
            p.cudaArgIndex = sp.cudaArgIndex;
            out.params.push_back(std::move(p));
        }

        JST_CHECK(backend->lower(ir, options, out));

        if (options.useCache) {
            std::lock_guard<std::mutex> lock(pimpl->mutex);
            auto& bucket = pimpl->cache[hash];
            const bool exists = std::any_of(bucket.begin(), bucket.end(), [&](const auto& entry) {
                return entry.target == options.target &&
                       entry.arch == options.arch &&
                       entry.optimize == options.optimize &&
                       entry.source == source &&
                       entry.specs == specs;
            });
            if (!exists) {
                bucket.push_back({source, specs, options.target, options.arch, options.optimize, out});
                ++pimpl->entryCount;
            }
            ++pimpl->misses;
        }

        artifact = std::move(out);
        return Result::SUCCESS;
    } catch (const std::exception& e) {
        JST_ERROR("[SAMURAI] Compilation failed: {}", e.what());
        return Result::ERROR;
    } catch (...) {
        JST_ERROR("[SAMURAI] Compilation failed with unknown error.");
        return Result::ERROR;
    }
}

Result Samurai::compileFile(const std::string& path,
                            const SpecMap& specs,
                            const Options& options,
                            Artifact& artifact) {
    std::ifstream file(path);
    if (!file.is_open()) {
        JST_ERROR("[SAMURAI] Failed to open kernel file '{}'.", path);
        return Result::ERROR;
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    return compile(ss.str(), specs, options, artifact);
}

Result Samurai::clearCache() {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->cache.clear();
    pimpl->hits = 0;
    pimpl->misses = 0;
    pimpl->entryCount = 0;
    return Result::SUCCESS;
}

Samurai::CacheStats Samurai::cacheStats() const {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    return {pimpl->hits, pimpl->misses, pimpl->entryCount};
}

Result Samurai::Compile(const std::string& source,
                        const SpecMap& specs,
                        const Options& options,
                        Artifact& artifact) {
    return DefaultInstance().compile(source, specs, options, artifact);
}

Result Samurai::CompileFile(const std::string& path,
                            const SpecMap& specs,
                            const Options& options,
                            Artifact& artifact) {
    return DefaultInstance().compileFile(path, specs, options, artifact);
}

Result Samurai::ClearCache() {
    return DefaultInstance().clearCache();
}

Samurai::CacheStats Samurai::GetCacheStats() {
    return DefaultInstance().cacheStats();
}

}  // namespace Jetstream
