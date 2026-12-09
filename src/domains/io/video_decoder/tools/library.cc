#include "library.hh"

#include <algorithm>
#include <array>
#include <filesystem>
#include <mutex>

#include "jetstream/logger.hh"
#include "jetstream/platform.hh"

namespace Jetstream::Modules {

namespace {

constexpr const char* kDirectoryOverride = "CYBERETHER_FFMPEG_DIRECTORY";
constexpr U64 kErrorStringSize = 128;
constexpr U32 kMajorShift = 16;

struct Release {
    U32 avutil;
    U32 swresample;
    U32 swscale;
    U32 avcodec;
    U32 avformat;
    U32 avfilter;
};

constexpr std::array<Release, 4> kReleases = {{
    {61, 7, 10, 63, 63, 12},
    {60, 6, 9, 62, 62, 11},
    {59, 5, 8, 61, 61, 10},
    {58, 4, 7, 60, 60, 9},
}};

struct RuntimeCache {
    std::mutex mutex;
    std::shared_ptr<FfmpegLibrary> library;
    FfmpegRuntime::Status status;
    bool attempted = false;
};

RuntimeCache& Cache() {
    static RuntimeCache cache;
    return cache;
}

std::string LibraryName(const std::string& name, const U32 major) {
#if defined(JST_OS_MAC)
    return jst::fmt::format("lib{}.{}.dylib", name, major);
#elif defined(JST_OS_WINDOWS)
    return jst::fmt::format("{}-{}.dll", name, major);
#else
    return jst::fmt::format("lib{}.so.{}", name, major);
#endif
}

template<typename T>
bool Resolve(void* handle, T& target, const char* symbol, std::string& missing) {
    std::string error;
    target = reinterpret_cast<T>(Platform::LoadDynamicLibrarySymbol(handle, symbol, error));
    if (!target) {
        missing = symbol;
        return false;
    }
    return true;
}

bool ResolveAvutil(void* handle, FfmpegApi& api, std::string& missing) {
    return Resolve(handle, api.versionInfo, "av_version_info", missing) &&
           Resolve(handle, api.avutilVersion, "avutil_version", missing) &&
           Resolve(handle, api.logSetLevel, "av_log_set_level", missing) &&
           Resolve(handle, api.errorString, "av_strerror", missing) &&
           Resolve(handle, api.malloc, "av_malloc", missing) &&
           Resolve(handle, api.free, "av_free", missing) &&
           Resolve(handle, api.frameAlloc, "av_frame_alloc", missing) &&
           Resolve(handle, api.frameFree, "av_frame_free", missing) &&
           Resolve(handle, api.frameUnref, "av_frame_unref", missing) &&
           Resolve(handle, api.optionSetInt, "av_opt_set_int", missing) &&
           Resolve(handle, api.optionGetInt, "av_opt_get_int", missing) &&
           Resolve(handle, api.optionGetRational, "av_opt_get_q", missing) &&
           Resolve(handle, api.optionGetChannelLayout, "av_opt_get_chlayout", missing) &&
           Resolve(handle, api.channelLayoutDefault, "av_channel_layout_default", missing) &&
           Resolve(handle, api.channelLayoutUninit, "av_channel_layout_uninit", missing);
}

bool ResolveSwresample(void* handle, FfmpegApi& api, std::string& missing) {
    return Resolve(handle, api.swresampleVersion, "swresample_version", missing) &&
           Resolve(handle, api.resampleAllocate, "swr_alloc_set_opts2", missing) &&
           Resolve(handle, api.resampleInit, "swr_init", missing) &&
           Resolve(handle, api.resampleFree, "swr_free", missing) &&
           Resolve(handle, api.resampleConvert, "swr_convert", missing);
}

bool ResolveSwscale(void* handle, FfmpegApi& api, std::string& missing) {
    return Resolve(handle, api.swscaleVersion, "swscale_version", missing) &&
           Resolve(handle, api.scaleGetCachedContext, "sws_getCachedContext", missing) &&
           Resolve(handle, api.scale, "sws_scale", missing) &&
           Resolve(handle, api.scaleFree, "sws_freeContext", missing) &&
           Resolve(handle, api.scaleCoefficients, "sws_getCoefficients", missing) &&
           Resolve(handle, api.scaleSetColorspace, "sws_setColorspaceDetails", missing);
}

bool ResolveAvcodec(void* handle, FfmpegApi& api, std::string& missing) {
    return Resolve(handle, api.avcodecVersion, "avcodec_version", missing) &&
           Resolve(handle, api.codecName, "avcodec_get_name", missing) &&
           Resolve(handle, api.findDecoder, "avcodec_find_decoder", missing) &&
           Resolve(handle, api.codecAlloc, "avcodec_alloc_context3", missing) &&
           Resolve(handle, api.codecFree, "avcodec_free_context", missing) &&
           Resolve(handle, api.codecParameters, "avcodec_parameters_to_context", missing) &&
           Resolve(handle, api.codecOpen, "avcodec_open2", missing) &&
           Resolve(handle, api.sendPacket, "avcodec_send_packet", missing) &&
           Resolve(handle, api.receiveFrame, "avcodec_receive_frame", missing) &&
           Resolve(handle, api.codecFlush, "avcodec_flush_buffers", missing) &&
           Resolve(handle, api.packetAlloc, "av_packet_alloc", missing) &&
           Resolve(handle, api.packetFree, "av_packet_free", missing) &&
           Resolve(handle, api.packetUnref, "av_packet_unref", missing);
}

bool ResolveAvformat(void* handle, FfmpegApi& api, std::string& missing) {
    return Resolve(handle, api.avformatVersion, "avformat_version", missing) &&
           Resolve(handle, api.formatAlloc, "avformat_alloc_context", missing) &&
           Resolve(handle, api.formatOpen, "avformat_open_input", missing) &&
           Resolve(handle, api.formatFindStreamInfo, "avformat_find_stream_info", missing) &&
           Resolve(handle, api.formatClose, "avformat_close_input", missing) &&
           Resolve(handle, api.findBestStream, "av_find_best_stream", missing) &&
           Resolve(handle, api.readFrame, "av_read_frame", missing) &&
           Resolve(handle, api.findInputFormat, "av_find_input_format", missing) &&
           Resolve(handle, api.ioAlloc, "avio_alloc_context", missing) &&
           Resolve(handle, api.ioFree, "avio_context_free", missing);
}

bool ResolveAvfilter(void* handle, FfmpegApi& api, std::string& missing) {
    return Resolve(handle, api.avfilterVersion, "avfilter_version", missing) &&
           Resolve(handle, api.filterGraphAlloc, "avfilter_graph_alloc", missing) &&
           Resolve(handle, api.filterGraphFree, "avfilter_graph_free", missing) &&
           Resolve(handle, api.filterByName, "avfilter_get_by_name", missing) &&
           Resolve(handle, api.filterCreate, "avfilter_graph_create_filter", missing) &&
           Resolve(handle, api.filterLink, "avfilter_link", missing) &&
           Resolve(handle, api.filterGraphConfig, "avfilter_graph_config", missing) &&
           Resolve(handle, api.bufferSourceAdd, "av_buffersrc_add_frame_flags", missing) &&
           Resolve(handle, api.bufferSinkGet, "av_buffersink_get_frame", missing);
}

}  // namespace

FfmpegLibrary::~FfmpegLibrary() {
    for (auto handle = handles.rbegin(); handle != handles.rend(); ++handle) {
        Platform::CloseDynamicLibrary(*handle);
    }
}

const FfmpegApi& FfmpegLibrary::api() const {
    return table;
}

const std::string& FfmpegLibrary::version() const {
    return libraryVersion;
}

std::string FfmpegLibrary::errorString(const int code) const {
    std::array<char, kErrorStringSize> buffer{};
    if (table.errorString(code, buffer.data(), buffer.size()) < 0) {
        return jst::fmt::format("error {}", code);
    }
    return buffer.data();
}

std::shared_ptr<FfmpegLibrary> FfmpegLibrary::Open(const std::vector<std::string>& paths, std::string& error) {
    using Resolver = bool (*)(void*, FfmpegApi&, std::string&);
    constexpr std::array<Resolver, 5> resolvers = {
        ResolveAvutil,
        ResolveSwresample,
        ResolveSwscale,
        ResolveAvcodec,
        ResolveAvformat,
    };

    if (paths.size() != resolvers.size() + 1) {
        error = "expected the five FFmpeg libraries and libavfilter";
        return nullptr;
    }

    std::shared_ptr<FfmpegLibrary> library(new FfmpegLibrary());
    for (U64 index = 0; index < resolvers.size(); ++index) {
        void* handle = Platform::OpenDynamicLibrary(paths[index],
                                                    Platform::DynamicLibraryVisibility::Local,
                                                    error,
                                                    Platform::DynamicLibrarySearch::LibraryDirectory);
        if (!handle) {
            return nullptr;
        }
        library->handles.push_back(handle);

        std::string missing;
        if (!resolvers[index](handle, library->table, missing)) {
            error = jst::fmt::format("missing symbol {} in {}", missing, paths[index]);
            return nullptr;
        }
    }

    const auto& api = library->table;
    const std::array<U32, 5> majors = {
        api.avutilVersion() >> kMajorShift,
        api.swresampleVersion() >> kMajorShift,
        api.swscaleVersion() >> kMajorShift,
        api.avcodecVersion() >> kMajorShift,
        api.avformatVersion() >> kMajorShift,
    };
    const auto release = std::find_if(kReleases.begin(), kReleases.end(), [&](const Release& candidate) {
        return majors == std::array<U32, 5>{candidate.avutil,
                                                 candidate.swresample,
                                                 candidate.swscale,
                                                 candidate.avcodec,
                                                 candidate.avformat};
    });
    if (release == kReleases.end()) {
        error = jst::fmt::format("library versions {} are not one FFmpeg release", jst::fmt::join(majors, "."));
        return nullptr;
    }

    std::string filterError;
    void* filters = Platform::OpenDynamicLibrary(paths.back(),
                                                 Platform::DynamicLibraryVisibility::Local,
                                                 filterError,
                                                 Platform::DynamicLibrarySearch::LibraryDirectory);
    if (filters) {
        FfmpegApi resolved = library->table;
        std::string missing;
        if (ResolveAvfilter(filters, resolved, missing) && resolved.avfilterVersion() >> kMajorShift == release->avfilter) {
            library->table = resolved;
            library->handles.push_back(filters);
        } else {
            Platform::CloseDynamicLibrary(filters);
        }
    }

    api.logSetLevel(FfmpegAbi::LogQuiet);
    const char* versionInfo = api.versionInfo();
    library->libraryVersion = versionInfo ? versionInfo : "";
    return library;
}

std::vector<std::vector<std::string>> FfmpegRuntime::Candidates() {
    std::vector<std::string> directories;
    std::string override;
    if (Platform::EnvironmentVariable(kDirectoryOverride, override) == Result::SUCCESS && !override.empty()) {
        std::error_code error;
        const auto absolute = std::filesystem::absolute(std::filesystem::path(override), error);
        directories.push_back(((error ? std::filesystem::path(override) : absolute) / "").string());
    } else {
#if defined(JST_OS_MAC)
        directories = {"", "/opt/homebrew/lib/", "/usr/local/lib/", "/opt/local/lib/"};
#else
        directories = {""};
#endif
    }

    std::vector<std::vector<std::string>> candidates;
    for (const auto& directory : directories) {
        for (const auto& release : kReleases) {
            candidates.push_back({
                directory + LibraryName("avutil", release.avutil),
                directory + LibraryName("swresample", release.swresample),
                directory + LibraryName("swscale", release.swscale),
                directory + LibraryName("avcodec", release.avcodec),
                directory + LibraryName("avformat", release.avformat),
                directory + LibraryName("avfilter", release.avfilter),
            });
        }
    }
    return candidates;
}

std::shared_ptr<FfmpegLibrary> FfmpegRuntime::Acquire() {
    auto& cache = Cache();
    std::lock_guard lock(cache.mutex);
    if (cache.attempted) {
        return cache.library;
    }
    cache.attempted = true;
    cache.status = {};

#if defined(JST_OS_BROWSER) || defined(JST_OS_IOS) || defined(JST_OS_ANDROID)
    cache.status.message = "FFmpeg is not supported on this platform.";
    return nullptr;
#else
    for (const auto& candidate : Candidates()) {
        std::string error;
        auto library = FfmpegLibrary::Open(candidate, error);
        if (!library) {
            cache.status.attempts.push_back(jst::fmt::format("{}: {}", candidate.front(), error));
            continue;
        }
        cache.library = std::move(library);
        cache.status.available = true;
        cache.status.version = cache.library->version();
        JST_DEBUG("[MODULE_VIDEO_DECODER] Loaded FFmpeg {} from '{}'.", cache.status.version, candidate.front());
        return cache.library;
    }

    cache.status.message = "FFmpeg 6 or newer was not found. Install the FFmpeg libraries from your package manager.";
    JST_DEBUG("[MODULE_VIDEO_DECODER] {}", cache.status.message);
    for (const auto& attempt : cache.status.attempts) {
        JST_DEBUG("[MODULE_VIDEO_DECODER] Tried {}", attempt);
    }
    return nullptr;
#endif
}

FfmpegRuntime::Status FfmpegRuntime::Availability() {
    Acquire();
    auto& cache = Cache();
    std::lock_guard lock(cache.mutex);
    return cache.status;
}

void FfmpegRuntime::Reset() {
    auto& cache = Cache();
    std::lock_guard lock(cache.mutex);
    cache.library.reset();
    cache.status = {};
    cache.attempted = false;
}

}  // namespace Jetstream::Modules
