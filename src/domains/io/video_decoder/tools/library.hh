#ifndef JETSTREAM_DOMAINS_IO_VIDEO_DECODER_TOOLS_LIBRARY_HH
#define JETSTREAM_DOMAINS_IO_VIDEO_DECODER_TOOLS_LIBRARY_HH

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "jetstream/types.hh"

namespace Jetstream::Modules::FfmpegAbi {

constexpr int MediaTypeVideo = 0;
constexpr int MediaTypeAudio = 1;
constexpr int PixelFormatRgb24 = 2;
constexpr int SampleFormatFloat = 3;
constexpr int ScaleBilinear = 2;
constexpr int ColorRangeJpeg = 2;
constexpr int TransferPq = 16;
constexpr int TransferHlg = 18;
constexpr int BufferSourceKeepReference = 8;
constexpr int LogQuiet = -8;
constexpr int ErrorAgain = -EAGAIN;
constexpr int ErrorEof = -static_cast<int>('E' | ('O' << 8) | ('F' << 16) | (' ' << 24));
constexpr int64_t NoTimestamp = std::numeric_limits<int64_t>::min();

struct Rational {
    int num;
    int den;
};

struct ChannelLayout {
    int order;
    int channels;
    uint64_t mask;
    void* opaque;
};

struct CodecParameters {
    int codecType;
    int codecId;
};

struct Stream {
    const void* avClass;
    int index;
    int id;
    CodecParameters* parameters;
    void* privateData;
    Rational timeBase;
    int64_t startTime;
    int64_t duration;
    int64_t frameCount;
    int disposition;
    int discard;
    Rational sampleAspectRatio;
    void* metadata;
    Rational averageFrameRate;
};

struct IoContext {
    const void* avClass;
    uint8_t* buffer;
};

struct InputFormat;

struct FormatContext {
    const void* avClass;
    const InputFormat* inputFormat;
    const void* outputFormat;
    void* privateData;
    IoContext* io;
    int contextFlags;
    unsigned int streamCount;
    Stream** streams;
};

struct Packet {
    void* buffer;
    int64_t pts;
    int64_t dts;
    uint8_t* data;
    int size;
    int streamIndex;
};

struct Frame {
    std::array<uint8_t*, 8> data;
    std::array<int, 8> linesize;
    uint8_t** extendedData;
    int width;
    int height;
    int sampleCount;
    int format;
    std::array<int, 4> reserved;
    int64_t pts;
};

struct Codec;
struct CodecContext;
struct Dictionary;
struct ScaleContext;
struct ResampleContext;
struct Filter;
struct FilterContext;
struct FilterGraph;

}  // namespace Jetstream::Modules::FfmpegAbi

namespace Jetstream::Modules {

struct FfmpegApi {
    const char* (*versionInfo)() = nullptr;
    unsigned (*avutilVersion)() = nullptr;
    void (*logSetLevel)(int) = nullptr;
    int (*errorString)(int, char*, std::size_t) = nullptr;
    void* (*malloc)(std::size_t) = nullptr;
    void (*free)(void*) = nullptr;
    FfmpegAbi::Frame* (*frameAlloc)() = nullptr;
    void (*frameFree)(FfmpegAbi::Frame**) = nullptr;
    void (*frameUnref)(FfmpegAbi::Frame*) = nullptr;
    int (*optionSetInt)(void*, const char*, int64_t, int) = nullptr;
    int (*optionGetInt)(void*, const char*, int, int64_t*) = nullptr;
    int (*optionGetRational)(void*, const char*, int, FfmpegAbi::Rational*) = nullptr;
    int (*optionGetChannelLayout)(void*, const char*, int, FfmpegAbi::ChannelLayout*) = nullptr;
    void (*channelLayoutDefault)(FfmpegAbi::ChannelLayout*, int) = nullptr;
    void (*channelLayoutUninit)(FfmpegAbi::ChannelLayout*) = nullptr;

    unsigned (*swresampleVersion)() = nullptr;
    int (*resampleAllocate)(FfmpegAbi::ResampleContext**,
                            const FfmpegAbi::ChannelLayout*,
                            int,
                            int,
                            const FfmpegAbi::ChannelLayout*,
                            int,
                            int,
                            int,
                            void*) = nullptr;
    int (*resampleInit)(FfmpegAbi::ResampleContext*) = nullptr;
    void (*resampleFree)(FfmpegAbi::ResampleContext**) = nullptr;
    int (*resampleConvert)(FfmpegAbi::ResampleContext*, uint8_t**, int, const uint8_t**, int) = nullptr;

    unsigned (*swscaleVersion)() = nullptr;
    FfmpegAbi::ScaleContext* (*scaleGetCachedContext)(FfmpegAbi::ScaleContext*,
                                                      int,
                                                      int,
                                                      int,
                                                      int,
                                                      int,
                                                      int,
                                                      int,
                                                      void*,
                                                      void*,
                                                      const double*) = nullptr;
    int (*scale)(FfmpegAbi::ScaleContext*,
                 const uint8_t* const*,
                 const int*,
                 int,
                 int,
                 uint8_t* const*,
                 const int*) = nullptr;
    void (*scaleFree)(FfmpegAbi::ScaleContext*) = nullptr;
    const int* (*scaleCoefficients)(int) = nullptr;
    int (*scaleSetColorspace)(FfmpegAbi::ScaleContext*, const int*, int, const int*, int, int, int, int) = nullptr;

    unsigned (*avcodecVersion)() = nullptr;
    const char* (*codecName)(int) = nullptr;
    const FfmpegAbi::Codec* (*findDecoder)(int) = nullptr;
    FfmpegAbi::CodecContext* (*codecAlloc)(const FfmpegAbi::Codec*) = nullptr;
    void (*codecFree)(FfmpegAbi::CodecContext**) = nullptr;
    int (*codecParameters)(FfmpegAbi::CodecContext*, const FfmpegAbi::CodecParameters*) = nullptr;
    int (*codecOpen)(FfmpegAbi::CodecContext*, const FfmpegAbi::Codec*, FfmpegAbi::Dictionary**) = nullptr;
    int (*sendPacket)(FfmpegAbi::CodecContext*, const FfmpegAbi::Packet*) = nullptr;
    int (*receiveFrame)(FfmpegAbi::CodecContext*, FfmpegAbi::Frame*) = nullptr;
    void (*codecFlush)(FfmpegAbi::CodecContext*) = nullptr;
    FfmpegAbi::Packet* (*packetAlloc)() = nullptr;
    void (*packetFree)(FfmpegAbi::Packet**) = nullptr;
    void (*packetUnref)(FfmpegAbi::Packet*) = nullptr;

    unsigned (*avformatVersion)() = nullptr;
    FfmpegAbi::FormatContext* (*formatAlloc)() = nullptr;
    int (*formatOpen)(FfmpegAbi::FormatContext**,
                      const char*,
                      const FfmpegAbi::InputFormat*,
                      FfmpegAbi::Dictionary**) = nullptr;
    int (*formatFindStreamInfo)(FfmpegAbi::FormatContext*, FfmpegAbi::Dictionary**) = nullptr;
    void (*formatClose)(FfmpegAbi::FormatContext**) = nullptr;
    int (*findBestStream)(FfmpegAbi::FormatContext*, int, int, int, const FfmpegAbi::Codec**, int) = nullptr;
    int (*readFrame)(FfmpegAbi::FormatContext*, FfmpegAbi::Packet*) = nullptr;
    const FfmpegAbi::InputFormat* (*findInputFormat)(const char*) = nullptr;
    FfmpegAbi::IoContext* (*ioAlloc)(uint8_t*,
                                     int,
                                     int,
                                     void*,
                                     int (*)(void*, uint8_t*, int),
                                     int (*)(void*, const uint8_t*, int),
                                     int64_t (*)(void*, int64_t, int)) = nullptr;
    void (*ioFree)(FfmpegAbi::IoContext**) = nullptr;

    unsigned (*avfilterVersion)() = nullptr;
    FfmpegAbi::FilterGraph* (*filterGraphAlloc)() = nullptr;
    void (*filterGraphFree)(FfmpegAbi::FilterGraph**) = nullptr;
    const FfmpegAbi::Filter* (*filterByName)(const char*) = nullptr;
    int (*filterCreate)(FfmpegAbi::FilterContext**,
                        const FfmpegAbi::Filter*,
                        const char*,
                        const char*,
                        void*,
                        FfmpegAbi::FilterGraph*) = nullptr;
    int (*filterLink)(FfmpegAbi::FilterContext*, unsigned, FfmpegAbi::FilterContext*, unsigned) = nullptr;
    int (*filterGraphConfig)(FfmpegAbi::FilterGraph*, void*) = nullptr;
    int (*bufferSourceAdd)(FfmpegAbi::FilterContext*, FfmpegAbi::Frame*, int) = nullptr;
    int (*bufferSinkGet)(FfmpegAbi::FilterContext*, FfmpegAbi::Frame*) = nullptr;
};

class JETSTREAM_API FfmpegLibrary {
 public:
    ~FfmpegLibrary();

    const FfmpegApi& api() const;
    const std::string& version() const;

    std::string errorString(int code) const;

    static std::shared_ptr<FfmpegLibrary> Open(const std::vector<std::string>& paths, std::string& error);

 private:
    FfmpegLibrary() = default;

    std::vector<void*> handles;
    std::string libraryVersion;
    FfmpegApi table;

    friend struct FfmpegRuntime;
};

struct JETSTREAM_API FfmpegRuntime {
    struct Status {
        bool available = false;
        std::string message;
        std::string version;
        std::vector<std::string> attempts;
    };

    static std::shared_ptr<FfmpegLibrary> Acquire();
    static Status Availability();

    static std::vector<std::vector<std::string>> Candidates();

    static void Reset();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_IO_VIDEO_DECODER_TOOLS_LIBRARY_HH
