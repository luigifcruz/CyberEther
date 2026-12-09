#ifndef JETSTREAM_DOMAINS_IO_VIDEO_DECODER_TOOLS_SESSION_HH
#define JETSTREAM_DOMAINS_IO_VIDEO_DECODER_TOOLS_SESSION_HH

#include <atomic>
#include <condition_variable>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <jetstream/platform.hh>
#include <jetstream/tools/circular_buffer.hh>
#include <jetstream/types.hh>

#include "library.hh"

namespace Jetstream::Modules {

struct FfmpegPicture {
    F64 time = 0.0;
    std::vector<U8> pixels;
};

class FfmpegSession {
 public:
    struct Config {
        std::shared_ptr<FfmpegLibrary> library;
        std::string inputFormat;
        U64 width = 0;
        U64 height = 0;
        U64 audioSampleRate = 0;
        U64 byteCapacity = 0;
        U64 inputChunkBytes = 0;
        U64 bufferMs = 0;
        U64 pictureCapacity = 0;
        U64 audioCapacity = 0;
    };

    FfmpegSession();
    ~FfmpegSession();

    FfmpegSession(const FfmpegSession&) = delete;
    FfmpegSession& operator=(const FfmpegSession&) = delete;

    Result start(const Config& config);
    void stop();

    U64 freeBytes() const;
    Result push(const U8* data, U64 size);

    bool stalled() const;
    std::optional<F64> firstTime() const;
    std::optional<F64> nextPictureTime() const;
    std::optional<F64> nextAudioTime(U64 minimumSamples) const;
    F64 bufferedDuration() const;

    bool takePicture(F64 until, FfmpegPicture& picture, U64& skipped);
    U64 takeAudio(F64 until, F32* samples, U64 capacity, U64& dropped);

    U64 pictureCount() const;
    std::string videoDescription() const;
    std::pair<U64, U64> displaySize() const;
    std::string audioDescription() const;
    std::string error() const;

 private:
    struct Decoder;
    struct Converter;

    std::optional<F64> earliestTime() const;
    void run();
    void decode();
    bool openDecoder(FfmpegAbi::FormatContext* format, int mediaType, int related, Decoder& decoder);
    void receive(Decoder& decoder, FfmpegAbi::Frame* frame, Converter& converter);
    void convertPicture(Decoder& decoder, FfmpegAbi::Frame& frame, Converter& converter);
    void convertAudio(Decoder& decoder, const FfmpegAbi::Frame& frame, Converter& converter);
    bool waitForRoom(const std::function<bool()>& hasRoom);
    void describe(std::string& target, std::string text);

    static int Read(void* opaque, uint8_t* buffer, int size);
    void publishSnapshot();

    Config config;
    Platform::WorkerThread worker;
    std::atomic<bool> stopping{false};
    std::atomic<bool> waiting{false};
    Tools::CircularBuffer<U8> bytes;

    mutable std::mutex mutex;
    std::condition_variable condition;
    std::deque<FfmpegPicture> pictures;
    std::deque<F32> audio;
    F64 audioTime = 0.0;
    F64 lastTime = 0.0;
    std::atomic<U64> queuedBytes{0};
    std::atomic<F64> firstSnapshot{std::numeric_limits<F64>::quiet_NaN()};
    std::atomic<F64> pictureSnapshot{std::numeric_limits<F64>::quiet_NaN()};
    std::atomic<F64> audioTimeSnapshot{0.0};
    std::atomic<U64> audioSamplesSnapshot{0};
    std::atomic<F64> lastSnapshot{0.0};
    std::atomic<U64> stableSize{0};
    U64 candidateSize = 0;
    U64 candidatePictures = 0;
    U64 decodedPictures = 0;
    std::string video = "None";
    std::string sound = "None";
    std::string lastError;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_IO_VIDEO_DECODER_TOOLS_SESSION_HH
