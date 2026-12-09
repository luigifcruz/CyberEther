#include "module_impl.hh"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "jetstream/memory/axis.hh"
#include "jetstream/platform.hh"
#include "jetstream/scheduler_context.hh"
#include "jetstream/tools/numeric.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kStreamPollMilliseconds = 200;

}  // namespace

Result FileReaderImpl::validate() {
    const auto& config = *candidate();
    validatedDataType = DataType::None;
    validatedOutputSizeBytes = 0;

    const auto format = FileReaderFormat::Create(config.fileFormat, config.filepath);
    if (!format) {
        JST_ERROR("[MODULE_FILE_READER] Invalid file format '{}'.", config.fileFormat);
        return Result::ERROR;
    }

    const DataType dataType = NameToDataType(config.dataType);
    switch (dataType) {
        case DataType::CF64:
        case DataType::F64:
        case DataType::CF32:
        case DataType::F32:
        case DataType::CI8:
        case DataType::I8:
        case DataType::CU8:
        case DataType::U8:
        case DataType::CI16:
        case DataType::I16:
        case DataType::CU16:
        case DataType::U16:
            break;
        default:
            JST_ERROR("[MODULE_FILE_READER] Invalid data type '{}'.", config.dataType);
            return Result::ERROR;
    }

    if (config.batchSize == 0) {
        JST_ERROR("[MODULE_FILE_READER] Batch size cannot be zero.");
        return Result::ERROR;
    }

    if (!std::isfinite(config.startPosition) || config.startPosition < 0.0f || config.startPosition > 1.0f) {
        JST_ERROR("[MODULE_FILE_READER] Start position ({}) must be between 0 and 1.", config.startPosition);
        return Result::ERROR;
    }

    if (!std::isfinite(config.endPosition) || config.endPosition < 0.0f || config.endPosition > 1.0f) {
        JST_ERROR("[MODULE_FILE_READER] End position ({}) must be between 0 and 1.", config.endPosition);
        return Result::ERROR;
    }

    if (config.startPosition >= config.endPosition) {
        JST_ERROR("[MODULE_FILE_READER] Start position ({}) must be less than end position ({}).",
                  config.startPosition, config.endPosition);
        return Result::ERROR;
    }

    const DataType sizingType = format->describesSamples() ? DataType::CF64 : dataType;
    U64 outputSizeBytes = 0;
    if (!detail::CheckedMultiply(config.batchSize,
                                 static_cast<U64>(DataTypeSize(sizingType)),
                                 outputSizeBytes)) {
        JST_ERROR("[MODULE_FILE_READER] Output byte size exceeds the supported "
                  "range.");
        return Result::ERROR;
    }

    validatedDataType = dataType;
    validatedOutputSizeBytes = outputSizeBytes;

    return Result::SUCCESS;
}

Result FileReaderImpl::define() {
    JST_CHECK(defineInterfaceOutput("signal"));

    JST_CHECK(defineReadout("loaded", [this]() -> std::any { return loaded.load(); }));
    JST_CHECK(defineReadout("streaming", [this]() -> std::any { return streaming.load(); }));
    JST_CHECK(defineReadout("seekApplied", [this]() -> std::any { return seekApplied.get(); }));
    JST_CHECK(defineReadout("currentPosition", [this]() -> std::any { return currentPosition.get(); }));
    JST_CHECK(defineReadout("fileSize", [this]() -> std::any { return fileSize.get(); }));
    JST_CHECK(defineReadout("sampleRate", [this]() -> std::any { return sampleRate.get(); }));
    JST_CHECK(defineReadout("sampleSize", [this]() -> std::any { return sampleSize.get(); }));
    JST_CHECK(defineReadout("throughput", [this]() -> std::any { return throughputMBs.get(); }));

    return Result::SUCCESS;
}

Result FileReaderImpl::create() {
    livePlaying = playing;
    loaded = false;
    pendingSeekPosition.store(-1.0f, std::memory_order_relaxed);
    seekPreviewPending = false;
    seekAlignedEnd = false;
    displayedStartByte = 0;
    displayedEndByte = 0;
    hasDisplayedFrame = false;
    recording = {};
    recording.dataPath = Platform::PathFromUtf8(filepath);
    recording.dataType = validatedDataType;
    publishedFrequency.reset();

    const auto format = FileReaderFormat::Create(fileFormat, filepath);
    Result formatLoaded = Result::SUCCESS;
    if (!filepath.empty()) {
        auto header = recording;
        formatLoaded = format->load(filepath, header);
        if (formatLoaded == Result::SUCCESS) {
            recording = std::move(header);
        }
    }

    JST_CHECK(buffer.create(device(), recording.dataType, {batchSize}));
    JST_CHECK(SetSignalAxes(buffer, {
        .sample = Index{0},
    }));

    outputs()["signal"].produced(name(), "signal", buffer);
    fileSize.publish(0);
    currentPosition.publish(0);
    sampleRate.publish(0.0f);
    sampleSize.publish(buffer.elementSize());
    throughputMBs.publish(0.0f);
    bytesSinceLastMeasurement = 0;
    lastMeasurementTime = std::chrono::steady_clock::now();

    if (filepath.empty()) {
        JST_ERROR("[MODULE_FILE_READER] File path is empty.");
        return Result::INCOMPLETE;
    }

    if (formatLoaded != Result::SUCCESS) {
        return Result::INCOMPLETE;
    }

    if (recording.sampleRate) {
        sampleRate.publish(static_cast<F32>(*recording.sampleRate));
        JST_CHECK(buffer.setAttribute("sampleRate", static_cast<F32>(*recording.sampleRate)));
    }
    JST_CHECK(publishCapture(0));

    filePath = recording.dataPath;
    const std::string dataPath = Platform::PathToUtf8(filePath);

    std::error_code ec;
    const auto status = std::filesystem::status(filePath, ec);
    if (!std::filesystem::exists(status)) {
        JST_ERROR("[MODULE_FILE_READER] File '{}' does not exist.", dataPath);
        return Result::INCOMPLETE;
    }

    if (std::filesystem::is_directory(status)) {
        JST_ERROR("[MODULE_FILE_READER] Path '{}' is a directory.", dataPath);
        return Result::INCOMPLETE;
    }

    if (!std::filesystem::is_regular_file(status)) {
        if (recording.headerBytes > 0 || recording.trailingBytes > 0) {
            JST_ERROR("[MODULE_FILE_READER] Header and trailing bytes are not supported when '{}' "
                      "is a stream.", dataPath);
            return Result::INCOMPLETE;
        }
        return createStream();
    }

    const U64 inputFileSize = std::filesystem::file_size(filePath, ec);
    if (ec) {
        JST_ERROR("[MODULE_FILE_READER] Failed to get file size for '{}'.", dataPath);
        return Result::INCOMPLETE;
    }
    if (inputFileSize < recording.headerBytes ||
        inputFileSize - recording.headerBytes < recording.trailingBytes) {
        JST_ERROR("[MODULE_FILE_READER] File '{}' is shorter than its {} header and {} trailing "
                  "bytes.", dataPath, recording.headerBytes, recording.trailingBytes);
        return Result::INCOMPLETE;
    }
    fileSize.publish(inputFileSize - recording.headerBytes - recording.trailingBytes);

    dataFile.open(filePath, std::ios::in | std::ios::binary);
    if (!dataFile.is_open()) {
        JST_ERROR("[MODULE_FILE_READER] Failed to open '{}' for reading.", dataPath);
        return Result::INCOMPLETE;
    }
    const U64 initialOffset = playbackByteBounds(fileSize.get()).first;
    JST_CHECK(seekToOffset(initialOffset));
    JST_CHECK(publishCapture(initialOffset / buffer.elementSize()));
    loaded = true;

    JST_INFO("[MODULE_FILE_READER] Opened '{}' ({} bytes).", dataPath, fileSize.get());

    return Result::SUCCESS;
}

Result FileReaderImpl::createStream() {
    std::string error;
    const std::string dataPath = Platform::PathToUtf8(filePath);
    if (stream.open(dataPath, error) != Result::SUCCESS) {
        JST_ERROR("[MODULE_FILE_READER] Failed to open '{}' for reading ({}).", dataPath, error);
        return Result::INCOMPLETE;
    }

    streamFilled = 0;
    streamTotal = 0;
    streaming = true;
    loaded = true;
    starved = false;
    ended = false;
    errored = false;
    receiving = true;
    streamThread.start([this]() { streamLoop(); });

    JST_INFO("[MODULE_FILE_READER] Opened stream '{}'.", dataPath);

    return Result::SUCCESS;
}

Result FileReaderImpl::readStream() {
    if (errored) {
        return Result::ERROR;
    }

    if (ended) {
        return Result::YIELD;
    }

    auto* data = static_cast<U8*>(buffer.data());
    const U64 size = buffer.sizeBytes();

    while (streamFilled < size) {
        U64 received = 0;
        const Result result = stream.read(data + streamFilled, size - streamFilled, received);

        if (result == Result::SUCCESS) {
            streamFilled += received;
            streamTotal += received;
            continue;
        }

        if (result == Result::TIMEOUT) {
            {
                std::lock_guard lock(streamMutex);
                starved = true;
            }
            streamCondition.notify_one();
            return Result::YIELD;
        }

        if (result == Result::INCOMPLETE) {
            ended = true;
            JST_INFO("[MODULE_FILE_READER] Reached the end of stream '{}'.", Platform::PathToUtf8(filePath));
            if (streamFilled == 0) {
                return Result::YIELD;
            }
            std::memset(data + streamFilled, 0, size - streamFilled);
            break;
        }

        JST_ERROR("[MODULE_FILE_READER] Failed to read from stream '{}'.", Platform::PathToUtf8(filePath));
        errored = true;
        return Result::ERROR;
    }

    JST_CHECK(publishCapture((streamTotal - streamFilled) / buffer.elementSize()));
    currentPosition.publish(streamTotal);
    updateThroughput(streamFilled);
    streamFilled = 0;

    return Result::SUCCESS;
}

void FileReaderImpl::streamLoop() {
    while (receiving) {
        {
            std::unique_lock lock(streamMutex);
            streamCondition.wait(lock, [this]() { return starved || !receiving; });
        }

        if (!receiving) {
            return;
        }

        if (stream.wait(kStreamPollMilliseconds) == Result::TIMEOUT) {
            continue;
        }

        starved = false;
        Scheduler::Context::NotifyPendingCompute();
    }
}

Result FileReaderImpl::destroy() {
    {
        std::lock_guard lock(streamMutex);
        receiving = false;
    }
    streamCondition.notify_all();
    if (streamThread.joinable()) {
        streamThread.join();
    }
    stream.close();
    streaming = false;
    loaded = false;
    pendingSeekPosition.store(-1.0f, std::memory_order_relaxed);
    seekPreviewPending = false;
    seekAlignedEnd = false;
    displayedStartByte = 0;
    displayedEndByte = 0;
    hasDisplayedFrame = false;

    if (dataFile.is_open()) {
        dataFile.close();
    }

    throughputMBs.publish(0.0f);
    bytesSinceLastMeasurement = 0;

    return Result::SUCCESS;
}

Result FileReaderImpl::reconfigure() {
    const auto& config = *candidate();

    if (config.filepath == filepath &&
        config.fileFormat == fileFormat &&
        config.dataType == dataType &&
        config.batchSize == batchSize) {
        const bool boundsChanged = config.startPosition != startPosition ||
                                   config.endPosition != endPosition;

        loop = config.loop;
        playing = config.playing;
        livePlaying = playing;
        startPosition = config.startPosition;
        endPosition = config.endPosition;

        if (!streaming && dataFile.is_open() && boundsChanged) {
            const U64 totalSize = fileSize.get();
            const auto [startByte, endByte] = playbackByteBounds(totalSize);
            const U64 currentOffset = currentPosition.get();
            const bool cursorOutside = currentOffset < startByte || currentOffset > endByte;
            if (cursorOutside) {
                const U64 clampedOffset = std::clamp(currentOffset, startByte, endByte);
                JST_CHECK(seekToOffset(clampedOffset));
            }
            const bool displayedOutside = hasDisplayedFrame &&
                                          (displayedStartByte < startByte || displayedEndByte > endByte);
            if (cursorOutside || currentOffset >= endByte || displayedOutside) {
                seekPreviewPending = true;
            }
        }

        return Result::SUCCESS;
    }

    return Result::RECREATE;
}

Result FileReaderImpl::seek(const F32 normalized) {
    if (!std::isfinite(normalized) || normalized < 0.0f || normalized > 1.0f) {
        JST_ERROR("[MODULE_FILE_READER] Seek position ({}) must be between 0 and 1.", normalized);
        return Result::ERROR;
    }

    if (streaming) {
        JST_ERROR("[MODULE_FILE_READER] Seeking is not supported for streams.");
        return Result::ERROR;
    }

    if (!loaded) {
        JST_ERROR("[MODULE_FILE_READER] Cannot seek before a file is loaded.");
        return Result::ERROR;
    }

    pendingSeekPosition.store(normalized, std::memory_order_release);

    return Result::SUCCESS;
}

std::pair<U64, U64> FileReaderImpl::playbackByteBounds(const U64 totalSize) const {
    const U64 sampleSize = buffer.elementSize();
    if (totalSize == 0 || sampleSize == 0) {
        return {0, 0};
    }

    const U64 totalSamples = totalSize / sampleSize;
    if (totalSamples == 0) {
        return {0, totalSize};
    }

    const F32 clampedStart = std::clamp(startPosition, 0.0f, 1.0f);
    const F32 clampedEnd = std::clamp(endPosition, 0.0f, 1.0f);

    U64 startSample = clampedStart <= 0.0f
                          ? 0
                          : static_cast<U64>(std::floor(static_cast<F64>(clampedStart) *
                                                        static_cast<F64>(totalSamples)));
    U64 endSample = clampedEnd >= 1.0f
                        ? totalSamples
                        : static_cast<U64>(std::ceil(static_cast<F64>(clampedEnd) *
                                                     static_cast<F64>(totalSamples)));

    startSample = std::min(startSample, totalSamples - 1);
    endSample = std::clamp(endSample, startSample + 1, totalSamples);

    const U64 startByte = startSample * sampleSize;
    const U64 endByte = endSample == totalSamples ? totalSize : endSample * sampleSize;
    return {startByte, endByte};
}

U64 FileReaderImpl::positionToByteOffset(const F32 normalized, const U64 totalSize) const {
    const auto [startByte, endByte] = playbackByteBounds(totalSize);
    const U64 sampleSize = buffer.elementSize();
    if (totalSize == 0 || sampleSize == 0) {
        return 0;
    }

    const U64 totalSamples = totalSize / sampleSize;
    const F32 clamped = std::clamp(normalized, 0.0f, 1.0f);
    const U64 targetSample = static_cast<U64>(std::floor(static_cast<F64>(clamped) *
                                                         static_cast<F64>(totalSamples)));
    const U64 targetByte = targetSample * sampleSize;
    return std::clamp(targetByte, startByte, endByte);
}

Result FileReaderImpl::seekToOffset(const U64 offset, const bool publish) {
    if (dataFile.is_open()) {
        dataFile.clear();
        dataFile.seekg(static_cast<std::streamoff>(recording.headerBytes + offset), std::ios::beg);
        if (dataFile.fail()) {
            JST_ERROR("[MODULE_FILE_READER] Failed to seek to byte offset {}.", offset);
            return Result::ERROR;
        }
    }
    if (publish) {
        currentPosition.publish(offset);
    }

    return Result::SUCCESS;
}

Result FileReaderImpl::previewInWindow(const U64 startByte,
                                       const U64 endByte,
                                       const U64 cursorOffset) {
    const U64 elementBytes = buffer.elementSize();
    const U64 alignedEndByte = elementBytes > 0 ? (endByte / elementBytes) * elementBytes : endByte;
    const U64 previewOffset = (cursorOffset >= alignedEndByte && elementBytes > 0 &&
                               alignedEndByte >= startByte + elementBytes)
                                  ? (alignedEndByte - elementBytes)
                                  : std::min(cursorOffset, alignedEndByte);
    const U64 remainingBytes = alignedEndByte > previewOffset ? (alignedEndByte - previewOffset) : 0;
    if (remainingBytes > 0) {
        const U64 actualBytesToRead = std::min(buffer.sizeBytes(), remainingBytes);
        JST_CHECK(publishCapture(elementBytes > 0 ? previewOffset / elementBytes : 0));
        JST_CHECK(seekToOffset(previewOffset, false));
        dataFile.read(reinterpret_cast<char*>(buffer.data()),
                      static_cast<std::streamsize>(actualBytesToRead));
        const U64 actualBytesRead = static_cast<U64>(dataFile.gcount());
        if (actualBytesRead < buffer.sizeBytes()) {
            std::memset(static_cast<U8*>(buffer.data()) + actualBytesRead,
                        0,
                        buffer.sizeBytes() - actualBytesRead);
        }
        displayedStartByte = previewOffset;
        displayedEndByte = previewOffset + actualBytesRead;
        hasDisplayedFrame = actualBytesRead > 0;
        JST_CHECK(seekToOffset(cursorOffset, false));
    }

    return Result::SUCCESS;
}

Result FileReaderImpl::publishCapture(const U64 sampleIndex) {
    if (recording.captures.empty()) {
        return Result::SUCCESS;
    }

    F64 frequency = 0.0;
    for (const auto& capture : recording.captures) {
        if (capture.sampleStart > sampleIndex) {
            break;
        }
        frequency = capture.frequency.value_or(0.0);
    }

    if (publishedFrequency == frequency) {
        return Result::SUCCESS;
    }

    JST_CHECK(buffer.setAttribute("frequency", static_cast<F32>(frequency)));
    publishedFrequency = frequency;

    return Result::SUCCESS;
}

void FileReaderImpl::updateThroughput(const U64 deltaBytes) {
    constexpr double kMeasurementPeriodSeconds = 0.10;
    constexpr double kEmaAlpha = 0.3;

    bytesSinceLastMeasurement += deltaBytes;

    const auto now = std::chrono::steady_clock::now();
    const double elapsedSeconds = std::chrono::duration<double>(now - lastMeasurementTime).count();
    if (elapsedSeconds < kMeasurementPeriodSeconds) {
        return;
    }

    const double instantThroughput = static_cast<double>(bytesSinceLastMeasurement) /
                                     1e6 /
                                     elapsedSeconds;
    const double smoothedThroughput = kEmaAlpha * instantThroughput +
                                      (1.0 - kEmaAlpha) * throughputMBs.get();
    throughputMBs.publish(static_cast<F32>(smoothedThroughput));

    bytesSinceLastMeasurement = 0;
    lastMeasurementTime = now;
}

}  // namespace Jetstream::Modules
