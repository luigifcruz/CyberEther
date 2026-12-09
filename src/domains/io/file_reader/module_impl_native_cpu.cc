#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

#include <jetstream/memory/macros.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct FileReaderImplNativeCpu : public FileReaderImpl,
                                 public NativeCpuRuntimeContext,
                                 public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;
    Result hasPendingCompute() override;
};

Result FileReaderImplNativeCpu::validate() {
    JST_CHECK(FileReaderImpl::validate());

    U64 alignedOutputSize = 0;
    if (!detail::CheckedPageAlignedSize(validatedOutputSizeBytes,
                                        alignedOutputSize) ||
        alignedOutputSize > std::numeric_limits<std::size_t>::max()) {
        JST_ERROR("[MODULE_FILE_READER_NATIVE_CPU] Output allocation size is "
                  "too large.");
        return Result::ERROR;
    }

    if (!std::in_range<std::streamsize>(validatedOutputSizeBytes)) {
        JST_ERROR("[MODULE_FILE_READER_NATIVE_CPU] Output size exceeds the "
                  "supported file read range.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result FileReaderImplNativeCpu::create() {
    JST_CHECK(FileReaderImpl::create());

    return Result::SUCCESS;
}

Result FileReaderImplNativeCpu::hasPendingCompute() {
    if (!streaming) {
        return Result::SUCCESS;
    }

    if (!livePlaying) {
        return streamFilled == 0 ? Result::SUCCESS : Result::TIMEOUT;
    }

    if (errored) {
        return Result::ERROR;
    }

    if (ended || starved) {
        return Result::TIMEOUT;
    }

    return Result::SUCCESS;
}

Result FileReaderImplNativeCpu::computeSubmit() {
    bool explicitSeek = false;
    const F32 requestedSeek = pendingSeekPosition.exchange(-1.0f, std::memory_order_acq_rel);
    if (!streaming && dataFile.is_open() && requestedSeek >= 0.0f) {
        const U64 targetOffset = positionToByteOffset(requestedSeek, fileSize.get());
        JST_CHECK(seekToOffset(targetOffset));
        seekApplied.publish(seekApplied.get() + 1);
        explicitSeek = true;
        seekAlignedEnd = true;
        seekPreviewPending = true;
    }

    if (!livePlaying) {
        if (!streaming && dataFile.is_open() && seekPreviewPending.exchange(false)) {
            const U64 totalSize = fileSize.get();
            const auto [startByte, endByte] = playbackByteBounds(totalSize);
            const U64 cursorOffset = std::clamp(currentPosition.get(), startByte, endByte);
            JST_CHECK(previewInWindow(startByte, endByte, cursorOffset));
        }

        return (streaming && streamFilled != 0) ? Result::YIELD : Result::SUCCESS;
    }

    if (streaming) {
        return readStream();
    }

    if (!dataFile.is_open()) {
        return Result::SUCCESS;
    }

    const U64 bytesToRead = buffer.sizeBytes();
    const U64 totalSize = fileSize.get();
    const auto [startByte, endByte] = playbackByteBounds(totalSize);
    const bool trimmed = startByte > 0 || endByte < totalSize;
    const U64 sampleSize = buffer.elementSize();
    const U64 effectiveEndByte = (trimmed || explicitSeek || seekAlignedEnd) && sampleSize > 0
                                     ? (endByte / sampleSize) * sampleSize
                                     : endByte;
    U64 currentOffset = currentPosition.get();

    if (currentOffset < startByte || currentOffset > effectiveEndByte) {
        currentOffset = startByte;
        JST_CHECK(seekToOffset(currentOffset));
    }

    U64 remainingBytes = effectiveEndByte - currentOffset;
    if (remainingBytes == 0) {
        if (loop) {
            seekPreviewPending = false;
            currentOffset = startByte;
            JST_CHECK(seekToOffset(currentOffset));
            remainingBytes = effectiveEndByte - startByte;
            if (remainingBytes == 0) {
                return Result::SUCCESS;
            }
        } else {
            if (seekPreviewPending.exchange(false)) {
                JST_CHECK(previewInWindow(startByte, effectiveEndByte, currentOffset));
            }
            return Result::SUCCESS;
        }
    }

    seekPreviewPending = false;

    const U64 actualBytesToRead = std::min(bytesToRead, remainingBytes);
    JST_CHECK(publishCapture(currentOffset / sampleSize));

    dataFile.read(reinterpret_cast<char*>(buffer.data()),
                  static_cast<std::streamsize>(actualBytesToRead));
    const U64 actualBytesRead = static_cast<U64>(dataFile.gcount());
    if ((trimmed || explicitSeek) && actualBytesRead < bytesToRead) {
        std::memset(static_cast<U8*>(buffer.data()) + actualBytesRead,
                    0,
                    bytesToRead - actualBytesRead);
    }
    displayedStartByte = currentOffset;
    displayedEndByte = currentOffset + actualBytesRead;
    hasDisplayedFrame = actualBytesRead > 0;
    currentOffset += actualBytesRead;
    currentPosition.publish(currentOffset);

    if (actualBytesRead > 0) {
        updateThroughput(actualBytesRead);
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(FileReaderImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
