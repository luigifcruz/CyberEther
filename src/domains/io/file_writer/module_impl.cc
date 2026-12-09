#include "module_impl.hh"

#include <algorithm>
#include <cmath>

#include "jetstream/platform.hh"
#include <jetstream/memory/attributes.hh>
#include <jetstream/memory/axis.hh>

namespace Jetstream::Modules {

namespace {

bool PathExists(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && !ec;
}

bool EntryExists(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::exists(std::filesystem::symlink_status(path, ec)) && !ec;
}

}  // namespace

Result FileWriterImpl::validate() {
    const auto& config = *candidate();

    if (!FileWriterFormat::Create(config.fileFormat)) {
        JST_ERROR("[MODULE_FILE_WRITER] Invalid file format '{}'.",
                  config.fileFormat);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result FileWriterImpl::define() {
    JST_CHECK(defineInterfaceInput("buffer"));

    JST_CHECK(defineReadout("active", [this]() -> std::any { return active.get(); }));
    JST_CHECK(defineReadout("bytesWritten", [this]() -> std::any { return bytesWritten.get(); }));
    JST_CHECK(defineReadout("dataBytes", [this]() -> std::any { return dataBytes.get(); }));
    JST_CHECK(defineReadout("throughput", [this]() -> std::any { return throughputMBs.get(); }));
    JST_CHECK(defineReadout("sampleRate", [this]() -> std::any { return sampleRate.get(); }));
    JST_CHECK(defineReadout("sampleSize", [this]() -> std::any { return sampleSize.get(); }));

    return Result::SUCCESS;
}

Result FileWriterImpl::create() {
    bytesWritten.publish(0);
    throughputMBs.publish(0.0f);
    dataBytes.publish(0);
    active.publish(false);
    publishSignalShape();
    filePath.clear();
    format = FileWriterFormat::Create(fileFormat);
    bytesSinceLastMeasurement = 0;
    lastMeasurementTime = std::chrono::steady_clock::now();

    if (!filepath.empty()) {
        filePath = format->resolve(Platform::PathFromUtf8(filepath));

        std::error_code ec;
        if (std::filesystem::exists(filePath, ec) && !ec) {
            bytesWritten.publish(std::filesystem::file_size(filePath, ec));
            if (ec) {
                bytesWritten.publish(0);
            }
        }
    }

    if (!recording) {
        return Result::SUCCESS;
    }

    return openRecording();
}

Result FileWriterImpl::openRecording() {
    if (filepath.empty()) {
        JST_WARN("[MODULE_FILE_WRITER] File path is empty.");
        return Result::INCOMPLETE;
    }

    const std::string dataPath = Platform::PathToUtf8(filePath);

    auto parentPath = filePath.parent_path();
    if (!parentPath.empty() && !PathExists(parentPath)) {
        JST_WARN("[MODULE_FILE_WRITER] Parent directory for '{}' does not exist.", dataPath);
        return Result::INCOMPLETE;
    }

    const auto companions = format->companions();
    const bool companionExists = std::any_of(companions.begin(), companions.end(), [](const auto& path) {
        return PathExists(path);
    });
    if ((PathExists(filePath) || companionExists) && !overwrite) {
        JST_ERROR("[MODULE_FILE_WRITER] File '{}' already exists.", dataPath);
        return Result::ERROR;
    }

    JST_CHECK(format->check(inputs().at("buffer").tensor));

    const bool existed = EntryExists(filePath);
    dataFile.open(filePath, std::ios::out | std::ios::binary);
    if (!dataFile.is_open()) {
        JST_ERROR("[MODULE_FILE_WRITER] Failed to open '{}' for writing.", dataPath);
        return Result::ERROR;
    }

    bytesWritten.publish(0);

    if (const auto result = format->start(dataFile, inputs().at("buffer").tensor);
        result != Result::SUCCESS) {
        dataFile.close();
        if (!existed) {
            std::error_code ec;
            std::filesystem::remove(filePath, ec);
        }
        return result;
    }

    dataBytes.publish(0);
    publishSignalShape();
    active.publish(true);

    JST_INFO("[MODULE_FILE_WRITER] Opened '{}' for writing.", dataPath);

    return Result::SUCCESS;
}

Result FileWriterImpl::destroy() {
    closeRecording();

    return Result::SUCCESS;
}

Result FileWriterImpl::reconfigure() {
    const auto& config = *candidate();

    if (config.filepath != filepath ||
        config.fileFormat != fileFormat ||
        config.overwrite != overwrite) {
        return Result::RECREATE;
    }

    if (config.recording == recording) {
        return Result::SUCCESS;
    }

    if (!config.recording) {
        recording = false;
        closeRecording();
        return Result::SUCCESS;
    }

    const auto parentPath = filePath.parent_path();
    if (filepath.empty() || (!parentPath.empty() && !PathExists(parentPath))) {
        return Result::RECREATE;
    }

    format = FileWriterFormat::Create(fileFormat);
    filePath = format->resolve(Platform::PathFromUtf8(filepath));
    bytesSinceLastMeasurement = 0;
    lastMeasurementTime = std::chrono::steady_clock::now();
    JST_CHECK(openRecording());

    recording = true;

    return Result::SUCCESS;
}

void FileWriterImpl::closeRecording() {
    if (dataFile.is_open()) {
        format->finish(dataFile, bytesWritten.get());
        dataFile.close();
        JST_INFO("[MODULE_FILE_WRITER] Closed '{}' ({} bytes written).",
                 Platform::PathToUtf8(filePath), bytesWritten.get());

        std::error_code ec;
        const U64 size = std::filesystem::file_size(filePath, ec);
        if (!ec) {
            bytesWritten.publish(size);
        }
    }

    active.publish(false);
    throughputMBs.publish(0.0f);
    bytesSinceLastMeasurement = 0;
}

void FileWriterImpl::publishSignalShape() {
    F32 rate = 0.0f;
    U64 frameBytes = 0;
    if (inputs().contains("buffer")) {
        const auto& input = inputs().at("buffer").tensor;
        if (input.validShape() && input.size() > 0) {
            U64 instants = input.size();
            SignalAxes axes;
            if (input.hasAttribute(std::string(SampleAxisAttribute)) &&
                ResolveSignalAxes(input, axes) == Result::SUCCESS && axes.sample) {
                instants = input.shape(*axes.sample) * (axes.batch ? input.shape(*axes.batch) : 1);
            }
            frameBytes = instants > 0 ? input.sizeBytes() / instants : 0;
            const auto value = FileWriterFormat::NumericAttribute(input, "sampleRate");
            if (value && std::isfinite(*value) && *value > 0.0) {
                rate = static_cast<F32>(*value);
            }
        }
    }
    sampleRate.publish(rate);
    sampleSize.publish(frameBytes);
}

void FileWriterImpl::updateThroughput(const U64 deltaBytes) {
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
