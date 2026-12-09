#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct FileWriterImplNativeCpu : public FileWriterImpl,
                                 public NativeCpuRuntimeContext,
                                 public Scheduler::Context {
 public:
    Result validate() final;

    Result computeSubmit() override;
};

Result FileWriterImplNativeCpu::validate() {
    JST_CHECK(FileWriterImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const auto& input = inputs().at("buffer").tensor;
    if (!input.validShape() || input.size() == 0) {
        return Result::SUCCESS;
    }

    if (input.dtype() != DataType::CF32 &&
        input.dtype() != DataType::F32 &&
        input.dtype() != DataType::CI8 &&
        input.dtype() != DataType::I16 &&
        input.dtype() != DataType::CI16 &&
        input.dtype() != DataType::I8 &&
        input.dtype() != DataType::CU8 &&
        input.dtype() != DataType::U8 &&
        input.dtype() != DataType::CU16 &&
        input.dtype() != DataType::U16) {
        JST_ERROR("[MODULE_FILE_WRITER_NATIVE_CPU] Unsupported input data type.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result FileWriterImplNativeCpu::computeSubmit() {
    if (!dataFile.is_open() || !recording) {
        return Result::SUCCESS;
    }

    publishSignalShape();

    const auto& input = inputs().at("buffer").tensor;
    const U64 bytesToWrite = input.sizeBytes();

    JST_CHECK(format->track(input, bytesWritten.get() / input.elementSize()));

    const std::streampos previousPosition = dataFile.tellp();
    if (previousPosition == std::streampos(-1)) {
        JST_ERROR("[MODULE_FILE_WRITER_NATIVE_CPU] Failed to query '{}' write position.", filepath);
        return Result::ERROR;
    }

    dataFile.write(reinterpret_cast<const char*>(input.data()), bytesToWrite);
    if (!dataFile.good()) {
        JST_ERROR("[MODULE_FILE_WRITER_NATIVE_CPU] Failed writing to '{}'.", filepath);
        return Result::ERROR;
    }

    dataFile.flush();
    if (!dataFile.good()) {
        JST_ERROR("[MODULE_FILE_WRITER_NATIVE_CPU] Failed flushing '{}'.", filepath);
        return Result::ERROR;
    }

    const std::streampos currentPosition = dataFile.tellp();
    if (currentPosition == std::streampos(-1)) {
        JST_ERROR("[MODULE_FILE_WRITER_NATIVE_CPU] Failed to query '{}' write position.", filepath);
        return Result::ERROR;
    }

    const std::streamoff committedBytes = currentPosition - previousPosition;
    if (committedBytes < 0) {
        JST_ERROR("[MODULE_FILE_WRITER_NATIVE_CPU] Invalid committed byte count for '{}'.", filepath);
        return Result::ERROR;
    }

    const U64 actualBytesWritten = static_cast<U64>(committedBytes);
    bytesWritten.publish(bytesWritten.get() + actualBytesWritten);
    dataBytes.publish(dataBytes.get() + actualBytesWritten);
    if (actualBytesWritten > 0) {
        updateThroughput(actualBytesWritten);
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(FileWriterImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
