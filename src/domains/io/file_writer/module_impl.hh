#ifndef JETSTREAM_DOMAINS_IO_FILE_WRITER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_IO_FILE_WRITER_MODULE_IMPL_HH

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>

#include <jetstream/domains/io/file_writer/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

#include "formats/format.hh"

namespace Jetstream::Modules {

struct FileWriterImpl : public Module::Impl, public DynamicConfig<FileWriter> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;
    Result reconfigure() override;

    U64 getBytesWritten() const;
    F32 getThroughput() const;
    U64 getDataBytes() const;
    bool isActive() const;
    F32 getSampleRate() const;
    U64 getSampleSize() const;

 protected:
    void updateThroughput(const U64 deltaBytes);
    Result openRecording();
    void closeRecording();
    void publishSignalShape();

    std::unique_ptr<FileWriterFormat> format;

    std::ofstream dataFile;
    std::filesystem::path filePath;
    U64 bytesSinceLastMeasurement = 0;
    std::chrono::steady_clock::time_point lastMeasurementTime{};
    Tools::Snapshot<U64> bytesWritten{0};
    Tools::Snapshot<F32> throughputMBs{0.0f};
    Tools::Snapshot<U64> dataBytes{0};
    Tools::Snapshot<bool> active{false};
    Tools::Snapshot<F32> sampleRate{0.0f};
    Tools::Snapshot<U64> sampleSize{0};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_IO_FILE_WRITER_MODULE_IMPL_HH
