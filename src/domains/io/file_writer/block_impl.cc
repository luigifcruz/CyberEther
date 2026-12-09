#include <jetstream/domains/io/file_writer/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/io/file_writer/module.hh>
#include "module_impl.hh"

namespace Jetstream::Blocks {

namespace {

std::string FormatBytes(const U64 bytes) {
    if (bytes < 1024) {
        return std::to_string(bytes) + " B";
    }
    if (bytes < 1024 * 1024) {
        return std::to_string(bytes / 1024) + " KiB";
    }
    if (bytes < 1024 * 1024 * 1024) {
        return std::to_string(bytes / (1024 * 1024)) + " MiB";
    }
    return std::to_string(bytes / (1024 * 1024 * 1024)) + " GiB";
}

}  // namespace

struct FileWriterImpl : public Block::Impl,
                        public DynamicConfig<Blocks::FileWriter> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::FileWriter> moduleConfig =
        std::make_shared<Modules::FileWriter>();
};

Result FileWriterImpl::configure() {
    moduleConfig->filepath = filepath;
    moduleConfig->fileFormat = fileFormat;
    moduleConfig->overwrite = overwrite;
    moduleConfig->recording = recording;

    return Result::SUCCESS;
}

Result FileWriterImpl::define() {
    JST_CHECK(defineInterfaceInput("buffer",
                                    "Input",
                                    "The input buffer containing samples "
                                    "to write to the file."));

    JST_CHECK(defineInterfaceConfig("recording",
                                    "Recording",
                                    "Start or stop recording to the file.",
                                    {{"type", "recording"}}));

    JST_CHECK(defineInterfaceConfig("filepath",
                                    "File Path",
                                    "Path to the output file. SigMF writes a .sigmf-data and a "
                                    ".sigmf-meta file next to each other.",
                                    {{"type", "filesave"}, {"extensions", Parser::MakeSequence({"bin", "raw", "iq", "wav", "dat", "sigmf-data", "sigmf-meta"})}}));

    Parser::Sequence formats;
    for (const auto& option : Modules::FileWriterFormat::Options()) {
        formats.emplace_back(Parser::Map{{"label", option.label}, {"value", option.value}});
    }
    JST_CHECK(defineInterfaceConfig("fileFormat",
                                    "File Format",
                                    "The format of the output file.",
                                    {{"type", "dropdown"}, {"options", std::move(formats)}}));

    JST_CHECK(defineInterfaceConfig("overwrite",
                                    "Overwrite",
                                    "Whether to overwrite the file if it "
                                    "already exists.",
                                    {{"type", "bool"}}));

    JST_CHECK(defineInterfaceMetric("recordingState",
                                    "Recording State",
                                    "Current recording activity, size, rate, and timing state.",
                                    {{"type", "recording-state"}, {"visibility", "internal"}},
        [this]() -> std::any {
            Parser::Map state;
            const auto active = moduleReadout<bool>("file_writer", "active");
            const auto bytesWritten = moduleReadout<U64>("file_writer", "bytesWritten");
            const auto dataBytes = moduleReadout<U64>("file_writer", "dataBytes");
            const auto throughput = moduleReadout<F32>("file_writer", "throughput");
            const auto sampleRate = moduleReadout<F32>("file_writer", "sampleRate");
            const auto sampleSize = moduleReadout<U64>("file_writer", "sampleSize");
            if (!active || !bytesWritten || !dataBytes || !throughput || !sampleRate || !sampleSize) {
                return state;
            }
            state["active"] = *active;
            state["bytesWritten"] = *bytesWritten;
            state["dataBytes"] = *dataBytes;
            state["throughput"] = *throughput;
            state["sampleRate"] = *sampleRate;
            state["sampleSize"] = *sampleSize;
            return state;
        }));

    JST_CHECK(defineInterfaceMetric("fileSize",
                                    "File Size",
                                    "Current size of the output file on disk.",
                                    {{"type", "label"}, {"visibility", "internal"}},
        [this]() -> std::any {
            const auto bytesWritten = moduleReadout<U64>("file_writer", "bytesWritten");
            if (!bytesWritten) {
                return std::string("0 B");
            }
            return FormatBytes(*bytesWritten);
        }));

    JST_CHECK(defineInterfaceMetric("throughput",
                                    "Throughput",
                                    "Smoothed recent write rate.",
                                    {{"type", "label"}, {"visibility", "internal"}},
        [this]() -> std::any {
            const auto throughput = moduleReadout<F32>("file_writer", "throughput");
            if (!throughput) {
                return std::string("N/A");
            }
            return jst::fmt::format("{:.1f} MB/s", *throughput);
        }));

    return Result::SUCCESS;
}

Result FileWriterImpl::create() {
    JST_CHECK(moduleCreate("file_writer", moduleConfig, {
        {"buffer", inputs().at("buffer")}
    }));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(FileWriterImpl, {"file_writer"});

}  // namespace Jetstream::Blocks
