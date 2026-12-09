#include <jetstream/domains/io/file_reader/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/io/file_reader/module.hh>
#include "module_impl.hh"

namespace Jetstream::Blocks {

struct FileReaderImpl : public Block::Impl, public DynamicConfig<Blocks::FileReader> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::FileReader> moduleConfig = std::make_shared<Modules::FileReader>();
};

Result FileReaderImpl::configure() {
    moduleConfig->filepath = filepath;
    moduleConfig->fileFormat = fileFormat;
    moduleConfig->dataType = dataType;
    moduleConfig->batchSize = batchSize;
    moduleConfig->loop = loop;
    moduleConfig->playing = playing;
    moduleConfig->startPosition = startPosition;
    moduleConfig->endPosition = endPosition;

    return Result::SUCCESS;
}

Result FileReaderImpl::define() {
    const auto& config = *candidate();
    JST_CHECK(defineInterfaceOutput("signal",
                                    "Output",
                                    "The output buffer containing samples read from the file."));

    JST_CHECK(defineInterfaceConfig("playback",
                                    "Playback",
                                    "Play, pause, loop, scrub the position, and set playback bounds.",
                                    {{"type", "playback"}}));

    JST_CHECK(defineInterfaceAction("seek",
                                    "Seek",
                                    "Move playback to a normalized position within the active bounds.",
                                    {{"type", "hidden"}},
        [this](const Parser::Map& args) -> Result {
            const auto module = moduleHandle("file_reader");
            auto* impl = module ? module->getImpl<Modules::FileReaderImpl>() : nullptr;
            if (!impl) {
                JST_ERROR("[BLOCK_FILE_READER] Playback is not ready.");
                return Result::ERROR;
            }
            if (!args.contains("position")) {
                JST_ERROR("[BLOCK_FILE_READER] Seek action requires a numeric 'position' argument.");
                return Result::ERROR;
            }
            F32 target = 0.0f;
            JST_CHECK(Parser::Deserialize(args, "position", target));

            return impl->seek(target);
        }));

    JST_CHECK(defineInterfaceConfig("filepath",
                                    "File Path",
                                    "Path to the file or stream to read, such as /dev/stdin. "
                                    "SigMF takes the .sigmf-meta or .sigmf-data file.",
                                    {{"type", "filepicker"}}));

    Parser::Sequence formats;
    for (const auto& option : Modules::FileReaderFormat::Options()) {
        formats.emplace_back(Parser::Map{{"label", option.label}, {"value", option.value}});
    }
    JST_CHECK(defineInterfaceConfig("fileFormat",
                                    "File Format",
                                    "The format of the input file.",
                                    {{"type", "dropdown"}, {"options", std::move(formats)}}));

    const auto format = Modules::FileReaderFormat::Create(config.fileFormat, config.filepath);
    if (!format || !format->describesSamples()) {
        Parser::Sequence dataTypes;
        for (const std::string type : {"CF64", "F64", "CF32", "F32", "CI8", "I8", "CU8", "U8", "CI16", "I16", "CU16", "U16"}) {
            dataTypes.emplace_back(Parser::Map{{"label", type}, {"value", type}});
        }
        JST_CHECK(defineInterfaceConfig("dataType",
                                        "Data Type",
                                        "The data type of samples in the file.",
                                        {{"type", "dropdown"}, {"options", std::move(dataTypes)}}));
    }

    JST_CHECK(defineInterfaceConfig("batchSize",
                                    "Samples",
                                    "Samples read per cycle and the FFT size downstream.",
                                    {{"type", "uint"}, {"unit", "samples"}}));

    JST_CHECK(defineInterfaceMetric("playbackState",
                                    "Playback State",
                                    "Current playback progress, size, and timing state.",
                                    {{"type", "playback-state"}, {"visibility", "internal"}},
        [this]() -> std::any {
            Parser::Map state;
            const auto module = moduleHandle("file_reader");
            const auto* impl = module ? module->getImpl<Modules::FileReaderImpl>() : nullptr;
            if (!impl) {
                return state;
            }
            const U64 fileSize = impl->getFileSize();
            const U64 currentPosition = impl->getCurrentPosition();
            const bool streaming = impl->isStream();
            const F32 progress = (!streaming && fileSize > 0)
                                     ? static_cast<F32>(currentPosition) / static_cast<F32>(fileSize)
                                     : 0.0f;
            state["loaded"] = impl->isLoaded();
            state["streaming"] = streaming;
            state["seekApplied"] = impl->getSeekApplied();
            state["progress"] = progress;
            state["fileSize"] = fileSize;
            state["currentPosition"] = currentPosition;
            state["sampleRate"] = impl->getSampleRate();
            state["sampleSize"] = impl->getSampleSize();
            state["throughput"] = impl->getThroughput();
            return state;
        }));

    JST_CHECK(defineInterfaceMetric("throughput",
                                    "Throughput",
                                    "Smoothed recent read rate.",
                                    {{"type", "label"}, {"visibility", "internal"}},
        [this]() -> std::any {
            const auto module = moduleHandle("file_reader");
            const auto* impl = module ? module->getImpl<Modules::FileReaderImpl>() : nullptr;
            if (!impl) {
                return std::string("N/A");
            }
            return jst::fmt::format("{:.1f} MB/s", impl->getThroughput());
        }));

    return Result::SUCCESS;
}

Result FileReaderImpl::create() {
    JST_CHECK(moduleCreate("file_reader", moduleConfig, {}));
    JST_CHECK(moduleExposeOutput("signal", {"file_reader", "signal"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(FileReaderImpl, {"file_reader"});

}  // namespace Jetstream::Blocks
