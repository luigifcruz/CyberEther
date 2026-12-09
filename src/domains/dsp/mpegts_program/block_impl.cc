#include <jetstream/domains/dsp/mpegts_program/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/mpegts_program/module.hh>

namespace Jetstream::Blocks {

struct MpegtsProgramImpl : public Block::Impl, public DynamicConfig<Blocks::MpegtsProgram> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::MpegtsProgram> mpegtsProgramConfig = std::make_shared<Modules::MpegtsProgram>();
};

Result MpegtsProgramImpl::configure() {
    mpegtsProgramConfig->service = service;

    return Result::SUCCESS;
}

Result MpegtsProgramImpl::define() {
    JST_CHECK(defineInterfaceInput("stream", "Stream", "MPEG-TS bytes with the program list."));
    JST_CHECK(defineInterfaceOutput("stream", "Stream", "MPEG-TS bytes of the selected program."));

    JST_CHECK(defineInterfaceConfig("service",
                                    "Service",
                                    "Program to keep: auto, a channel such as 7.1, or a program number.",
                                    {{"type", "text"}}));

    JST_CHECK(defineInterfaceMetric("service",
                                    "Service",
                                    "The selected channel and name, or program number.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return moduleReadout<std::string>("mpegts_program", "service").value_or(std::string("None"));
        }));

    return Result::SUCCESS;
}

Result MpegtsProgramImpl::create() {
    JST_CHECK(moduleCreate("mpegts_program", mpegtsProgramConfig, {
        {"stream", inputs().at("stream")},
    }));
    JST_CHECK(moduleExposeOutput("stream", {"mpegts_program", "stream"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(MpegtsProgramImpl, {"mpegts_program"});

}  // namespace Jetstream::Blocks
