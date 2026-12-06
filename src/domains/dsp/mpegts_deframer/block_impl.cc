#include <jetstream/domains/dsp/mpegts_deframer/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/mpegts_deframer/module.hh>

namespace Jetstream::Blocks {

struct MpegtsDeframerImpl : public Block::Impl, public DynamicConfig<Blocks::MpegtsDeframer> {
 public:
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::MpegtsDeframer> mpegtsDeframerConfig =
        std::make_shared<Modules::MpegtsDeframer>();
};

Result MpegtsDeframerImpl::configure() {
    mpegtsDeframerConfig->packetsPerTick = packetsPerTick;

    return Result::SUCCESS;
}

Result MpegtsDeframerImpl::define() {
    JST_CHECK(defineInterfaceInput("payload", "Payload", "Decoded transport packet rows."));
    JST_CHECK(defineInterfaceInput("valid", "Valid", "Whether each row passed the outer code."));
    JST_CHECK(defineInterfaceOutput("stream", "Stream", "Continuous MPEG-TS bytes."));

    JST_CHECK(defineInterfaceConfig("packetsPerTick",
                                    "Packets per Tick",
                                    "Packets written to the stream per buffer.",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceMetric("validPackets",
                                    "Valid Packets",
                                    "Share of rows that passed the outer code since the stream started. Low values mean a weak signal.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto valid = moduleReadout<U64>("mpegts_deframer", "validPackets");
            const auto total = moduleReadout<U64>("mpegts_deframer", "totalPackets");
            if (!total || *total == 0 || !valid) {
                return std::string("N/A");
            }

            const F64 share = static_cast<F64>(*valid) / static_cast<F64>(*total);
            return jst::fmt::format("{:.1f}%", share * 100.0);
        }));

    JST_CHECK(defineInterfaceMetric("droppedPackets",
                                    "Dropped Packets",
                                    "Valid packets lost because too many were waiting for the stream.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto dropped = moduleReadout<U64>("mpegts_deframer", "droppedPackets");
            if (!dropped) {
                return std::string("0");
            }

            return jst::fmt::format("{}", *dropped);
        }));

    JST_CHECK(defineInterfaceMetric("programTable",
                                    "Programs",
                                    "Programs listed in the stream, with channel numbers and names when available.",
                                    {{"type", "table"}},
        [this]() -> std::any {
            return moduleReadout<Parser::Map>("mpegts_deframer", "programTable").value_or(Parser::Map{});
        }));

    return Result::SUCCESS;
}

Result MpegtsDeframerImpl::create() {
    JST_CHECK(moduleCreate("mpegts_deframer", mpegtsDeframerConfig, {
        {"payload", inputs().at("payload")},
        {"valid", inputs().at("valid")},
    }));
    JST_CHECK(moduleExposeOutput("stream", {"mpegts_deframer", "stream"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(MpegtsDeframerImpl, {"mpegts_deframer"});

}  // namespace Jetstream::Blocks
