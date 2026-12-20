#include <jetstream/domains/visualization/frame/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/visualization/frame/module.hh>
#include <jetstream/render/colormap.hh>

#include "common.hh"

namespace Jetstream::Blocks {

struct FrameImpl : public Block::Impl, public DynamicConfig<Blocks::Frame> {
    Result validate() override;
    Result configure() override;
    Result define() override;
    Result create() override;
    Result destroy() override;

 protected:
    std::shared_ptr<Modules::Frame> frameConfig = std::make_shared<Modules::Frame>();
};

Result FrameImpl::validate() {
    const auto& config = *candidate();
    if (config.overlayCount > detail::kFrameMaxOverlays) {
        JST_ERROR("[BLOCK_FRAME] Overlay count must be between 0 and {} (got {}).",
                  detail::kFrameMaxOverlays,
                  config.overlayCount);
        return Result::ERROR;
    }

    for (U64 i = config.overlayCount + 1; i <= detail::kFrameMaxOverlays; ++i) {
        const auto port = detail::FrameInputPortName(i);
        if (inputs().contains(port)) {
            JST_ERROR("[BLOCK_FRAME] Disconnect '{}' before reducing overlay count.", port);
            return Result::ERROR;
        }
    }

    if (overlayCount != config.overlayCount) {
        return Result::RECREATE;
    }

    return Result::SUCCESS;
}

Result FrameImpl::configure() {
    frameConfig->fit = fit;
    frameConfig->colormap = colormap;
    frameConfig->autoRange = autoRange;
    frameConfig->interpolation = interpolation;
    frameConfig->xLabel = xLabel;
    frameConfig->yLabel = yLabel;
    frameConfig->overlay = overlay;
    frameConfig->overlayCount = overlayCount;

    return Result::SUCCESS;
}

Result FrameImpl::define() {
    JST_CHECK(defineInterfaceInput("frame", "Frame", "Input F32 frame buffer to display."));
    const auto& config = *candidate();
    for (U64 i = 1; i <= detail::kFrameMaxOverlays; ++i) {
        const auto port = detail::FrameInputPortName(i);
        if (i > config.overlayCount && !inputs().contains(port)) {
            continue;
        }
        JST_CHECK(defineInterfaceInput(port,
                                       jst::fmt::format("Overlay {}", i),
                                       "F32 RGBA image with the same rows and columns as Frame."));
    }

    JST_CHECK(defineInterfaceConfig("overlayCount",
                                    "Overlay Count",
                                    "Number of RGBA images blended over Frame in port order (0 to 15).",
                                    {{"type", "uint"}}));

    JST_CHECK(defineInterfaceConfig("fit",
                                    "Fit",
                                    "How the frame fills the surface.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Contain"}, {"value", "contain"}},
                                        Parser::Map{{"label", "Cover"}, {"value", "cover"}},
                                        Parser::Map{{"label", "Stretch"}, {"value", "stretch"}},
                                    }}}));

    const auto input = inputs().find("frame");
    if (input != inputs().end() && input->second.resolved()) {
        const Tensor& frame = input->second.tensor;
        if (frame.rank() == 2 || (frame.rank() == 3 && frame.shape(2) == 1)) {
            JST_CHECK(defineInterfaceConfig("colormap",
                                            "Colormap",
                                            "Color lookup applied to scalar frames.",
                                            Render::Colormap::Format()));
        }
    }

    JST_CHECK(defineInterfaceConfig("autoRange",
                                    "Auto Range",
                                    "Map the observed minimum and maximum of the base frame to the display range. "
                                    "When off, values are shown as is in the 0 to 1 range.",
                                    {{"type", "bool"}}));

    JST_CHECK(defineInterfaceConfig("interpolation",
                                    "Interpolation",
                                    "How the frame is sampled when magnified.",
                                    {{"type", "dropdown"}, {"options", Parser::Sequence{
                                        Parser::Map{{"label", "Nearest"}, {"value", "nearest"}},
                                        Parser::Map{{"label", "Bilinear"}, {"value", "bilinear"}},
                                        Parser::Map{{"label", "Bicubic"}, {"value", "bicubic"}},
                                    }}}));

    JST_CHECK(defineInterfaceConfig("overlay",
                                    "Axes and Readout",
                                    "Draw the axes, tick labels and cursor readout around the picture. "
                                    "Overlay images and boxes remain visible when off.",
                                    {{"type", "bool"}}));

    return Result::SUCCESS;
}

Result FrameImpl::create() {
    JST_CHECK(moduleCreate("frame", frameConfig, inputs()));

    return Result::SUCCESS;
}

Result FrameImpl::destroy() {
    overlayCount = 0;
    candidate()->overlayCount = 0;

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(FrameImpl, {"frame"});

}  // namespace Jetstream::Blocks
