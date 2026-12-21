#include "surface.hh"
#include "../labels.hh"

namespace Jetstream {

FlowgraphSurfacePresenter::FlowgraphSurfacePresenter(const PresenterContext& context) : context(context) {}

void FlowgraphSurfacePresenter::buildSurfaces(FlowgraphNode::BlockData& block,
                                              const std::shared_ptr<Flowgraph>& flowgraph,
                                              const std::string& flowgraphId,
                                              const std::string& blockName,
                                              const std::string& nodeViewId,
                                              const Flowgraph::View::BlockData& blockData) const {
    const auto enqueue = context.callbacks.enqueueMail;
    for (const auto& surface : blockData.surfaces) {
        const auto manifests = surface->manifests();
        for (const auto& manifest : manifests) {
            if (!manifest.surface || manifest.surface->raw() == 0) {
                continue;
            }

            const std::string surfaceMetaKey = "surface_" + manifest.id;
            SurfaceMeta surfaceMeta;
            flowgraph->metadata().get(surfaceMetaKey, surfaceMeta, blockName);

            auto callbacks = FlowgraphSurfaceCallbacks::Build(enqueue,
                                                              surface,
                                                              flowgraphId,
                                                              blockName,
                                                              surfaceMetaKey,
                                                              SurfacePlacement::Attached);
            block.surfaces.push_back({
                .id = jst::fmt::format("{}:surface:{}", nodeViewId, manifest.id),
                .label = MakeSurfaceLabel(manifest.id, blockData.surfaces.size(), manifests.size()),
                .texture = manifest.surface,
                .height = static_cast<F32>(surfaceMeta.attachedHeight),
                .detached = surfaceMeta.detached,
                .onDetach = [enqueue, flowgraphId, blockName, surfaceId = manifest.id](bool detached) {
                    enqueue(MailSetSurfaceDetached{
                        .flowgraph = flowgraphId,
                        .block = blockName,
                        .surface = surfaceId,
                        .detached = detached,
                    });
                },
                .onAttachedSize = std::move(callbacks.onSize),
                .onInput = std::move(callbacks.onInput),
                .resolveCursor = std::move(callbacks.resolveCursor),
            });
        }
    }
}

}  // namespace Jetstream
