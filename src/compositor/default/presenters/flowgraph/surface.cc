#include "surface.hh"

namespace Jetstream {

FlowgraphDetachedSurfacePresenter::FlowgraphDetachedSurfacePresenter(const PresenterContext& context) : context(context) {}

std::vector<FlowgraphDetachedSurface::Config> FlowgraphDetachedSurfacePresenter::build(const std::string& flowgraphId,
                                                                                       const std::shared_ptr<Flowgraph>& flowgraph) const {
    const auto enqueue = context.callbacks.enqueueMail;
    std::vector<FlowgraphDetachedSurface::Config> configs;

    if (!flowgraph) {
        return configs;
    }

    const auto blocks = context.state.flowgraph.blocks.find(flowgraphId);
    if (blocks == context.state.flowgraph.blocks.end()) {
        return configs;
    }

    for (const auto& [blockName, blockData] : blocks->second) {
        ConfigMeta configMeta;
        flowgraph->metadata().get("config", configMeta, blockName);
        for (const auto& surface : blockData.surfaces) {
            if (!surface) {
                continue;
            }
            const auto manifests = surface->manifests();
            for (const auto& manifest : manifests) {
                if (!manifest.surface) {
                    continue;
                }

                const std::string surfaceMetaKey = "surface_" + manifest.id;
                SurfaceMeta surfaceMeta;
                flowgraph->metadata().get(surfaceMetaKey, surfaceMeta, blockName);

                if (!surfaceMeta.detached) {
                    continue;
                }

                const std::string key = MakeSurfaceTileKey(blockName, manifest.id);
                auto callbacks = FlowgraphSurfaceCallbacks::Build(enqueue,
                                                                  surface,
                                                                  flowgraphId,
                                                                  blockName,
                                                                  surfaceMetaKey,
                                                                  SurfacePlacement::Detached);

                const auto label = MakeSurfaceLabel(manifest.id, blockData.surfaces.size(), manifests.size());
                configs.push_back({
                    .id = key,
                    .title = MakeSurfaceTileTitle(blockName, blockData.title, label),
                    .configFields = BuildFlowgraphDetachedConfigFields(enqueue,
                                                                       context.state.flowgraph,
                                                                       flowgraphId,
                                                                       blockName,
                                                                       key,
                                                                       blockData),
                    .configOpen = !surfaceMeta.configCollapsed,
                    .configAdvanced = configMeta.advanced,
                    .texture = manifest.surface,
                    .onSize = std::move(callbacks.onSize),
                    .onInput = std::move(callbacks.onInput),
                    .resolveCursor = std::move(callbacks.resolveCursor),
                    .onClose = [enqueue, flowgraphId, blockName, surfaceId = manifest.id]() {
                        enqueue(MailSetSurfaceDetached{
                            .flowgraph = flowgraphId,
                            .block = blockName,
                            .surface = surfaceId,
                            .detached = false,
                        });
                    },
                    .onToggleConfigOpen = [enqueue, flowgraphId, blockName, surfaceId = manifest.id](const bool open) {
                        enqueue(MailSetSurfaceConfigCollapsed{
                            .flowgraph = flowgraphId,
                            .block = blockName,
                            .surface = surfaceId,
                            .collapsed = !open,
                        });
                    },
                    .onConfigAdvanced = [enqueue, flowgraphId, blockName](const bool advanced) {
                        enqueue(MailSetConfigAdvanced{
                            .flowgraph = flowgraphId,
                            .block = blockName,
                            .advanced = advanced,
                        });
                    },
                });
            }
        }
    }

    return configs;
}

}  // namespace Jetstream
