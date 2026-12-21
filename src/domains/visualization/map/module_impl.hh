#ifndef JETSTREAM_DOMAINS_VISUALIZATION_MAP_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_VISUALIZATION_MAP_MODULE_IMPL_HH

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <jetstream/domains/visualization/map/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/parser.hh>
#include <jetstream/surface.hh>
#include <jetstream/render/base/texture.hh>
#include <jetstream/render/base/surface.hh>
#include <jetstream/render/components/geomap.hh>

#include "map_layers.hh"

namespace Jetstream::Modules {

struct MapImpl : public Module::Impl, public DynamicConfig<Map> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;

    struct Entry {
        MapTarget target;
        std::optional<U64> updated;
    };

    struct Source {
        U64 version = 0;
        std::vector<Entry> targets;
        std::optional<MapObserver> observer;
        std::vector<MapCircle> circles;
        std::vector<Render::Components::Annotations::Entry> entries;
        std::shared_ptr<const MapField> field;
    };

    JETSTREAM_API static std::vector<Entry> ParseTargets(const Parser::Map& source);
    JETSTREAM_API static std::optional<MapObserver> ParseObserver(const Parser::Map& source);
    JETSTREAM_API static std::vector<MapCircle> ParseCircles(const Parser::Map& source);
    JETSTREAM_API static std::shared_ptr<const MapField> ParseField(const Parser::Map& source);
    JETSTREAM_API static std::vector<MapTarget> CollectTargets(const std::map<std::string, Source>& sources,
                                                               U64 now);

 protected:
    std::string validatedPrefix;

    std::string prefix;
    std::map<std::string, Source> sources;
    Extent2D<U64> viewSize = {512, 512};
    F32 viewScale = 1.0f;
    std::optional<Render::Components::GeoMap::Uniforms> savedMapView;
    MapAutoFit mapAutoFit;
    std::unique_ptr<Render::Components::GeoMap> geoMapComponent;
    std::shared_ptr<MapState> mapState;
    std::shared_ptr<Render::Texture> framebufferTexture;
    std::shared_ptr<Render::Surface> renderSurface;

    Result refreshSources();
    Result createPresent();
    Result destroyPresent();
    Result capture();
    Result present();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_VISUALIZATION_MAP_MODULE_IMPL_HH
