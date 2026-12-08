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

    struct Target {
        std::string id;
        AdsbMapAircraft aircraft;
        std::optional<U64> updated;
    };

    struct Source {
        U64 version = 0;
        std::vector<Target> targets;
    };

    JETSTREAM_API static std::vector<Target> ParseTargets(const Parser::Map& source);
    JETSTREAM_API static std::vector<AdsbMapAircraft> CollectTargets(const std::map<std::string, Source>& sources,
                                                                      U64 now);

 protected:
    std::string validatedPrefix;

    std::string prefix;
    std::map<std::string, Source> sources;
    Extent2D<U64> viewSize = {512, 512};
    F32 viewScale = 1.0f;
    std::optional<Render::Components::GeoMap::Uniforms> savedMapView;
    AdsbMapAutoFit mapAutoFit;
    std::unique_ptr<Render::Components::GeoMap> geoMapComponent;
    std::shared_ptr<AdsbMapState> mapState;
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
