#ifndef JETSTREAM_DOMAINS_VISUALIZATION_MAP_MODULE_HH
#define JETSTREAM_DOMAINS_VISUALIZATION_MAP_MODULE_HH

#include <string>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Map : public Module::Config {
    std::string slot = "A";

    JST_MODULE_TYPE(map);
    JST_MODULE_PARAMS(slot);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_VISUALIZATION_MAP_MODULE_HH
