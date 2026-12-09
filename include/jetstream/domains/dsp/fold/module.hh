#ifndef JETSTREAM_DOMAINS_DSP_FOLD_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_FOLD_MODULE_HH

#include <vector>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Fold : public Module::Config {
    std::vector<U64> offsets = {0};
    U64 size = 0;

    JST_MODULE_TYPE(fold);
    JST_MODULE_PARAMS(offsets, size);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_FOLD_MODULE_HH
