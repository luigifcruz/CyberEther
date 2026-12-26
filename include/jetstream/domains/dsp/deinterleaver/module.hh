#ifndef JETSTREAM_DOMAINS_DSP_DEINTERLEAVER_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_DEINTERLEAVER_MODULE_HH

#include <string>
#include <vector>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Deinterleaver : public Module::Config {
    std::string mode = "dab_mode1_freq";
    U64 blockLength = 8100;
    bool inverse = false;
    U64 firstSymbol = 0;
    std::vector<U64> symbolCells;
    std::vector<U64> symbolNullCells;

    JST_MODULE_TYPE(deinterleaver);
    JST_MODULE_PARAMS(mode, blockLength, inverse, firstSymbol, symbolCells, symbolNullCells);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DEINTERLEAVER_MODULE_HH
