#ifndef JETSTREAM_DOMAINS_DSP_IQ_BALANCE_MODULE_HH
#define JETSTREAM_DOMAINS_DSP_IQ_BALANCE_MODULE_HH

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct IqBalance : public Module::Config {
    JST_MODULE_TYPE(iq_balance);
    JST_MODULE_PARAMS();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_IQ_BALANCE_MODULE_HH
