#ifndef JETSTREAM_DOMAINS_DSP_DAB_SUPERFRAME_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_DAB_SUPERFRAME_MODULE_IMPL_HH

#include <atomic>
#include <memory>
#include <string>

#include <jetstream/domains/dsp/dab_superframe/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct DabSuperframeState {
    std::atomic<U64> byteCount{0};
};

struct DabSuperframeImpl : public Module::Impl, public DynamicConfig<DabSuperframe> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kFramesPerSuperframe = 5;

    Tensor frames;
    Tensor stream;

    U64 rowCount = 0;
    U64 rowBytes = 0;

    std::shared_ptr<DabSuperframeState> state;
    Tools::Snapshot<std::string> audio{std::string()};
    Tools::Snapshot<U64> accessUnits{0};
    Tools::Snapshot<U64> failedUnits{0};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DAB_SUPERFRAME_MODULE_IMPL_HH
