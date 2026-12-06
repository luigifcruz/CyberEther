#ifndef JETSTREAM_DOMAINS_DSP_DAB_SERVICE_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_DAB_SERVICE_MODULE_IMPL_HH

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <jetstream/domains/dsp/dab_service/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct DabServiceState {
    std::atomic<U64> packetCount{0};
    std::atomic<U64> bitrate{0};
    std::atomic<bool> aacAudio{false};
    Tools::Snapshot<std::vector<U64>> puncturingBlocks{std::vector<U64>{}};
    Tools::Snapshot<std::vector<U64>> puncturingVectors{std::vector<U64>{}};
};

struct DabServiceImpl : public Module::Impl, public DynamicConfig<DabService> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kCifBits = 55296;
    static constexpr U64 kCapacityUnitBits = 64;

    Tensor cifs;
    Tensor bits;

    std::optional<U64> validatedServiceId;
    std::string validatedLabel;

    std::optional<U64> serviceId;
    std::string label;

    std::shared_ptr<DabServiceState> state;
    Tools::Snapshot<std::string> selectedService{std::string()};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DAB_SERVICE_MODULE_IMPL_HH
