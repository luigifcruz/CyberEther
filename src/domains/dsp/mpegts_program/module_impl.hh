#ifndef JETSTREAM_DOMAINS_DSP_MPEGTS_PROGRAM_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_MPEGTS_PROGRAM_MODULE_IMPL_HH

#include <atomic>
#include <memory>
#include <string>
#include <string_view>

#include <jetstream/domains/dsp/mpegts_program/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct MpegtsProgramState {
    std::atomic<U64> byteCount{0};
};

struct MpegtsProgramSelector {
    bool automatic = true;
    bool byChannel = false;
    U64 number = 0;
    U64 majorChannel = 0;
    U64 minorChannel = 0;
};

struct MpegtsProgramImpl : public Module::Impl, public DynamicConfig<MpegtsProgram> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

    static bool ParseNumber(std::string_view text, U64& value);

 protected:
    static constexpr U64 kPacketBytes = 188;

    Tensor input;
    Tensor stream;

    MpegtsProgramSelector validatedSelector;

    MpegtsProgramSelector selector;

    std::shared_ptr<MpegtsProgramState> state;
    Tools::Snapshot<std::string> selectedService{std::string()};
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_MPEGTS_PROGRAM_MODULE_IMPL_HH
