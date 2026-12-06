#ifndef JETSTREAM_DOMAINS_DSP_RS_DECODER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_RS_DECODER_MODULE_IMPL_HH

#include <jetstream/domains/dsp/rs_decoder/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct RsDecoderImpl : public Module::Impl, public DynamicConfig<RsDecoder> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kFieldOrder = 255;

    Result readActiveCount(U64& activeCount) const;

    Tensor input;
    Tensor payload;
    Tensor valid;

    U64 validatedCodewordBytes = 0;

    U64 codewordBytes = 0;
    U64 payloadBytes = 0;
    U64 batchCount = 0;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_RS_DECODER_MODULE_IMPL_HH
