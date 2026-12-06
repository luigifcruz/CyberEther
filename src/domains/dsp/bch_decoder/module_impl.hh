#ifndef JETSTREAM_DOMAINS_DSP_BCH_DECODER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_BCH_DECODER_MODULE_IMPL_HH

#include <jetstream/domains/dsp/bch_decoder/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct BchDecoderImpl : public Module::Impl, public DynamicConfig<BchDecoder> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kCorrectableErrors = 12;
    static constexpr U64 kSyndromeCount = 2 * kCorrectableErrors;
    static constexpr U64 kRegisterWords = 6;
    static constexpr U64 kBytePatterns = 256;

    struct FrameLength {
        U64 codewordBytes = 0;
        U64 payloadBytes = 0;
        bool fits = true;
    };

    Result readActiveCount(U64& activeCount) const;
    Result readFrameLength(FrameLength& length) const;

    Tensor input;
    Tensor payload;
    Tensor valid;
    Tensor checkTableCpu;
    Tensor randomizerCpu;
    Tensor exponentCpu;
    Tensor logarithmCpu;

    U64 validatedFieldBits = 0;
    U64 validatedCheckBits = 0;
    U64 validatedCodewordBytes = 0;

    U64 fieldBits = 0;
    U64 fieldOrder = 0;
    U64 checkBits = 0;
    U64 codewordBytes = 0;
    U64 payloadBytes = 0;
    U64 batchCount = 0;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_BCH_DECODER_MODULE_IMPL_HH
