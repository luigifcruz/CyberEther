#ifndef JETSTREAM_DOMAINS_DSP_VITERBI_DECODER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_VITERBI_DECODER_MODULE_IMPL_HH

#include <array>
#include <atomic>
#include <memory>
#include <vector>

#include <jetstream/domains/dsp/viterbi_decoder/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct ViterbiDecoderState {
    std::atomic<U64> bitCount{0};
};

struct ViterbiDecoderImpl : public Module::Impl, public DynamicConfig<ViterbiDecoder> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U32 kTailBits = 6;
    static constexpr U64 kDabMaximumInfoBits = 9216;

    static bool BuildDabPattern(const std::vector<U64>& blocks,
                                const std::vector<U64>& vectors,
                                std::vector<U8>& keptBits);

    Tensor input;
    Tensor output;

    U32 validatedRate = 0;
    std::array<U8, 4> validatedPolynomials = {};
    std::vector<U8> validatedKeptBits;

    U32 rate = 0;
    std::array<U8, 4> polynomials = {};
    std::vector<U8> keptBits;
    bool mscPuncturing = false;
    U64 rowCount = 0;
    U64 rowLength = 0;
    U64 stepCount = 0;
    U64 outputBitCount = 0;
    U64 outputByteCount = 0;

    std::shared_ptr<ViterbiDecoderState> state;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_VITERBI_DECODER_MODULE_IMPL_HH
