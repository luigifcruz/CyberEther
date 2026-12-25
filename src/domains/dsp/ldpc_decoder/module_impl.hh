#ifndef JETSTREAM_DOMAINS_DSP_LDPC_DECODER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_LDPC_DECODER_MODULE_IMPL_HH

#include <array>

#include <jetstream/domains/dsp/ldpc_decoder/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct LdpcDecoderImpl : public Module::Impl, public DynamicConfig<LdpcDecoder> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kSignalingGroupBits = 360;
    static constexpr U64 kSignalingCheckBits = 168;
    static constexpr U64 kMaxSignalingInfoGroups = 18;
    static constexpr U64 kSignalingCodewordGroups = 45;
    static constexpr F32 kPaddingLlr = 1e4f;

    struct SignalingCode {
        bool enabled = false;
        bool variableLength = false;
        U64 infoBits = 0;
        U64 parityBits = 0;
        U64 infoGroups = 0;
        U64 modulationBits = 0;
        U64 fixedSignalingBits = 0;
        U64 minimumSignalingBits = 0;
        U64 maximumSignalingBits = 0;
        U64 repetitionNumerator = 0;
        U64 repetitionDenominator = 1;
        I64 repetitionOffset = 0;
        U64 puncturingNumerator = 0;
        U64 puncturingDenominator = 1;
        U64 puncturingOffset = 0;
        std::array<U32, kMaxSignalingInfoGroups> shorteningRank = {};
        std::array<U32, kSignalingCodewordGroups> parityRank = {};
    };

    struct SignalingFrame {
        bool valid = false;
        U64 outerBits = 0;
        U64 paddedGroups = 0;
        U64 partialBits = 0;
        U64 repeatedBits = 0;
        U64 keptParityBits = 0;
        U64 transmittedBits = 0;
    };

    static bool LayoutSignaling(const SignalingCode& code, U64 signalingBits, U64 availableBits,
                                SignalingFrame& frame);
    Result readSignalingFrame(SignalingFrame& frame) const;

    Tensor llrs;
    Tensor bits;
    Tensor codeword;
    Tensor failedChecks;

    Tensor checkOffsetsCpu;
    Tensor checkVariablesCpu;
    Tensor variableOffsetsCpu;
    Tensor variableEdgesCpu;

    U64 validatedCodewordBits = 0;
    U64 validatedInfoBits = 0;
    U64 validatedEdgeCount = 0;
    SignalingCode validatedSignaling;

    U64 codewordBits = 0;
    U64 infoBits = 0;
    U64 checkCount = 0;
    U64 firstParityChecks = 0;
    U64 edgeCount = 0;
    U64 batchCount = 1;
    U64 inputBits = 0;
    U64 outputBytes = 0;
    SignalingCode signaling;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_LDPC_DECODER_MODULE_IMPL_HH
