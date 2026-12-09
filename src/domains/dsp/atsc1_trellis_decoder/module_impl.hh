#ifndef JETSTREAM_DOMAINS_DSP_ATSC1_TRELLIS_DECODER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ATSC1_TRELLIS_DECODER_MODULE_IMPL_HH

#include <atomic>
#include <memory>

#include <jetstream/domains/dsp/atsc1_trellis_decoder/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct Atsc1PacketState {
    std::atomic<U64> packetCount{0};
    std::atomic<I64> firstFieldPacket{-1};
};

struct Atsc1TrellisDecoderImpl : public Module::Impl, public DynamicConfig<Atsc1TrellisDecoder> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kSegmentSymbols = 832;
    static constexpr U64 kCodewordBytes = 207;
    static constexpr U64 kGroupSegments = 12;

    Result readSegmentAttributes(U64& segmentCount, I64& firstFieldSegment) const;

    Tensor segments;
    Tensor codewords;

    U64 inputRows = 0;

    std::shared_ptr<Atsc1PacketState> packetState;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ATSC1_TRELLIS_DECODER_MODULE_IMPL_HH
