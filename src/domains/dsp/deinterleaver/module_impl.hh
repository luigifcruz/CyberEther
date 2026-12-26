#ifndef JETSTREAM_DOMAINS_DSP_DEINTERLEAVER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_DEINTERLEAVER_MODULE_IMPL_HH

#include <atomic>
#include <memory>
#include <optional>
#include <string>

#include <jetstream/domains/dsp/deinterleaver/module.hh>
#include <jetstream/detail/module_impl.hh>

namespace Jetstream::Modules {

struct DeinterleaverPacketState {
    std::atomic<U64> packetCount{0};
    std::atomic<I64> firstFieldPacket{-1};
    std::atomic<U64> blockOrigin{0};
    std::atomic<U64> restartCount{0};
    std::atomic<I64> enhancedBlockStart{-1};
};

struct DeinterleaverSource {
    std::optional<U64> plpId;
    std::optional<U64> corePlpId;
    std::optional<U64> injectionLevel;
    std::optional<U64> restartCount;

    bool operator==(const DeinterleaverSource&) const = default;
};

struct DeinterleaverTimePlan {
    U64 cells = 0;
    U64 rows = 1;
    U64 startRow = 0;
    U64 origin = 0;
    U64 base = 0;
    U64 baseBlock = 0;
    U64 ready = 0;
};

struct DeinterleaverImpl : public Module::Impl, public DynamicConfig<Deinterleaver> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kAtsc1CodewordBytes = 207;
    static constexpr U64 kDabCifBits = 55296;

    static bool AcceptsBytes(const std::string& mode);

    Result validateSymbols();
    void fillSymbolPermutation(U32* permutation) const;
    Result readPacketAttributes(U64& packetCount, I64& firstFieldPacket) const;
    Result planTime(DeinterleaverTimePlan& plan);
    void resetTime();

    Tensor input;
    Tensor output;
    Tensor permutationCpu;

    U64 validatedSymbolTotal = 0;
    U64 validatedKeptTotal = 0;

    bool convolutional = false;
    bool timeInterleaved = false;
    bool cifInterleaved = false;
    U64 rowCount = 0;
    U64 rowLength = 0;
    U64 ringBlocks = 0;

    U64 baseBlock = 0;
    I64 anchor = 0;
    bool anchored = false;
    U64 origin = 0;
    U64 previousCells = 0;
    U64 previousRows = 0;
    DeinterleaverSource previousSource;
    I64 previousStartRow = -1;

    std::shared_ptr<DeinterleaverPacketState> packetState;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_DEINTERLEAVER_MODULE_IMPL_HH
