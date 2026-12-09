#ifndef JETSTREAM_DOMAINS_DSP_MPEGTS_DEFRAMER_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_MPEGTS_DEFRAMER_MODULE_IMPL_HH

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <jetstream/domains/dsp/mpegts_deframer/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/parser.hh>
#include <jetstream/tools/circular_buffer.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct MpegtsProgramEntry {
    U16 number = 0;
    U16 mapPid = 0;
    U16 pcrPid = 0;
    std::vector<U16> elementaryPids;
    U16 majorChannel = 0;
    U16 minorChannel = 0;
    std::string shortName;
};

struct MpegtsDeframerState {
    Tools::Snapshot<Parser::Map> programList{Parser::Map{}};
};

struct MpegtsSection {
    std::vector<U8> bytes;
    U64 expectedLength = 0;
};

struct MpegtsDeframerImpl : public Module::Impl, public DynamicConfig<MpegtsDeframer> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;

 protected:
    static constexpr U64 kPacketBytes = 188;
    static constexpr U64 kUnsyncedPacketBytes = kPacketBytes - 1;
    static constexpr U64 kMaxPendingPackets = 8192;
    static constexpr U8 kSyncByte = 0x47;

    Result readActiveCount(U64& activeCount) const;
    void inspectPacket(const U8* packet);
    void writeNullPackets(U64 firstPacket);
    void publishCounters();

    Tensor payload;
    Tensor valid;
    Tensor stream;

    bool insertsSync = false;
    U64 rowBytes = 0;
    U64 rowCount = 0;
    U64 totalCount = 0;
    U64 validCount = 0;
    Tools::CircularBuffer<U8> pendingPackets;
    MpegtsSection patSection;
    MpegtsSection psipSection;
    std::unordered_map<U16, MpegtsSection> pmtSections;
    std::vector<MpegtsProgramEntry> programs;
    U64 programListVersion = 0;
    std::optional<U16> transportStreamId;
    std::shared_ptr<MpegtsDeframerState> state;

    Tools::Snapshot<U64> totalPackets{0};
    Tools::Snapshot<U64> validPackets{0};
    Tools::Snapshot<U64> droppedPackets{0};
    Tools::Snapshot<Parser::Map> programTable{Parser::Map{}};

 private:
    void parsePat(const MpegtsSection& section);
    void parseTvct(const MpegtsSection& section);
    void parsePmt(const MpegtsSection& section, U16 pid);
    MpegtsProgramEntry& findProgram(U16 number, bool& changed);
    void publishPrograms();
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_MPEGTS_DEFRAMER_MODULE_IMPL_HH
