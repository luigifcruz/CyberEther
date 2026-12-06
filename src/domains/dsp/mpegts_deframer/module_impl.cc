#include "module_impl.hh"

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <vector>

#include <jetstream/memory/attributes.hh>
#include <jetstream/tools/numeric.hh>

namespace Jetstream::Modules {

namespace {

constexpr U8 kTransportErrorBit = 0x80;
constexpr U8 kUnitStartBit = 0x40;
constexpr U8 kPidHighMask = 0x1F;
constexpr U16 kPatPid = 0x0000;
constexpr U16 kPsipPid = 0x1FFB;
constexpr U8 kAdaptationOnly = 2;
constexpr U8 kAdaptationAndPayload = 3;
constexpr U64 kHeaderBytes = 4;
constexpr std::array<U8, 4> kNullPacketHeader = {0x47, 0x1F, 0xFF, 0x10};
constexpr U8 kStuffingByte = 0xFF;

constexpr U64 kSectionHeaderBytes = 3;
constexpr U64 kMinimumSectionBytes = 8;
constexpr U64 kMaxSectionBytes = 4096;
constexpr U64 kCrcBytes = 4;
constexpr U32 kCrcPolynomial = 0x04C11DB7;
constexpr U32 kCrcInitial = 0xFFFFFFFF;
constexpr U32 kCrcTopBit = 0x80000000;

constexpr U8 kPatTableId = 0x00;
constexpr U64 kPatEntriesOffset = 8;
constexpr U64 kTransportStreamIdOffset = 3;
constexpr U64 kCurrentNextOffset = 5;
constexpr U64 kSectionNumberOffset = 6;
constexpr U64 kLastSectionNumberOffset = 7;
constexpr U8 kCurrentNextBit = 0x01;
constexpr U64 kPatEntryBytes = 4;
constexpr U16 kPidMask = 0x1FFF;

constexpr U8 kPmtTableId = 0x02;
constexpr U64 kPmtProgramNumberOffset = 3;
constexpr U64 kPmtPcrPidOffset = 8;
constexpr U64 kPmtInfoLengthOffset = 10;
constexpr U64 kPmtStreamsOffset = 12;
constexpr U64 kPmtStreamHeaderBytes = 5;
constexpr U16 kInfoLengthMask = 0x0FFF;

constexpr U8 kTvctTableId = 0xC8;
constexpr U64 kTvctChannelCountOffset = 9;
constexpr U64 kTvctChannelsOffset = 10;
constexpr U64 kTvctChannelBytes = 32;
constexpr U64 kShortNameCharacters = 7;
constexpr U64 kMajorChannelOffset = 14;
constexpr U64 kMinorChannelOffset = 15;
constexpr U64 kChannelTsidOffset = 22;
constexpr U16 kAnalogProgramNumber = 0xFFFF;
constexpr U64 kProgramNumberOffset = 24;
constexpr U64 kDescriptorsLengthOffset = 30;
constexpr U16 kFirstPrintable = 0x20;
constexpr U16 kUtf8TwoByteLimit = 0x80;
constexpr U16 kUtf8ThreeByteLimit = 0x800;

U16 ReadU16(const U8* bytes) {
    return static_cast<U16>((static_cast<U16>(bytes[0]) << 8) | bytes[1]);
}

void ResetSection(MpegtsSection& section) {
    section.bytes.clear();
    section.expectedLength = 0;
}

U64 AppendSection(MpegtsSection& section, const U8* data, const U64 length, bool& complete) {
    complete = false;
    U64 consumed = 0;
    while (consumed < length) {
        const U64 target = (section.expectedLength == 0) ? kSectionHeaderBytes : section.expectedLength;
        const U64 take = std::min(target - section.bytes.size(), length - consumed);
        section.bytes.insert(section.bytes.end(), data + consumed, data + consumed + take);
        consumed += take;
        if (section.bytes.size() < target) {
            return consumed;
        }

        if (section.expectedLength == 0) {
            section.expectedLength = kSectionHeaderBytes +
                                     ((static_cast<U64>(section.bytes[1] & 0x0F) << 8) | section.bytes[2]);
            if (section.expectedLength > kMaxSectionBytes || section.expectedLength < kMinimumSectionBytes) {
                ResetSection(section);
                return length;
            }
            continue;
        }

        complete = true;
        return consumed;
    }

    return consumed;
}

bool SectionCrcValid(const MpegtsSection& section) {
    U32 crc = kCrcInitial;
    for (U64 index = 0; index < section.expectedLength; ++index) {
        crc ^= static_cast<U32>(section.bytes[index]) << 24;
        for (U32 bit = 0; bit < 8; ++bit) {
            crc = (crc & kCrcTopBit) ? ((crc << 1) ^ kCrcPolynomial) : (crc << 1);
        }
    }

    return crc == 0;
}

}  // namespace

Result MpegtsDeframerImpl::validate() {
    const auto& config = *candidate();

    U64 streamBytes = 0;
    if (config.packetsPerTick == 0 || !detail::CheckedMultiply(config.packetsPerTick, kPacketBytes, streamBytes)) {
        JST_ERROR("[MODULE_MPEGTS_DEFRAMER] Packets per tick ({}) must be above zero and fit in memory.",
                  config.packetsPerTick);
        return Result::ERROR;
    }

    if (!inputs().contains("payload") || !inputs().contains("valid")) {
        return Result::SUCCESS;
    }

    const Tensor& payloadTensor = inputs().at("payload").tensor;
    const Tensor& validTensor = inputs().at("valid").tensor;
    if (!payloadTensor.validShape() || payloadTensor.size() == 0 ||
        !validTensor.validShape() || validTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (payloadTensor.rank() != 2) {
        JST_ERROR("[MODULE_MPEGTS_DEFRAMER] Input 'payload' must have rank 2 ({}).", payloadTensor.rank());
        return Result::ERROR;
    }

    const U64 candidateRowBytes = payloadTensor.shape(1);
    if (candidateRowBytes != kPacketBytes && candidateRowBytes != kUnsyncedPacketBytes) {
        JST_ERROR("[MODULE_MPEGTS_DEFRAMER] Input 'payload' rows must be {} or {} bytes ({}).",
                  kUnsyncedPacketBytes, kPacketBytes, candidateRowBytes);
        return Result::ERROR;
    }

    if (validTensor.shape() != Shape{payloadTensor.shape(0)}) {
        JST_ERROR("[MODULE_MPEGTS_DEFRAMER] Input 'valid' shape {} must be [{}].",
                  validTensor.shape(), payloadTensor.shape(0));
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result MpegtsDeframerImpl::define() {
    JST_CHECK(defineInterfaceInput("payload"));
    JST_CHECK(defineInterfaceInput("valid"));
    JST_CHECK(defineInterfaceOutput("stream"));

    JST_CHECK(defineReadout("totalPackets", [this]() -> std::any { return totalPackets.get(); }));
    JST_CHECK(defineReadout("validPackets", [this]() -> std::any { return validPackets.get(); }));
    JST_CHECK(defineReadout("droppedPackets", [this]() -> std::any { return droppedPackets.get(); }));
    JST_CHECK(defineReadout("programTable", [this]() -> std::any { return programTable.get(); }));

    return Result::SUCCESS;
}

Result MpegtsDeframerImpl::create() {
    payload = inputs().at("payload").tensor;
    valid = inputs().at("valid").tensor;
    rowCount = payload.shape(0);
    rowBytes = payload.shape(1);
    insertsSync = rowBytes == kUnsyncedPacketBytes;

    JST_CHECK(pendingPackets.resize(std::max(kMaxPendingPackets, rowCount + packetsPerTick) * kPacketBytes));
    ResetSection(patSection);
    ResetSection(psipSection);
    patSection.bytes.reserve(kMaxSectionBytes);
    psipSection.bytes.reserve(kMaxSectionBytes);
    pmtSections.clear();
    programs.clear();
    programListVersion = 0;
    transportStreamId.reset();
    state = std::make_shared<MpegtsDeframerState>();
    totalCount = 0;
    validCount = 0;
    publishCounters();
    publishPrograms();

    JST_CHECK(stream.create(device(), DataType::U8, {packetsPerTick * kPacketBytes}));
    JST_CHECK(stream.propagateAttributes(payload));
    JST_CHECK(stream.removeAttribute("packetCount"));
    JST_CHECK(stream.removeAttribute("sampleAxis"));
    JST_CHECK(stream.removeAttribute("batchAxis"));
    JST_CHECK(stream.removeAttribute("channelAxis"));
    JST_CHECK(stream.setDerivedAttribute("programList", [state = state]() -> std::any {
        return state->programList.get();
    }));
    writeNullPackets(0);
    outputs()["stream"].produced(name(), "stream", stream);

    return Result::SUCCESS;
}

Result MpegtsDeframerImpl::readActiveCount(U64& activeCount) const {
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(payload, "packetCount", packetCount));
    activeCount = packetCount.has_value() ? std::min(*packetCount, rowCount) : rowCount;

    return Result::SUCCESS;
}

void MpegtsDeframerImpl::writeNullPackets(const U64 firstPacket) {
    U8* bytes = stream.data<U8>();
    for (U64 packet = firstPacket; packet < packetsPerTick; ++packet) {
        U8* target = bytes + packet * kPacketBytes;
        std::copy(kNullPacketHeader.begin(), kNullPacketHeader.end(), target);
        std::fill(target + kNullPacketHeader.size(), target + kPacketBytes, kStuffingByte);
    }
}

void MpegtsDeframerImpl::publishCounters() {
    totalPackets.publish(totalCount);
    validPackets.publish(validCount);
    droppedPackets.publish(pendingPackets.statistics().overwrittenElements / kPacketBytes);
}

void MpegtsDeframerImpl::inspectPacket(const U8* packet) {
    if (packet[0] != kSyncByte || (packet[1] & kTransportErrorBit) != 0) {
        return;
    }

    const U16 pid = static_cast<U16>((static_cast<U16>(packet[1] & kPidHighMask) << 8) | packet[2]);
    const bool pmtPid = pid != kPatPid && std::any_of(programs.begin(), programs.end(),
                                                        [pid](const MpegtsProgramEntry& entry) {
                                                            return entry.mapPid == pid;
                                                        });
    if (pid != kPatPid && pid != kPsipPid && !pmtPid) {
        return;
    }

    const U8 adaptationControl = (packet[3] >> 4) & 0x03;
    if (adaptationControl == 0 || adaptationControl == kAdaptationOnly) {
        return;
    }

    U64 offset = kHeaderBytes;
    if (adaptationControl == kAdaptationAndPayload) {
        offset += 1 + packet[kHeaderBytes];
    }
    if (offset >= kPacketBytes) {
        return;
    }

    MpegtsSection& section = (pid == kPatPid) ? patSection : (pid == kPsipPid) ? psipSection : pmtSections[pid];
    const U8* data = packet + offset;
    const U64 length = kPacketBytes - offset;
    const auto finish = [&]() {
        if (SectionCrcValid(section)) {
            if (pid == kPatPid) {
                parsePat(section);
            } else if (pid == kPsipPid) {
                parseTvct(section);
            } else {
                parsePmt(section, pid);
            }
        }
        ResetSection(section);
    };

    bool complete = false;
    if ((packet[1] & kUnitStartBit) == 0) {
        if (!section.bytes.empty()) {
            AppendSection(section, data, length, complete);
            if (complete) {
                finish();
            }
        }
        return;
    }

    const U64 pointer = data[0];
    if (1 + pointer > length) {
        ResetSection(section);
        return;
    }
    if (!section.bytes.empty()) {
        AppendSection(section, data + 1, pointer, complete);
        if (complete) {
            finish();
        }
        ResetSection(section);
    }

    U64 position = 1 + pointer;
    while (position < length && data[position] != kStuffingByte) {
        position += AppendSection(section, data + position, length - position, complete);
        if (!complete) {
            return;
        }
        finish();
    }
}

MpegtsProgramEntry& MpegtsDeframerImpl::findProgram(const U16 number, bool& changed) {
    auto program = std::find_if(programs.begin(), programs.end(),
                                [number](const MpegtsProgramEntry& entry) { return entry.number == number; });
    if (program != programs.end()) {
        return *program;
    }

    changed = true;
    programs.push_back({.number = number});
    return programs.back();
}

void MpegtsDeframerImpl::parsePat(const MpegtsSection& section) {
    const U8* bytes = section.bytes.data();
    if (bytes[0] != kPatTableId) {
        return;
    }

    const U16 streamId = ReadU16(bytes + kTransportStreamIdOffset);
    bool changed = false;
    if (transportStreamId.has_value() && *transportStreamId != streamId && !programs.empty()) {
        programs.clear();
        changed = true;
    }
    transportStreamId = streamId;

    const U64 end = section.expectedLength - kCrcBytes;
    const bool complete = (bytes[kCurrentNextOffset] & kCurrentNextBit) != 0 &&
                          bytes[kSectionNumberOffset] == 0 && bytes[kLastSectionNumberOffset] == 0;
    if (complete) {
        const auto removed = std::remove_if(programs.begin(), programs.end(), [&](const MpegtsProgramEntry& program) {
            for (U64 position = kPatEntriesOffset; position + kPatEntryBytes <= end; position += kPatEntryBytes) {
                if (ReadU16(bytes + position) == program.number) {
                    return false;
                }
            }
            return true;
        });
        if (removed != programs.end()) {
            programs.erase(removed, programs.end());
            changed = true;
        }
    }

    for (U64 position = kPatEntriesOffset; position + kPatEntryBytes <= end; position += kPatEntryBytes) {
        const U16 number = ReadU16(bytes + position);
        if (number == 0) {
            continue;
        }
        MpegtsProgramEntry& program = findProgram(number, changed);
        const U16 mapPid = ReadU16(bytes + position + 2) & kPidMask;
        if (program.mapPid != mapPid) {
            program.mapPid = mapPid;
            program.pcrPid = 0;
            program.elementaryPids.clear();
            changed = true;
        }
    }

    if (changed) {
        publishPrograms();
    }
}

void MpegtsDeframerImpl::parseTvct(const MpegtsSection& section) {
    const U8* bytes = section.bytes.data();
    if (bytes[0] != kTvctTableId || section.expectedLength <= kTvctChannelsOffset + kCrcBytes) {
        return;
    }

    bool changed = false;
    const U64 end = section.expectedLength - kCrcBytes;
    const U64 channelCount = bytes[kTvctChannelCountOffset];
    U64 position = kTvctChannelsOffset;
    for (U64 channel = 0; channel < channelCount && position + kTvctChannelBytes <= end; ++channel) {
        const U8* entry = bytes + position;

        std::string shortName;
        for (U64 character = 0; character < kShortNameCharacters; ++character) {
            const U16 code = ReadU16(entry + 2 * character);
            if (code == 0) {
                break;
            }
            if (code < kFirstPrintable) {
                continue;
            }
            if (code < kUtf8TwoByteLimit) {
                shortName.push_back(static_cast<char>(code));
            } else if (code < kUtf8ThreeByteLimit) {
                shortName.push_back(static_cast<char>(0xC0 | (code >> 6)));
                shortName.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
                shortName.push_back(static_cast<char>(0xE0 | (code >> 12)));
                shortName.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                shortName.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
        }
        while (!shortName.empty() && shortName.back() == ' ') {
            shortName.pop_back();
        }

        const U16 majorChannel = static_cast<U16>(((entry[kMajorChannelOffset] & 0x0F) << 6) |
                                                  (entry[kMinorChannelOffset] >> 2));
        const U16 minorChannel = static_cast<U16>(((entry[kMinorChannelOffset] & 0x03) << 8) |
                                                  entry[kMinorChannelOffset + 1]);
        const U16 number = ReadU16(entry + kProgramNumberOffset);
        const U64 descriptorsLength = (static_cast<U64>(entry[kDescriptorsLengthOffset] & 0x03) << 8) |
                                      entry[kDescriptorsLengthOffset + 1];
        if (position + kTvctChannelBytes + descriptorsLength > end) {
            break;
        }
        position += kTvctChannelBytes + descriptorsLength;

        if (number == 0 || number == kAnalogProgramNumber) {
            continue;
        }
        if (transportStreamId.has_value() && ReadU16(entry + kChannelTsidOffset) != *transportStreamId) {
            continue;
        }

        MpegtsProgramEntry& program = findProgram(number, changed);
        if (program.majorChannel != majorChannel || program.minorChannel != minorChannel) {
            program.majorChannel = majorChannel;
            program.minorChannel = minorChannel;
            changed = true;
        }
        if (!shortName.empty() && program.shortName != shortName) {
            program.shortName = shortName;
            changed = true;
        }
    }

    if (changed) {
        publishPrograms();
    }
}

void MpegtsDeframerImpl::parsePmt(const MpegtsSection& section, const U16 pid) {
    const U8* bytes = section.bytes.data();
    const U64 end = section.expectedLength - kCrcBytes;
    if (bytes[0] != kPmtTableId || end < kPmtStreamsOffset) {
        return;
    }

    const U16 number = ReadU16(bytes + kPmtProgramNumberOffset);
    auto program = std::find_if(programs.begin(), programs.end(), [&](const MpegtsProgramEntry& entry) {
        return entry.number == number && entry.mapPid == pid;
    });
    if (program == programs.end()) {
        return;
    }

    const U16 pcrPid = ReadU16(bytes + kPmtPcrPidOffset) & kPidMask;
    U64 position = kPmtStreamsOffset + (ReadU16(bytes + kPmtInfoLengthOffset) & kInfoLengthMask);
    std::vector<U16> elementaryPids;
    while (position + kPmtStreamHeaderBytes <= end) {
        const U64 infoLength = ReadU16(bytes + position + 3) & kInfoLengthMask;
        if (position + kPmtStreamHeaderBytes + infoLength > end) {
            break;
        }
        elementaryPids.push_back(ReadU16(bytes + position + 1) & kPidMask);
        position += kPmtStreamHeaderBytes + infoLength;
    }

    if (program->pcrPid != pcrPid || program->elementaryPids != elementaryPids) {
        program->pcrPid = pcrPid;
        program->elementaryPids = std::move(elementaryPids);
        publishPrograms();
    }
}

void MpegtsDeframerImpl::publishPrograms() {
    std::sort(programs.begin(), programs.end(), [](const MpegtsProgramEntry& a, const MpegtsProgramEntry& b) {
        if (a.majorChannel != b.majorChannel) {
            return a.majorChannel < b.majorChannel;
        }
        if (a.minorChannel != b.minorChannel) {
            return a.minorChannel < b.minorChannel;
        }
        return a.number < b.number;
    });

    const std::vector<std::string> columns = {"Program", "Channel", "Name"};
    std::vector<std::vector<std::string>> rows;
    Parser::Sequence entries;
    for (const auto& program : programs) {
        rows.push_back({jst::fmt::format("{}", program.number),
                        program.majorChannel > 0
                            ? jst::fmt::format("{}.{}", program.majorChannel, program.minorChannel)
                            : std::string("-"),
                        program.shortName.empty() ? std::string("-") : program.shortName});
        entries.emplace_back(Parser::Map{
            {"number", U64{program.number}},
            {"mapPid", U64{program.mapPid}},
            {"pcrPid", U64{program.pcrPid}},
            {"elementaryPids", std::vector<U64>(program.elementaryPids.begin(), program.elementaryPids.end())},
            {"majorChannel", U64{program.majorChannel}},
            {"minorChannel", U64{program.minorChannel}},
            {"name", program.shortName},
        });
    }

    Parser::Map table;
    (void)Parser::Serialize(table, "columns", columns);
    (void)Parser::Serialize(table, "rows", rows);
    programTable.publish(std::move(table));
    if (state) {
        state->programList.publish(Parser::Map{
            {"version", ++programListVersion},
            {"programs", std::move(entries)},
        });
    }
}

}  // namespace Jetstream::Modules
