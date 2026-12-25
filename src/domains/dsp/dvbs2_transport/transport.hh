#ifndef JETSTREAM_DOMAINS_DSP_DVBS2_TRANSPORT_TRANSPORT_HH
#define JETSTREAM_DOMAINS_DSP_DVBS2_TRANSPORT_TRANSPORT_HH

#include <algorithm>
#include <array>
#include <span>

#include "jetstream/types.hh"

namespace Jetstream::detail::dvbs2 {

class Transport {
 public:
    static constexpr U64 kPacketBytes = 188;
    using Packet = std::array<U8, kPacketBytes>;

    struct Batch {
        U64 packetCount = 0;
        U64 crcFailures = 0;
        bool headerValid = false;
        bool discontinuity = false;
    };

    void reset() {
        collecting = false;
        filled = 0;
    }

    // The caller provides at least ceil(DFL bytes / 188) output packets.
    Batch push(std::span<const U8> frame, bool fecValid, std::span<Packet> output) {
        Batch batch;
        if (!fecValid || frame.size() < kHeaderBytes || Crc(frame.first(kHeaderBytes)) != 0 ||
            (frame[0] & kTransportFlagsMask) != kCcmSingleTransport || (frame[0] & 3) == 3 ||
            Read16(frame, 2) != kPacketBytes * 8 || frame[6] != kSyncByte) {
            reset();
            batch.discontinuity = true;
            return batch;
        }

        const U64 dataBits = Read16(frame, 4);
        const U64 syncDistanceBits = Read16(frame, 7);
        const U64 dataBytes = dataBits / 8;
        const bool noPacketStart = syncDistanceBits == kNoPacketStart;
        const U64 prefix = noPacketStart ? dataBytes : syncDistanceBits / 8;
        if (dataBits % 8 != 0 || dataBytes > frame.size() - kHeaderBytes ||
            (!noPacketStart && (syncDistanceBits % 8 != 0 || prefix >= dataBytes || prefix >= kPacketBytes)) ||
            (noPacketStart && dataBytes >= kPacketBytes) ||
            output.size() < (dataBytes + kPacketBytes - 1) / kPacketBytes) {
            reset();
            batch.discontinuity = true;
            return batch;
        }

        batch.headerValid = true;
        const auto data = frame.subspan(kHeaderBytes, dataBytes);
        if (collecting) {
            const U64 remaining = kPacketBytes - filled;
            if ((!noPacketStart && prefix != remaining) || (noPacketStart && prefix > remaining)) {
                reset();
                batch.discontinuity = true;
            } else {
                append(data.first(prefix));
            }
        }
        if (noPacketStart) {
            return batch;
        }

        for (U64 offset = prefix; offset < dataBytes; offset += kPacketBytes) {
            if (collecting) {
                if (Crc(std::span(packet).subspan(1)) == data[offset]) {
                    output[batch.packetCount++] = packet;
                } else {
                    ++batch.crcFailures;
                }
            }
            packet[0] = kSyncByte;
            filled = 1;
            collecting = true;
            append(data.subspan(offset + 1, std::min(kPacketBytes - 1, dataBytes - offset - 1)));
        }

        return batch;
    }

 private:
    static constexpr U64 kHeaderBytes = 10;
    static constexpr U64 kNoPacketStart = 0xFFFF;
    static constexpr U8 kSyncByte = 0x47;
    static constexpr U8 kTransportFlagsMask = 0xFC;
    static constexpr U8 kCcmSingleTransport = 0xF0;
    static constexpr U8 kCrcPolynomial = 0xD5;

    static U64 Read16(std::span<const U8> frame, U64 offset) {
        return (U64{frame[offset]} << 8) | frame[offset + 1];
    }

    static U8 Crc(std::span<const U8> bytes) {
        U8 state = 0;
        for (const U8 byte : bytes) {
            state ^= byte;
            for (U64 bit = 0; bit < 8; ++bit) {
                state = static_cast<U8>((state << 1) ^ ((state & 0x80) ? kCrcPolynomial : 0));
            }
        }

        return state;
    }

    void append(std::span<const U8> bytes) {
        std::copy(bytes.begin(), bytes.end(), packet.begin() + filled);
        filled += bytes.size();
    }

    Packet packet{};
    U64 filled = 0;
    bool collecting = false;
};

}  // namespace Jetstream::detail::dvbs2

#endif  // JETSTREAM_DOMAINS_DSP_DVBS2_TRANSPORT_TRANSPORT_HH
