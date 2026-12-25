#include <algorithm>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../../src/domains/dsp/dvbs2_transport/transport.hh"

using namespace Jetstream;
using namespace Jetstream::detail::dvbs2;

namespace {

U8 Remainder(std::span<const U8> bytes) {
    std::vector<U8> bits;
    for (const U8 byte : bytes) {
        for (U64 bit = 0; bit < 8; ++bit) {
            bits.push_back((byte >> (7 - bit)) & 1);
        }
    }
    bits.resize(bits.size() + 8, 0);
    for (U64 i = 0; i + 8 < bits.size(); ++i) {
        if (bits[i] != 0) {
            for (const U64 offset : {0, 1, 2, 4, 6, 8}) {
                bits[i + offset] ^= 1;
            }
        }
    }
    U8 crc = 0;
    for (const U8 bit : std::span(bits).last(8)) {
        crc = static_cast<U8>(2 * crc + bit);
    }

    return crc;
}

Transport::Packet Packet(U8 seed) {
    Transport::Packet packet{};
    packet[0] = 0x47;
    for (U64 i = 1; i < packet.size(); ++i) {
        packet[i] = static_cast<U8>(seed * i + i * i);
    }

    return packet;
}

std::vector<U8> Frame(std::span<const U8> data, U64 syncDistance) {
    const U64 dataBits = 8 * data.size();
    std::vector<U8> frame{0xF1, 0, 0x05, 0xE0, static_cast<U8>(dataBits >> 8),
                          static_cast<U8>(dataBits), 0x47, static_cast<U8>(syncDistance >> 8),
                          static_cast<U8>(syncDistance)};
    frame.push_back(Remainder(frame));
    frame.insert(frame.end(), data.begin(), data.end());
    return frame;
}

}  // namespace

TEST_CASE("DVB-S2 transport validates the following CRC across BBFRAME boundaries", "[dvbs2][transport]") {
    constexpr U64 kPacketBytes = Transport::kPacketBytes;
    auto first = Packet(17);
    auto second = Packet(53);
    std::vector<U8> data(first.begin(), first.end());
    data[0] = 0;
    data.push_back(Remainder(std::span(first).subspan(1)));
    data.insert(data.end(), second.begin() + 1, second.end());
    data.push_back(Remainder(std::span(second).subspan(1)));

    Transport transport;
    std::array<Transport::Packet, 2> output{};
    const auto a = Frame(std::span(data).first(70), 0);
    const auto b = Frame(std::span(data).subspan(70, kPacketBytes - 70), 0xFFFF);
    auto c = Frame(std::span(data).subspan(kPacketBytes), 0);
    const auto partial = transport.push(a, true, output);
    REQUIRE(partial.headerValid);
    REQUIRE(partial.packetCount == 0);
    REQUIRE(transport.push(b, true, output).packetCount == 0);

    SECTION("following valid CRC emits both packets") {
        const auto complete = transport.push(c, true, output);
        REQUIRE(complete.packetCount == 2);
        REQUIRE(output[0] == first);
        REQUIRE(output[1] == second);
    }

    SECTION("bad packet CRC drops only the preceding packet") {
        c[10] ^= 1;
        const auto result = transport.push(c, true, output);
        REQUIRE(result.crcFailures == 1);
        REQUIRE(result.packetCount == 1);
        REQUIRE(output[0] == second);
    }

    SECTION("missing frame discards pending state") {
        REQUIRE(transport.push(b, false, output).discontinuity);
        const auto result = transport.push(c, true, output);
        REQUIRE(result.packetCount == 1);
        REQUIRE(output[0] == second);
    }

    SECTION("wrong sync distance discards pending state and reacquires") {
        std::vector<U8> misaligned{0xAA};
        misaligned.insert(misaligned.end(), data.begin() + kPacketBytes, data.end());
        const auto result = transport.push(Frame(misaligned, 8), true, output);
        REQUIRE(result.discontinuity);
        REQUIRE(result.packetCount == 1);
        REQUIRE(output[0] == second);
    }

    SECTION("invalid header invalidates later continuation") {
        c[9] ^= 1;
        const auto result = transport.push(c, true, output);
        REQUIRE_FALSE(result.headerValid);
        REQUIRE(result.discontinuity);
        REQUIRE(result.packetCount == 0);
        const auto recovered = transport.push(Frame(std::span(data).subspan(kPacketBytes), 0), true, output);
        REQUIRE(recovered.packetCount == 1);
        REQUIRE(output[0] == second);
    }
}
