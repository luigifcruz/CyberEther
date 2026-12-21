#include <algorithm>
#include <any>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "jetstream/domains/dsp/bch_decoder/module.hh"
#include "jetstream/domains/dsp/deinterleaver/module.hh"
#include "jetstream/domains/dsp/dvbs2_transport/module.hh"
#include "jetstream/domains/dsp/ldpc_decoder/module.hh"
#include "jetstream/domains/dsp/soft_demapper/module.hh"
#include "jetstream/testing.hh"

#include "jetstream/detail/dvbs2_profile.hh"
#include "../../../src/domains/dsp/dvbs2_transport/transport.hh"

using namespace Jetstream;
using namespace Jetstream::detail::dvbs2;

namespace {

std::vector<U8> ReadBytes(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    REQUIRE(stream.good());
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void RequirePackedBits(std::span<const U8> unpacked, const Tensor& packed) {
    REQUIRE(unpacked.size() == packed.size() * 8);
    const auto* bytes = packed.data<U8>();
    bool equal = true;
    for (U64 i = 0; i < packed.size(); ++i) {
        U8 byte = 0;
        for (U64 bit = 0; bit < 8; ++bit) {
            byte = static_cast<U8>(byte * 2 + unpacked[8 * i + bit]);
        }
        equal &= byte == bytes[i];
    }
    REQUIRE(equal);
}

}  // namespace

TEST_CASE("DVB-S2 symbols decode to the complete independent TS ledger", "[dvbs2][backend]") {
    const char* const root = std::getenv("JETSTREAM_TEST_DVBS2_BACKEND");
    if (!root) {
        SKIP("Set JETSTREAM_TEST_DVBS2_BACKEND to the generated vector directory.");
    }

    constexpr std::array kRates{"1_4", "1_3", "2_5", "1_2", "3_5", "2_3", "3_4", "4_5", "5_6", "8_9", "9_10"};
    constexpr std::array<U64, 28> kRatesByModcod{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                               4, 5, 6, 8, 9, 10, 5, 6, 7, 8, 9, 10, 6, 7, 8, 9, 10};
    constexpr U64 kRows = 4;
    for (U64 modcod = 1; modcod <= kRatesByModcod.size(); ++modcod) {
        for (const bool shortFrame : {false, true}) {
            const auto profile = ResolveProfile(modcod, shortFrame, false);
            if (!profile) {
                continue;
            }
            const std::string size = shortFrame ? "short" : "normal";
            const std::string rate = kRates[kRatesByModcod[modcod - 1]];
            DYNAMIC_SECTION("MODCOD " << modcod << ' ' << size) {
                const auto directory = std::filesystem::path(root) / (std::to_string(modcod) + '-' + size);
                Tensor mapped;
                REQUIRE(mapped.create(DeviceType::CPU, DataType::CF32, {kRows, profile->dataSymbols()}) == Result::SUCCESS);
                std::ifstream symbols(directory / "mapped.cf32", std::ios::binary);
                const auto bytes = static_cast<std::streamsize>(mapped.size() * sizeof(CF32));
                REQUIRE(symbols.read(reinterpret_cast<char*>(mapped.data<CF32>()), bytes));
                REQUIRE(symbols.peek() == std::char_traits<char>::eof());

                TestContext demapper("soft_demapper", DeviceType::CPU, RuntimeType::NATIVE, "generic");
                TestContext deinterleaver("deinterleaver", DeviceType::CPU, RuntimeType::NATIVE, "generic");
                TestContext ldpc("ldpc_decoder", DeviceType::CPU, RuntimeType::NATIVE, "generic");
                TestContext bch("bch_decoder", DeviceType::CPU, RuntimeType::NATIVE, "generic");
                Modules::SoftDemapper demapperConfig;
                Modules::Deinterleaver deinterleaverConfig;
                if (profile->bitsPerSymbol == 2) {
                    demapperConfig.constellation = "dvbs2_qpsk";
                    deinterleaverConfig.mode = "passthrough";
                } else if (profile->bitsPerSymbol == 3) {
                    demapperConfig.constellation = "dvbs2_8psk";
                    deinterleaverConfig.mode = profile->reverseColumns ? "dvbs2_8psk_3_5" : "dvbs2_8psk";
                } else {
                    deinterleaverConfig.mode = profile->bitsPerSymbol == 4 ? "dvbs2_16apsk" : "dvbs2_32apsk";
                    demapperConfig.constellation = deinterleaverConfig.mode + '_' + rate;
                }
                demapperConfig.noiseVariance = 0.01f;
                demapper.setConfig(demapperConfig);
                demapper.setInput("cells", mapped);
                REQUIRE(demapper.run() == Result::SUCCESS);
                deinterleaver.setConfig(deinterleaverConfig);
                deinterleaver.setInput("buffer", demapper.output("llrs"));
                REQUIRE(deinterleaver.run() == Result::SUCCESS);
                auto& llrs = deinterleaver.output("buffer");
                const auto encoded = ReadBytes(directory / "ldpc.bits");
                REQUIRE(encoded.size() == llrs.size());
                bool equal = true;
                for (U64 i = 0; i < llrs.size(); ++i) {
                    equal &= (llrs.data<F32>()[i] < 0.0f) == (encoded[i] != 0);
                }
                REQUIRE(equal);

                Modules::LdpcDecoder ldpcConfig;
                ldpcConfig.profile = "dvbs2_" + size + '_' + rate;
                ldpc.setConfig(ldpcConfig);
                ldpc.setInput("llrs", llrs);
                REQUIRE(ldpc.run() == Result::SUCCESS);
                RequirePackedBits(ReadBytes(directory / "bch.bits"), ldpc.output("bits"));
                Modules::BchDecoder bchConfig;
                bchConfig.profile = shortFrame ? "dvbs2_short" : "dvbs2_normal_t" + std::to_string(profile->bchCorrectionLimit);
                bch.setConfig(bchConfig);
                bch.setInput("bits", ldpc.output("bits"));
                REQUIRE(bch.run() == Result::SUCCESS);
                const auto& payload = bch.output("payload");
                RequirePackedBits(ReadBytes(directory / "bb.bits"), payload);

                Transport transport;
                const U64 rowBytes = profile->bbFrameBits / 8;
                std::vector<Transport::Packet> packets((rowBytes + Transport::kPacketBytes - 1) / Transport::kPacketBytes);
                std::vector<U8> actual;
                for (U64 row = 0; row < kRows; ++row) {
                    REQUIRE(ldpc.output("failedChecks").at<U32>(row) == 0);
                    REQUIRE(bch.output("valid").at<U8>(row) == 1);
                    const auto batch = transport.push({payload.data<U8>() + row * rowBytes, rowBytes}, true, packets);
                    REQUIRE(batch.headerValid);
                    REQUIRE_FALSE(batch.discontinuity);
                    REQUIRE(batch.crcFailures == 0);
                    for (const auto& packet : std::span(packets).first(batch.packetCount)) {
                        actual.insert(actual.end(), packet.begin(), packet.end());
                    }
                }
                REQUIRE(actual == ReadBytes(directory / "transmitted.ts"));
            }
        }
    }
}

TEST_CASE("DVB-S2 delivers BCH-verified packets despite residual inner parity errors", "[dvbs2][backend]") {
    const auto* root = std::getenv("JETSTREAM_TEST_DVBS2_BACKEND");
    if (!root) {
        SKIP("Set JETSTREAM_TEST_DVBS2_BACKEND to the generated vector directory.");
    }
    constexpr U64 kRows = 4;
    constexpr U64 kModcod = 4;
    constexpr F32 kInformationReliability = 100.0f;
    constexpr F32 kParityReliability = 1.0f;
    const auto profile = ResolveProfile(kModcod, true, false).value();
    const auto directory = std::filesystem::path(root) / "4-short";
    const auto encoded = ReadBytes(directory / "ldpc.bits");
    const U64 wordBits = profile.fecFrameBits;
    REQUIRE(encoded.size() == kRows * wordBits);

    TestContext ldpc("ldpc_decoder", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    TestContext bch("bch_decoder", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    TestContext transport("dvbs2_transport", DeviceType::CPU, RuntimeType::NATIVE, "generic");
    Tensor llrs;
    REQUIRE(llrs.create(DeviceType::CPU, DataType::F32, {kRows, wordBits}) == Result::SUCCESS);
    for (U64 i = 0; i < encoded.size(); ++i) {
        const bool parity = i % wordBits >= profile.bchCodewordBits;
        const F32 magnitude = parity ? kParityReliability : kInformationReliability;
        llrs.data<F32>()[i] = (encoded[i] != parity) ? -magnitude : magnitude;
    }
    Modules::LdpcDecoder inner;
    inner.profile = "dvbs2_short_1_2";
    inner.maxIterations = 1;
    inner.scaleFactor = 0.01f;
    ldpc.setConfig(inner);
    ldpc.setInput("llrs", llrs);
    REQUIRE(ldpc.run() == Result::SUCCESS);
    for (U64 row = 0; row < kRows; ++row) {
        REQUIRE(ldpc.output("failedChecks").at<U32>(row) > 0);
    }

    Modules::BchDecoder outer;
    outer.profile = "dvbs2_short";
    bch.setConfig(outer);
    bch.setInput("bits", ldpc.output("bits"));
    REQUIRE(bch.run() == Result::SUCCESS);

    Tensor sequence;
    REQUIRE(sequence.create(DeviceType::CPU, DataType::U64, {kRows}) == Result::SUCCESS);
    for (U64 row = 0; row < kRows; ++row) {
        sequence.data<U64>()[row] = row;
    }
    transport.setConfig(Modules::Dvbs2Transport{});
    transport.setInput("payload", bch.output("payload"));
    transport.setInput("valid", bch.output("valid"));
    transport.setInput("sequence", sequence);
    REQUIRE(transport.run() == Result::SUCCESS);
    const auto expected = ReadBytes(directory / "transmitted.ts");
    const auto& stream = transport.output("stream");
    const auto count = std::any_cast<U64>(stream.attribute("byteCount"));
    REQUIRE(count == expected.size());
    REQUIRE(std::ranges::equal(std::span(stream.data<U8>(), count), expected));
}
