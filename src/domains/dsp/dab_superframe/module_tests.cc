#include <catch2/catch_test_macros.hpp>

#include <any>
#include <array>
#include <memory>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/dab_superframe/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kRows = 4;
constexpr U64 kRowBytes = 1152;
constexpr U64 kBitrate = 48;
constexpr U64 kCodewords = kBitrate / 8;
constexpr U64 kFrameBytes = kCodewords * 24;
constexpr U64 kPayloadBytes = kCodewords * 110;
constexpr U64 kParityBytes = 10;
constexpr std::array<U64, 3> kUnitStarts = {6, 206, 406};

using Bytes = std::vector<U8>;

struct Field {
    std::array<U8, 512> exponent = {};
    std::array<U8, 256> logarithm = {};

    Field() {
        U32 value = 1;
        for (U64 power = 0; power < 255; ++power) {
            exponent[power] = exponent[power + 255] = static_cast<U8>(value);
            logarithm[value] = static_cast<U8>(power);
            value <<= 1;
            if (value & 0x100) {
                value ^= 0x11D;
            }
        }
    }

    U8 multiply(const U8 a, const U8 b) const {
        return (a == 0 || b == 0) ? 0 : exponent[logarithm[a] + logarithm[b]];
    }
};

Bytes EncodeReedSolomon(const Bytes& message) {
    static const Field field;
    Bytes generator = {1};
    for (U64 root = 0; root < kParityBytes; ++root) {
        Bytes next(generator.size() + 1, 0);
        for (U64 index = 0; index < generator.size(); ++index) {
            next[index] ^= generator[index];
            next[index + 1] ^= field.multiply(generator[index], field.exponent[root]);
        }
        generator = next;
    }

    Bytes remainder(kParityBytes, 0);
    for (const U8 symbol : message) {
        const U8 feedback = symbol ^ remainder[0];
        for (U64 index = 0; index + 1 < kParityBytes; ++index) {
            remainder[index] = remainder[index + 1] ^ field.multiply(feedback, generator[index + 1]);
        }
        remainder[kParityBytes - 1] = field.multiply(feedback, generator[kParityBytes]);
    }
    Bytes codeword = message;
    codeword.insert(codeword.end(), remainder.begin(), remainder.end());
    return codeword;
}

U16 Remainder(const U8* data, const U64 length, const U16 polynomial, U16 remainder) {
    for (U64 index = 0; index < length; ++index) {
        remainder ^= static_cast<U16>(data[index]) << 8;
        for (U64 bit = 0; bit < 8; ++bit) {
            remainder = (remainder & 0x8000u) ? static_cast<U16>((remainder << 1) ^ polynomial)
                                              : static_cast<U16>(remainder << 1);
        }
    }
    return remainder;
}

struct Superframe {
    std::vector<Bytes> frames;
    std::vector<Bytes> units;
};

Superframe MakeSuperframe(const U32 seed, const U64 corruptUnit) {
    std::mt19937 generator(seed);
    Bytes payload(kPayloadBytes, 0);
    payload[2] = 0x40 | 0x20 | 0x08;
    const U64 secondStart = kUnitStarts[1];
    const U64 thirdStart = kUnitStarts[2];
    payload[3] = static_cast<U8>(secondStart >> 4);
    payload[4] = static_cast<U8>(((secondStart & 0x0F) << 4) | (thirdStart >> 8));
    payload[5] = static_cast<U8>(thirdStart & 0xFF);

    Superframe superframe;
    for (U64 unit = 0; unit < kUnitStarts.size(); ++unit) {
        const U64 begin = kUnitStarts[unit];
        const U64 end = (unit + 1 < kUnitStarts.size()) ? kUnitStarts[unit + 1] : kPayloadBytes;
        for (U64 index = begin; index < end - 2; ++index) {
            payload[index] = static_cast<U8>(generator());
        }
        const U16 crc = static_cast<U16>(~Remainder(payload.data() + begin, end - 2 - begin, 0x1021, 0xFFFF));
        payload[end - 2] = static_cast<U8>(crc >> 8);
        payload[end - 1] = static_cast<U8>(crc);
        superframe.units.emplace_back(payload.begin() + static_cast<std::ptrdiff_t>(begin),
                                      payload.begin() + static_cast<std::ptrdiff_t>(end - 2));
        if (unit == corruptUnit) {
            payload[begin + 10] ^= 0x01;
        }
    }
    const U16 fireCode = Remainder(payload.data() + 2, 9, 0x782F, 0);
    payload[0] = static_cast<U8>(fireCode >> 8);
    payload[1] = static_cast<U8>(fireCode);

    Bytes interleaved(kCodewords * 120, 0);
    for (U64 column = 0; column < kCodewords; ++column) {
        Bytes message(110);
        for (U64 row = 0; row < 110; ++row) {
            message[row] = payload[row * kCodewords + column];
        }
        const Bytes codeword = EncodeReedSolomon(message);
        for (U64 row = 0; row < 120; ++row) {
            interleaved[row * kCodewords + column] = codeword[row];
        }
    }
    for (U64 frame = 0; frame < 5; ++frame) {
        superframe.frames.emplace_back(interleaved.begin() + static_cast<std::ptrdiff_t>(frame * kFrameBytes),
                                       interleaved.begin() + static_cast<std::ptrdiff_t>((frame + 1) * kFrameBytes));
    }
    return superframe;
}

struct BitReader {
    const Bytes& bytes;
    U64 position;

    U32 read(const U64 bits) {
        U32 value = 0;
        for (U64 bit = 0; bit < bits; ++bit, ++position) {
            value = (value << 1) | ((bytes[position / 8] >> (7 - position % 8)) & 1u);
        }
        return value;
    }
};

std::vector<Bytes> ParseLoas(const Bytes& stream) {
    std::vector<Bytes> units;
    U64 offset = 0;
    while (offset + 3 <= stream.size()) {
        BitReader header{stream, offset * 8};
        REQUIRE(header.read(11) == 0x2B7);
        const U64 length = header.read(13);
        Bytes mux(stream.begin() + static_cast<std::ptrdiff_t>(offset + 3),
                  stream.begin() + static_cast<std::ptrdiff_t>(offset + 3 + length));
        BitReader reader{mux, 0};
        REQUIRE(reader.read(1) == 0);
        REQUIRE(reader.read(1) == 0);
        REQUIRE(reader.read(1) == 1);
        REQUIRE(reader.read(6) == 0);
        REQUIRE(reader.read(4) == 0);
        REQUIRE(reader.read(3) == 0);
        REQUIRE(reader.read(5) == 29);
        REQUIRE(reader.read(4) == 6);
        REQUIRE(reader.read(4) == 1);
        REQUIRE(reader.read(4) == 3);
        REQUIRE(reader.read(5) == 2);
        REQUIRE(reader.read(3) == 4);
        REQUIRE(reader.read(3) == 0);
        REQUIRE(reader.read(8) == 0xFF);
        REQUIRE(reader.read(2) == 0);
        U64 unitLength = 0;
        U32 chunk = 0;
        do {
            chunk = reader.read(8);
            unitLength += chunk;
        } while (chunk == 255);
        Bytes unit(unitLength);
        for (U8& value : unit) {
            value = static_cast<U8>(reader.read(8));
        }
        units.push_back(unit);
        offset += 3 + length;
    }
    REQUIRE(offset == stream.size());
    return units;
}

Bytes EnergyDispersal(const U64 count) {
    Bytes sequence(count, 0);
    U16 state = 0x01FF;
    for (U8& value : sequence) {
        for (U64 bit = 0; bit < 8; ++bit) {
            const U16 feedback = ((state >> 8) ^ (state >> 4)) & 1u;
            value = static_cast<U8>((value << 1) | feedback);
            state = static_cast<U16>(((state << 1) | feedback) & 0x01FF);
        }
    }
    return sequence;
}

struct SuperframeRun {
    Tensor frames;
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;

    SuperframeRun(const Registry::ModuleRegistration& impl, const bool aacAudio, const U64 bitrate) {
        REQUIRE(frames.create(DeviceType::CPU, DataType::U8, {kRows, kRowBytes}) == Result::SUCCESS);
        REQUIRE(frames.setAttribute("bitCount", bitrate * 24) == Result::SUCCESS);
        REQUIRE(frames.setAttribute("bitrate", bitrate) == Result::SUCCESS);
        REQUIRE(frames.setAttribute("aacAudio", aacAudio) == Result::SUCCESS);
        REQUIRE(frames.setAttribute("packetCount", kRows) == Result::SUCCESS);

        TensorMap inputs;
        inputs["frames"].requested("test", "frames");
        inputs["frames"].tensor = frames;
        REQUIRE(Registry::BuildModule("dab_superframe", impl.device, impl.runtime, impl.provider, module) ==
                Result::SUCCESS);
        REQUIRE(module->create("test", Modules::DabSuperframe{}, inputs) == Result::SUCCESS);
        runtime = std::make_unique<Runtime>("test", impl.device, impl.runtime);
        REQUIRE(runtime->create({{"test", module}}) == Result::SUCCESS);
    }

    Bytes run(const std::vector<Bytes>& rows) {
        const Bytes dispersal = EnergyDispersal(kRowBytes);
        std::vector<Bytes> scrambled;
        for (const Bytes& row : rows) {
            Bytes frame = row;
            for (U64 index = 0; index < frame.size(); ++index) {
                frame[index] ^= dispersal[index];
            }
            scrambled.push_back(frame);
        }
        return runRaw(scrambled);
    }

    Bytes runRaw(const std::vector<Bytes>& rows) {
        for (U64 row = 0; row < kRows; ++row) {
            std::fill(frames.data<U8>() + row * kRowBytes, frames.data<U8>() + (row + 1) * kRowBytes, U8{0});
            std::copy(rows[row].begin(), rows[row].end(), frames.data<U8>() + row * kRowBytes);
        }
        std::unordered_set<std::string> skippedModules;
        std::unordered_set<std::string> stalledModules;
        std::unordered_set<std::string> failedModules;
        REQUIRE(runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
        REQUIRE(failedModules.empty());

        const Tensor& stream = module->outputs().at("stream").tensor;
        const U64 byteCount = std::any_cast<U64>(stream.attribute("byteCount"));
        return Bytes(stream.data<U8>(), stream.data<U8>() + byteCount);
    }

    template<typename T>
    T readout(const std::string& key) const {
        T value{};
        REQUIRE(module->readout(key, value) == Result::SUCCESS);
        return value;
    }
};

Bytes RandomFrame(std::mt19937& generator) {
    Bytes frame(kFrameBytes);
    for (U8& value : frame) {
        value = static_cast<U8>(generator());
    }
    return frame;
}

}  // namespace

TEST_CASE("DabSuperframe - DAB+ superframes sync, repair and frame their audio units",
          "[modules][dab_superframe][aac]") {
    const Superframe first = MakeSuperframe(1, kUnitStarts.size());
    Superframe second = MakeSuperframe(2, kUnitStarts.size());
    for (U64 error = 0; error < 5; ++error) {
        second.frames[error % 5][error * kCodewords % kFrameBytes] ^= 0xA5;
    }
    for (U64 error = 0; error < 3; ++error) {
        second.frames[2 + error][3 + error * kCodewords] ^= 0x3C;
    }

    std::mt19937 generator(3);
    std::vector<Bytes> sequence = {RandomFrame(generator), RandomFrame(generator)};
    sequence.insert(sequence.end(), first.frames.begin(), first.frames.end());
    sequence.insert(sequence.end(), second.frames.begin(), second.frames.end());
    while (sequence.size() % kRows != 0) {
        sequence.push_back(RandomFrame(generator));
    }

    for (const auto& impl : Registry::ListAvailableModules("dab_superframe")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            SuperframeRun run(impl, true, kBitrate);
            Bytes stream;
            for (U64 tick = 0; tick < sequence.size() / kRows; ++tick) {
                const std::vector<Bytes> rows(sequence.begin() + static_cast<std::ptrdiff_t>(tick * kRows),
                                              sequence.begin() + static_cast<std::ptrdiff_t>((tick + 1) * kRows));
                const Bytes chunk = run.run(rows);
                stream.insert(stream.end(), chunk.begin(), chunk.end());
            }

            const std::vector<Bytes> units = ParseLoas(stream);
            REQUIRE(units.size() == 6);
            for (U64 unit = 0; unit < 3; ++unit) {
                REQUIRE(units[unit] == first.units[unit]);
                REQUIRE(units[3 + unit] == second.units[unit]);
            }
            REQUIRE(run.readout<U64>("accessUnits") == 6);
            REQUIRE(run.readout<std::string>("audio") == "HE-AAC v2, 48 kHz, stereo");
        }
    }
}

TEST_CASE("DabSuperframe - An audio unit with a bad CRC is dropped", "[modules][dab_superframe][aac]") {
    const Superframe superframe = MakeSuperframe(4, 1);

    for (const auto& impl : Registry::ListAvailableModules("dab_superframe")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            SuperframeRun run(impl, true, kBitrate);
            std::mt19937 generator(5);
            Bytes stream = run.run({superframe.frames[0], superframe.frames[1], superframe.frames[2],
                                    superframe.frames[3]});
            const Bytes rest = run.run({superframe.frames[4], RandomFrame(generator), RandomFrame(generator),
                                        RandomFrame(generator)});
            stream.insert(stream.end(), rest.begin(), rest.end());

            const std::vector<Bytes> units = ParseLoas(stream);
            REQUIRE(units.size() == 2);
            REQUIRE(units[0] == superframe.units[0]);
            REQUIRE(units[1] == superframe.units[2]);
            REQUIRE(run.readout<U64>("failedUnits") >= 1);
        }
    }
}

TEST_CASE("DabSuperframe - MP2 frames pass straight through", "[modules][dab_superframe][mp2]") {
    constexpr U64 kMp2Bitrate = 128;
    constexpr U64 kMp2Bytes = kMp2Bitrate * 3;

    for (const auto& impl : Registry::ListAvailableModules("dab_superframe")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            SuperframeRun run(impl, false, kMp2Bitrate);
            std::vector<Bytes> rows;
            Bytes expected;
            for (U64 row = 0; row < kRows; ++row) {
                rows.emplace_back(kMp2Bytes, static_cast<U8>(0x10 + row));
                rows.back()[0] = 0xFF;
                expected.insert(expected.end(), rows.back().begin(), rows.back().end());
            }

            REQUIRE(run.run(rows) == expected);
            REQUIRE(run.readout<U64>("accessUnits") == kRows);
            REQUIRE(run.readout<std::string>("audio") == "MPEG Audio Layer II");
        }
    }
}

TEST_CASE("DabSuperframe - Captured MP2 frames lose their energy dispersal", "[modules][dab_superframe][mp2]") {
    const Bytes capturedHead = {0xF8, 0x42, 0xAA, 0x20};
    const Bytes mpegHead = {0xFF, 0xFC, 0x84, 0x44};
    const Bytes sequenceHead = {0x07, 0xBE, 0x2E, 0x64};

    for (const auto& impl : Registry::ListAvailableModules("dab_superframe")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            SuperframeRun run(impl, false, 128);
            Bytes first(kRowBytes, 0);
            std::copy(capturedHead.begin(), capturedHead.end(), first.begin());
            const Bytes stream = run.runRaw({first, Bytes(kRowBytes, 0), Bytes(kRowBytes, 0), Bytes(kRowBytes, 0)});

            REQUIRE(stream.size() == 4 * 384);
            for (U64 index = 0; index < mpegHead.size(); ++index) {
                REQUIRE(stream[index] == mpegHead[index]);
                REQUIRE(stream[384 + index] == sequenceHead[index]);
            }
        }
    }
}

TEST_CASE("DabSuperframe - Validation rejects invalid inputs", "[modules][dab_superframe][validation]") {
    for (const auto& impl : Registry::ListAvailableModules("dab_superframe")) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            const auto reject = [&impl](const Shape& framesShape, const DataType type) {
                Tensor frames;
                REQUIRE(frames.create(DeviceType::CPU, type, framesShape) == Result::SUCCESS);
                TensorMap inputs;
                inputs["frames"].requested("test", "frames");
                inputs["frames"].tensor = frames;

                std::shared_ptr<Module> module;
                REQUIRE(Registry::BuildModule("dab_superframe", impl.device, impl.runtime, impl.provider, module) ==
                        Result::SUCCESS);
                REQUIRE(module->create("test", Modules::DabSuperframe{}, inputs) == Result::ERROR);
                REQUIRE(module->state() == Module::State::ERRORED);
            };

            reject({kRows * kRowBytes}, DataType::U8);
            reject({kRows, kRowBytes}, DataType::F32);
        }
    }
}
