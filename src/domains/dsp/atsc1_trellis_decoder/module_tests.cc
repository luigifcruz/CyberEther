#include <catch2/catch_test_macros.hpp>

#include <any>
#include <array>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/runtime.hh"
#include "jetstream/domains/dsp/atsc1_trellis_decoder/module.hh"

using namespace Jetstream;

namespace {

constexpr U64 kEncoders = 12;
constexpr U64 kSegmentSymbols = 832;
constexpr U64 kDataSymbols = 828;
constexpr U64 kSyncSymbols = 4;
constexpr U64 kCodewordBytes = 207;
constexpr U64 kGroupSegments = 12;
constexpr U64 kGroupBytes = kGroupSegments * kCodewordBytes;
constexpr U64 kEncoderShift = 4;
constexpr U64 kShiftBits = 3;
constexpr U64 kShiftMask = (1u << kShiftBits) - 1;
constexpr F32 kSyncLevel = 5.0f;
constexpr F32 kNoiseLevel = 0.4f;

constexpr std::array<U8, 32> kNextState = {
    0, 1, 4, 5, 2, 3, 6, 7, 1, 0, 5, 4, 3, 2, 7, 6,
    4, 5, 0, 1, 6, 7, 2, 3, 5, 4, 1, 0, 7, 6, 3, 2,
};

constexpr std::array<U8, 32> kOutputSymbol = {
    0, 2, 4, 6, 1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7,
    4, 6, 0, 2, 5, 7, 1, 3, 4, 6, 0, 2, 5, 7, 1, 3,
};

struct SymbolMap {
    std::array<std::array<U64, kDataSymbols>, kEncoders> symbols = {};
    std::array<std::array<U64, kDataSymbols>, kEncoders> dibits = {};
};

SymbolMap BuildSymbolMap() {
    SymbolMap map;
    std::array<U64, kEncoders> encoderBytes = {};
    std::array<U64, kEncoders> encoderCounts = {};
    U64 encoder = kEncoders - kEncoderShift;
    bool skipShift = false;
    U64 symbolPosition = 0;
    U64 nextSegment = 0;

    for (U64 chunk = 0; chunk < kGroupBytes; chunk += kEncoders) {
        if (symbolPosition >= nextSegment) {
            encoder = (encoder + kEncoderShift) % kEncoders;
            skipShift = true;
        }
        for (U64 index = 0; index < kEncoders; ++index) {
            encoderBytes[encoder] = chunk + index;
            encoder = (encoder + 1) % kEncoders;
        }
        for (U64 dibit = 0; dibit < 4; ++dibit) {
            const U64 shift = (3 - dibit) * 2;
            if (symbolPosition >= nextSegment) {
                symbolPosition += kSyncSymbols;
                nextSegment = symbolPosition + kDataSymbols;
                if (!skipShift) {
                    encoder = (encoder + kEncoderShift) % kEncoders;
                }
                skipShift = false;
            }
            for (U64 index = 0; index < kEncoders; ++index) {
                const U64 slot = encoderCounts[encoder]++;
                map.symbols[encoder][slot] = symbolPosition++;
                map.dibits[encoder][slot] = (encoderBytes[encoder] << kShiftBits) | shift;
                encoder = (encoder + 1) % kEncoders;
            }
        }
    }

    return map;
}

struct EncodedStream {
    std::vector<U8> bytes;
    std::vector<F32> symbols;
};

EncodedStream EncodeGroups(const U64 groups, const U32 seed) {
    const SymbolMap map = BuildSymbolMap();
    std::mt19937 generator(seed);
    std::normal_distribution<F32> noise(0.0f, kNoiseLevel);
    std::array<U8, kEncoders> states = {};

    EncodedStream stream;
    stream.bytes.resize(groups * kGroupBytes);
    stream.symbols.resize(groups * kGroupSegments * kSegmentSymbols);
    for (U8& byte : stream.bytes) {
        byte = static_cast<U8>(generator());
    }

    for (U64 group = 0; group < groups; ++group) {
        const U8* bytes = stream.bytes.data() + group * kGroupBytes;
        F32* symbols = stream.symbols.data() + group * kGroupSegments * kSegmentSymbols;
        for (U64 segment = 0; segment < kGroupSegments; ++segment) {
            F32* sync = symbols + segment * kSegmentSymbols;
            sync[0] = kSyncLevel;
            sync[1] = -kSyncLevel;
            sync[2] = -kSyncLevel;
            sync[3] = kSyncLevel;
        }
        for (U64 encoder = 0; encoder < kEncoders; ++encoder) {
            for (U64 slot = 0; slot < kDataSymbols; ++slot) {
                const U64 target = map.dibits[encoder][slot];
                const U8 dibit = (bytes[target >> kShiftBits] >> (target & kShiftMask)) & 0x03;
                const U64 branch = states[encoder] * 4 + dibit;
                symbols[map.symbols[encoder][slot]] =
                    static_cast<F32>(2 * kOutputSymbol[branch]) - 7.0f + noise(generator);
                states[encoder] = kNextState[branch];
            }
        }
    }

    return stream;
}

struct TrellisRun {
    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;
    Tensor segments;
};

TrellisRun StartTrellis(const Registry::ModuleRegistration& impl, const U64 rows) {
    TrellisRun run;
    REQUIRE(run.segments.create(DeviceType::CPU, DataType::F32, {rows, kSegmentSymbols}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["segments"].requested("test", "segments");
    inputs["segments"].tensor = run.segments;

    REQUIRE(Registry::BuildModule("atsc1_trellis_decoder", impl.device, impl.runtime,
                                  impl.provider, run.module) == Result::SUCCESS);
    REQUIRE(run.module->create("test", Modules::Atsc1TrellisDecoder{}, inputs) == Result::SUCCESS);

    run.runtime = std::make_unique<Runtime>("test", impl.device, impl.runtime);
    REQUIRE(run.runtime->create({{"test", run.module}}) == Result::SUCCESS);

    return run;
}

void FeedSegments(TrellisRun& run, const EncodedStream& stream, const U64 firstSegment, const U64 count,
                  const I64 firstFieldSegment) {
    std::copy(stream.symbols.begin() + static_cast<std::ptrdiff_t>(firstSegment * kSegmentSymbols),
              stream.symbols.begin() + static_cast<std::ptrdiff_t>((firstSegment + count) * kSegmentSymbols),
              run.segments.data<F32>());
    REQUIRE(run.segments.setAttribute("segmentCount", count) == Result::SUCCESS);
    REQUIRE(run.segments.setAttribute("firstFieldSegment", firstFieldSegment) == Result::SUCCESS);

    std::unordered_set<std::string> skippedModules;
    std::unordered_set<std::string> stalledModules;
    std::unordered_set<std::string> failedModules;
    REQUIRE(run.runtime->compute({}, skippedModules, stalledModules, failedModules) == Result::SUCCESS);
}

void RequireCodewords(const Tensor& codewords, const EncodedStream& stream, const U64 firstPacket, const U64 count) {
    for (U64 row = 0; row < count; ++row) {
        for (U64 byte = 0; byte < kCodewordBytes; ++byte) {
            REQUIRE(codewords.at<U8>(row, byte) == stream.bytes[(firstPacket + row) * kCodewordBytes + byte]);
        }
    }
}

void StopTrellis(TrellisRun& run) {
    REQUIRE(run.runtime->destroy() == Result::SUCCESS);
    REQUIRE(run.module->destroy() == Result::SUCCESS);
}

void RequireTrellisValidationError(const Tensor& segments) {
    TensorMap inputs;
    inputs["segments"].requested("test", "segments");
    inputs["segments"].tensor = segments;

    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("atsc1_trellis_decoder", DeviceType::CPU, RuntimeType::NATIVE,
                                  "generic", module) == Result::SUCCESS);
    REQUIRE(module->create("test", Modules::Atsc1TrellisDecoder{}, inputs) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

}  // namespace

TEST_CASE("Atsc1TrellisDecoder - Noisy trellis symbols decode to the sent bytes", "[modules][atsc1_trellis_decoder][decode]") {
    auto implementations = Registry::ListAvailableModules("atsc1_trellis_decoder");
    REQUIRE(!implementations.empty());

    constexpr U64 kGroups = 6;
    const EncodedStream stream = EncodeGroups(kGroups, 21);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TrellisRun run = StartTrellis(impl, kGroups * kGroupSegments);
            FeedSegments(run, stream, 0, kGroups * kGroupSegments, 0);

            const Tensor& codewords = run.module->outputs().at("codewords").tensor;
            REQUIRE(codewords.shape() == Shape{(kGroups + 1) * kGroupSegments, kCodewordBytes});
            REQUIRE(std::any_cast<U64>(codewords.attribute("packetCount")) == (kGroups - 1) * kGroupSegments);
            REQUIRE(std::any_cast<I64>(codewords.attribute("firstFieldPacket")) == 0);
            RequireCodewords(codewords, stream, 0, (kGroups - 1) * kGroupSegments);

            StopTrellis(run);
        }
    }
}

TEST_CASE("Atsc1TrellisDecoder - Groups split across buffers keep decoding", "[modules][atsc1_trellis_decoder][stream]") {
    auto implementations = Registry::ListAvailableModules("atsc1_trellis_decoder");
    REQUIRE(!implementations.empty());

    constexpr U64 kGroups = 6;
    constexpr U64 kRows = 42;
    constexpr U64 kFirstRows = 30;
    const EncodedStream stream = EncodeGroups(kGroups, 33);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TrellisRun run = StartTrellis(impl, kRows);
            const Tensor& codewords = run.module->outputs().at("codewords").tensor;

            FeedSegments(run, stream, 0, kFirstRows, 0);
            REQUIRE(std::any_cast<U64>(codewords.attribute("packetCount")) == kGroupSegments);
            REQUIRE(std::any_cast<I64>(codewords.attribute("firstFieldPacket")) == 0);
            RequireCodewords(codewords, stream, 0, kGroupSegments);

            FeedSegments(run, stream, kFirstRows, kRows, -1);
            REQUIRE(std::any_cast<U64>(codewords.attribute("packetCount")) == 4 * kGroupSegments);
            REQUIRE(std::any_cast<I64>(codewords.attribute("firstFieldPacket")) == -1);
            RequireCodewords(codewords, stream, kGroupSegments, 4 * kGroupSegments);

            StopTrellis(run);
        }
    }
}

TEST_CASE("Atsc1TrellisDecoder - Validation rejects invalid shapes", "[modules][atsc1_trellis_decoder][validation]") {
    Tensor flat;
    REQUIRE(flat.create(DeviceType::CPU, DataType::F32, {kSegmentSymbols * 2}) == Result::SUCCESS);
    RequireTrellisValidationError(flat);

    Tensor narrow;
    REQUIRE(narrow.create(DeviceType::CPU, DataType::F32, {12, kSegmentSymbols - 1}) == Result::SUCCESS);
    RequireTrellisValidationError(narrow);

    Tensor complexSegments;
    REQUIRE(complexSegments.create(DeviceType::CPU, DataType::CF32, {12, kSegmentSymbols}) == Result::SUCCESS);
    RequireTrellisValidationError(complexSegments);
}
