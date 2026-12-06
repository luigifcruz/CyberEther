#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/memory/attributes.hh>

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kLabelBytes = 16;
constexpr U64 kLabelFigBytes = 1 + 2 + kLabelBytes + 2;
constexpr U8 kEndMarker = 0xFF;
constexpr U16 kEnergyDispersalSeed = 0x01FF;
constexpr U16 kCrcInitial = 0xFFFF;
constexpr U16 kCrcPolynomial = 0x1021;
constexpr U64 kAudioDab = 0;
constexpr U64 kAudioDabPlus = 63;
constexpr U64 kCifCapacityUnits = 864;
constexpr U64 kEepOptionA = 0;
constexpr U64 kEepOptionB = 1;
constexpr std::array<U64, 4> kEepACapacityUnits = {12, 8, 6, 4};
constexpr std::array<U64, 4> kEepBCapacityUnits = {27, 21, 18, 15};
constexpr std::array<U64, 4> kEepBFirstVectors = {10, 6, 4, 2};
constexpr U64 kEepAUnitRate = 8;
constexpr U64 kEepBUnitRate = 32;

struct UepProfile {
    U64 sizeCu;
    U64 bitrate;
    U64 level;
    std::array<U64, 4> blocks;
    std::array<U64, 4> vectors;
};

constexpr std::array<UepProfile, 64> kUepProfiles = {{
    {16, 32, 5, {3, 4, 17, 0}, {5, 3, 2, 0}},
    {21, 32, 4, {3, 3, 18, 0}, {11, 6, 5, 0}},
    {24, 32, 3, {3, 4, 14, 3}, {15, 9, 6, 8}},
    {29, 32, 2, {3, 4, 14, 3}, {22, 13, 8, 13}},
    {35, 32, 1, {3, 5, 13, 3}, {24, 17, 12, 17}},
    {24, 48, 5, {4, 3, 26, 3}, {5, 4, 2, 3}},
    {29, 48, 4, {3, 4, 26, 3}, {9, 6, 4, 6}},
    {35, 48, 3, {3, 4, 26, 3}, {15, 10, 6, 9}},
    {42, 48, 2, {3, 4, 26, 3}, {24, 14, 8, 15}},
    {52, 48, 1, {3, 5, 25, 3}, {24, 18, 13, 18}},
    {29, 56, 5, {6, 10, 23, 3}, {5, 4, 2, 3}},
    {35, 56, 4, {6, 10, 23, 3}, {9, 6, 4, 5}},
    {42, 56, 3, {6, 12, 21, 3}, {16, 7, 6, 9}},
    {52, 56, 2, {6, 10, 23, 3}, {23, 13, 8, 13}},
    {32, 64, 5, {6, 9, 31, 2}, {5, 3, 2, 3}},
    {42, 64, 4, {6, 9, 33, 0}, {11, 6, 5, 0}},
    {48, 64, 3, {6, 12, 27, 3}, {16, 8, 6, 9}},
    {58, 64, 2, {6, 10, 29, 3}, {23, 13, 8, 13}},
    {70, 64, 1, {6, 11, 28, 3}, {24, 18, 12, 18}},
    {40, 80, 5, {6, 10, 41, 3}, {6, 3, 2, 3}},
    {52, 80, 4, {6, 10, 41, 3}, {11, 6, 5, 6}},
    {58, 80, 3, {6, 11, 40, 3}, {16, 8, 6, 7}},
    {70, 80, 2, {6, 10, 41, 3}, {23, 13, 8, 13}},
    {84, 80, 1, {6, 10, 41, 3}, {24, 17, 12, 18}},
    {48, 96, 5, {7, 9, 53, 3}, {5, 4, 2, 4}},
    {58, 96, 4, {7, 10, 52, 3}, {9, 6, 4, 6}},
    {70, 96, 3, {6, 12, 51, 3}, {16, 9, 6, 10}},
    {84, 96, 2, {6, 10, 53, 3}, {22, 12, 9, 12}},
    {104, 96, 1, {6, 13, 50, 3}, {24, 18, 13, 19}},
    {58, 112, 5, {14, 17, 50, 3}, {5, 4, 2, 5}},
    {70, 112, 4, {11, 21, 49, 3}, {9, 6, 4, 8}},
    {84, 112, 3, {11, 23, 47, 3}, {16, 8, 6, 9}},
    {104, 112, 2, {11, 21, 49, 3}, {23, 12, 9, 14}},
    {64, 128, 5, {12, 19, 62, 3}, {5, 3, 2, 4}},
    {84, 128, 4, {11, 21, 61, 3}, {11, 6, 5, 7}},
    {96, 128, 3, {11, 22, 60, 3}, {16, 9, 6, 10}},
    {116, 128, 2, {11, 21, 61, 3}, {22, 12, 9, 14}},
    {140, 128, 1, {11, 20, 62, 3}, {24, 17, 13, 19}},
    {80, 160, 5, {11, 19, 87, 3}, {5, 4, 2, 4}},
    {104, 160, 4, {11, 23, 83, 3}, {11, 6, 5, 9}},
    {116, 160, 3, {11, 24, 82, 3}, {16, 8, 6, 11}},
    {140, 160, 2, {11, 21, 85, 3}, {22, 11, 9, 13}},
    {168, 160, 1, {11, 22, 84, 3}, {24, 18, 12, 19}},
    {96, 192, 5, {11, 20, 110, 3}, {6, 4, 2, 5}},
    {116, 192, 4, {11, 22, 108, 3}, {10, 6, 4, 9}},
    {140, 192, 3, {11, 24, 106, 3}, {16, 10, 6, 11}},
    {168, 192, 2, {11, 20, 110, 3}, {22, 13, 9, 13}},
    {208, 192, 1, {11, 21, 109, 3}, {24, 20, 13, 24}},
    {116, 224, 5, {12, 22, 131, 3}, {8, 6, 2, 6}},
    {140, 224, 4, {12, 26, 127, 3}, {12, 8, 4, 11}},
    {168, 224, 3, {11, 20, 134, 3}, {16, 10, 7, 9}},
    {208, 224, 2, {11, 22, 132, 3}, {24, 16, 10, 15}},
    {232, 224, 1, {11, 24, 130, 3}, {24, 20, 12, 20}},
    {128, 256, 5, {11, 24, 154, 3}, {6, 5, 2, 5}},
    {168, 256, 4, {11, 24, 154, 3}, {12, 9, 5, 10}},
    {192, 256, 3, {11, 27, 151, 3}, {16, 10, 7, 10}},
    {232, 256, 2, {11, 22, 156, 3}, {24, 14, 10, 13}},
    {280, 256, 1, {11, 26, 152, 3}, {24, 19, 14, 18}},
    {160, 320, 5, {11, 26, 200, 3}, {8, 5, 2, 6}},
    {208, 320, 4, {11, 25, 201, 3}, {13, 9, 5, 10}},
    {280, 320, 2, {11, 26, 200, 3}, {24, 17, 9, 17}},
    {192, 384, 5, {11, 27, 247, 3}, {8, 6, 2, 7}},
    {280, 384, 3, {11, 24, 250, 3}, {16, 9, 7, 10}},
    {416, 384, 1, {12, 28, 245, 3}, {24, 20, 14, 23}},
}};

struct Subchannel {
    U64 startCu = 0;
    U64 sizeCu = 0;
    U64 bitrate = 0;
    std::string protection;
    std::vector<U64> blocks;
    std::vector<U64> vectors;

    bool operator==(const Subchannel&) const = default;
};

struct Component {
    U64 subchannel = 0;
    U64 audioType = 0;
    bool primary = false;

    bool operator==(const Component&) const = default;
};

bool EepProfile(const U64 option, const U64 level, const U64 sizeCu, Subchannel& subchannel) {
    if (option == kEepOptionA) {
        const U64 units = sizeCu / kEepACapacityUnits[level];
        if (units == 0 || sizeCu % kEepACapacityUnits[level] != 0) {
            return false;
        }
        subchannel.bitrate = units * kEepAUnitRate;
        if (level == 0) {
            subchannel.blocks = {6 * units - 3, 3};
            subchannel.vectors = {24, 23};
        } else if (level == 1 && units == 1) {
            subchannel.blocks = {5, 1};
            subchannel.vectors = {13, 12};
        } else if (level == 1) {
            subchannel.blocks = {2 * units - 3, 4 * units + 3};
            subchannel.vectors = {14, 13};
        } else if (level == 2) {
            subchannel.blocks = {6 * units - 3, 3};
            subchannel.vectors = {8, 7};
        } else {
            subchannel.blocks = {4 * units - 3, 2 * units + 3};
            subchannel.vectors = {3, 2};
        }
        subchannel.protection = jst::fmt::format("EEP {}-A", level + 1);
        return true;
    }

    if (option == kEepOptionB) {
        const U64 units = sizeCu / kEepBCapacityUnits[level];
        if (units == 0 || sizeCu % kEepBCapacityUnits[level] != 0) {
            return false;
        }
        subchannel.bitrate = units * kEepBUnitRate;
        subchannel.blocks = {24 * units - 3, 3};
        subchannel.vectors = {kEepBFirstVectors[level], kEepBFirstVectors[level] - 1};
        subchannel.protection = jst::fmt::format("EEP {}-B", level + 1);
        return true;
    }

    return false;
}

std::string ReadLabel(const U8* raw) {
    std::string label;
    for (U64 index = 0; index < kLabelBytes; ++index) {
        label.push_back((raw[index] >= 0x20 && raw[index] <= 0x7E) ? static_cast<char>(raw[index]) : ' ');
    }
    const auto first = label.find_first_not_of(' ');
    if (first == std::string::npos) {
        return {};
    }

    return label.substr(first, label.find_last_not_of(' ') - first + 1);
}

}  // namespace

struct DabMultiplexImplNativeCpu : public DabMultiplexImpl,
                                   public NativeCpuRuntimeContext,
                                   public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    static bool passesCrc(const U8* fib);
    void parseFib(const U8* fib);
    void parseFig0(const U8* data, U64 length);
    void parseFig1(const U8* data, U64 length);
    void setEnsemble(U64 identifier);
    void publishEnsemble();

    template<typename Map, typename Value>
    void store(Map& map, const U64 key, const Value& value) {
        const auto existing = map.find(key);
        if (existing == map.end() || !(existing->second == value)) {
            map[key] = value;
            changed = true;
        }
    }

    bool hasEnsemble = false;
    U64 ensembleId = 0;
    std::string label;
    std::map<U64, Subchannel> subchannels;
    std::map<U64, Component> components;
    std::map<U64, std::string> labels;
    bool changed = false;
    U64 validCount = 0;
    U64 totalCount = 0;
    std::array<U8, kFicBlockBytes> dispersal = {};
};

Result DabMultiplexImplNativeCpu::validate() {
    JST_CHECK(DabMultiplexImpl::validate());

    if (inputs().contains("msc")) {
        const Tensor& tensor = inputs().at("msc").tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != DataType::F32) {
            JST_ERROR("[MODULE_DAB_MULTIPLEX_NATIVE_CPU] Unsupported 'msc' data type: {}.", tensor.dtype());
            return Result::ERROR;
        }
    }

    if (inputs().contains("fic")) {
        const Tensor& tensor = inputs().at("fic").tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != DataType::U8) {
            JST_ERROR("[MODULE_DAB_MULTIPLEX_NATIVE_CPU] Unsupported 'fic' data type: {}.", tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result DabMultiplexImplNativeCpu::create() {
    JST_CHECK(DabMultiplexImpl::create());

    hasEnsemble = false;
    ensembleId = 0;
    label.clear();
    subchannels.clear();
    components.clear();
    labels.clear();
    changed = false;
    validCount = 0;
    totalCount = 0;

    U16 dispersalState = kEnergyDispersalSeed;
    for (U8& value : dispersal) {
        value = 0;
        for (U64 bit = 0; bit < 8; ++bit) {
            const U16 feedback = ((dispersalState >> 8) ^ (dispersalState >> 4)) & 1u;
            value = static_cast<U8>((value << 1) | feedback);
            dispersalState = static_cast<U16>(((dispersalState << 1) | feedback) & kEnergyDispersalSeed);
        }
    }

    return Result::SUCCESS;
}

bool DabMultiplexImplNativeCpu::passesCrc(const U8* fib) {
    U16 crc = kCrcInitial;
    for (U64 index = 0; index < kFibBytes; ++index) {
        const U8 value = (index < kFibPayloadBytes) ? fib[index] : static_cast<U8>(~fib[index]);
        for (U64 bit = 0; bit < 8; ++bit) {
            const U16 incoming = (value >> (7 - bit)) & 1u;
            const U16 feedback = static_cast<U16>((crc >> 15) ^ incoming);
            crc = static_cast<U16>(crc << 1);
            if (feedback != 0) {
                crc ^= kCrcPolynomial;
            }
        }
    }

    return crc == 0;
}

void DabMultiplexImplNativeCpu::setEnsemble(const U64 identifier) {
    if (hasEnsemble && identifier == ensembleId) {
        return;
    }

    hasEnsemble = true;
    ensembleId = identifier;
    label.clear();
    subchannels.clear();
    components.clear();
    labels.clear();
    changed = true;
}

void DabMultiplexImplNativeCpu::parseFib(const U8* fib) {
    U64 position = 0;
    while (position < kFibPayloadBytes && fib[position] != kEndMarker) {
        const U8 type = fib[position] >> 5;
        const U64 length = fib[position] & 0x1F;
        ++position;
        if (length == 0 || position + length > kFibPayloadBytes) {
            return;
        }
        if (type == 0) {
            parseFig0(fib + position, length);
        } else if (type == 1) {
            parseFig1(fib + position, length);
        }
        position += length;
    }
}

void DabMultiplexImplNativeCpu::parseFig0(const U8* data, const U64 length) {
    const bool nextConfiguration = (data[0] >> 7) != 0;
    const bool otherEnsemble = ((data[0] >> 6) & 1u) != 0;
    const bool longIdentifiers = ((data[0] >> 5) & 1u) != 0;
    const U8 extension = data[0] & 0x1F;
    if (nextConfiguration || otherEnsemble) {
        return;
    }

    if (extension == 0 && length >= 5 && length == (((data[3] >> 6) == 0) ? 5u : 6u)) {
        setEnsemble((static_cast<U64>(data[1]) << 8) | data[2]);
        return;
    }

    if (!hasEnsemble) {
        return;
    }

    if (extension == 1) {
        U64 position = 1;
        while (position + 3 <= length) {
            const U64 identifier = data[position] >> 2;
            Subchannel subchannel;
            subchannel.startCu = (static_cast<U64>(data[position] & 0x03) << 8) | data[position + 1];
            const U8 form = data[position + 2];
            if ((form & 0x80) == 0) {
                position += 3;
                if ((form & 0x40) != 0) {
                    continue;
                }
                const UepProfile& profile = kUepProfiles[form & 0x3F];
                subchannel.sizeCu = profile.sizeCu;
                subchannel.bitrate = profile.bitrate;
                subchannel.protection = jst::fmt::format("UEP {}", profile.level);
                for (U64 part = 0; part < profile.blocks.size(); ++part) {
                    if (profile.blocks[part] > 0) {
                        subchannel.blocks.push_back(profile.blocks[part]);
                        subchannel.vectors.push_back(profile.vectors[part]);
                    }
                }
                if (subchannel.startCu + subchannel.sizeCu <= kCifCapacityUnits) {
                    store(subchannels, identifier, subchannel);
                }
                continue;
            }

            if (position + 4 > length) {
                return;
            }
            subchannel.sizeCu = (static_cast<U64>(form & 0x03) << 8) | data[position + 3];
            if (EepProfile((form >> 4) & 0x07, (form >> 2) & 0x03, subchannel.sizeCu, subchannel) &&
                subchannel.startCu + subchannel.sizeCu <= kCifCapacityUnits) {
                store(subchannels, identifier, subchannel);
            }
            position += 4;
        }
        return;
    }

    if (extension == 2) {
        const U64 identifierBytes = longIdentifiers ? 4 : 2;
        U64 position = 1;
        while (position + identifierBytes + 1 <= length) {
            U64 service = 0;
            for (U64 index = 0; index < identifierBytes; ++index) {
                service = (service << 8) | data[position + index];
            }
            position += identifierBytes;
            const U64 count = data[position] & 0x0F;
            ++position;
            if (position + 2 * count > length) {
                return;
            }
            bool scrambled = false;
            for (U64 index = 0; index < count; ++index) {
                const U8 second = data[position + 2 * index + 1];
                scrambled = scrambled || (((second >> 1) & 1u) != 0 && (second & 1u) != 0);
            }
            if (scrambled) {
                if (components.erase(service) > 0) {
                    changed = true;
                }
                position += 2 * count;
                continue;
            }
            for (U64 index = 0; index < count; ++index, position += 2) {
                const U8 first = data[position];
                const U8 second = data[position + 1];
                const U64 audioType = first & 0x3F;
                if ((first >> 6) != 0 || (second & 1u) != 0 ||
                    (audioType != kAudioDab && audioType != kAudioDabPlus)) {
                    continue;
                }
                const Component component = {static_cast<U64>(second >> 2), audioType, ((second >> 1) & 1u) != 0};
                const auto existing = components.find(service);
                if (existing == components.end() || component.primary) {
                    store(components, service, component);
                }
            }
        }
    }
}

void DabMultiplexImplNativeCpu::parseFig1(const U8* data, const U64 length) {
    const bool otherEnsemble = ((data[0] >> 3) & 1u) != 0;
    const U8 extension = data[0] & 0x07;
    if (otherEnsemble || length < kLabelFigBytes || !hasEnsemble) {
        return;
    }

    const U64 identifier = (static_cast<U64>(data[1]) << 8) | data[2];
    const std::string text = ReadLabel(data + 3);
    if (extension == 0 && identifier == ensembleId && text != label) {
        label = text;
        changed = true;
    } else if (extension == 1) {
        store(labels, identifier, text);
    }
}

void DabMultiplexImplNativeCpu::publishEnsemble() {
    Parser::Sequence services;
    std::vector<std::vector<std::string>> rows;
    for (const auto& [service, component] : components) {
        const auto subchannel = subchannels.find(component.subchannel);
        if (subchannel == subchannels.end()) {
            continue;
        }

        const auto serviceLabel = labels.find(service);
        const std::string name = (serviceLabel != labels.end()) ? serviceLabel->second : std::string();
        const std::string audio = (component.audioType == kAudioDabPlus) ? "DAB+" : "DAB";
        const Subchannel& entry = subchannel->second;

        Parser::Map item;
        (void)Parser::Serialize(item, "serviceId", service);
        (void)Parser::Serialize(item, "label", name);
        (void)Parser::Serialize(item, "subchannel", component.subchannel);
        (void)Parser::Serialize(item, "audio", audio);
        (void)Parser::Serialize(item, "bitrate", entry.bitrate);
        (void)Parser::Serialize(item, "startCu", entry.startCu);
        (void)Parser::Serialize(item, "sizeCu", entry.sizeCu);
        (void)Parser::Serialize(item, "protection", entry.protection);
        (void)Parser::Serialize(item, "puncturingBlocks", entry.blocks);
        (void)Parser::Serialize(item, "puncturingVectors", entry.vectors);
        services.push_back(std::move(item));

        rows.push_back({jst::fmt::format("{:04X}", service),
                        name.empty() ? std::string("-") : name,
                        audio,
                        jst::fmt::format("{} kbps", entry.bitrate),
                        entry.protection});
    }

    Parser::Map ensemble;
    (void)Parser::Serialize(ensemble, "id", ensembleId);
    (void)Parser::Serialize(ensemble, "label", label);
    ensemble["services"] = std::move(services);
    state->ensemble.publish(std::move(ensemble));

    const std::vector<std::string> columns = {"Service", "Label", "Audio", "Bitrate", "Protection"};
    Parser::Map table;
    (void)Parser::Serialize(table, "columns", columns);
    (void)Parser::Serialize(table, "rows", rows);
    serviceTable.publish(std::move(table));
    ensembleLabel.publish(label);
}

Result DabMultiplexImplNativeCpu::computeSubmit() {
    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(fic, "packetCount", packetCount));
    const U64 blockCount = std::min(packetCount.value_or(fic.shape(0)), fic.shape(0));

    std::array<U8, kFicBlockBytes> block;
    for (U64 row = 0; row < blockCount; ++row) {
        for (U64 index = 0; index < kFicBlockBytes; ++index) {
            block[index] = fic.at<U8>(row, index) ^ dispersal[index];
        }
        for (U64 fibIndex = 0; fibIndex < kFibsPerBlock; ++fibIndex) {
            ++totalCount;
            const U8* fib = block.data() + fibIndex * kFibBytes;
            if (!passesCrc(fib)) {
                continue;
            }
            ++validCount;
            parseFib(fib);
        }
    }

    if (changed) {
        publishEnsemble();
        changed = false;
    }
    validFibs.publish(validCount);
    totalFibs.publish(totalCount);

    F32* output = multiplex.data<F32>();
    const U64 columns = msc.shape(1);
    for (U64 row = 0; row < msc.shape(0); ++row) {
        for (U64 column = 0; column < columns; ++column) {
            output[row * columns + column] = msc.at<F32>(row, column);
        }
    }

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(DabMultiplexImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
