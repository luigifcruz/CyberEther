#include <jetstream/memory/attributes.hh>
#include <jetstream/module_context.hh>
#include <jetstream/parser.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/circular_buffer.hh>

#include <algorithm>
#include <any>
#include <array>
#include <optional>
#include <string>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U8 kPidHighMask = 0x1F;
constexpr U16 kPatPid = 0x0000;
constexpr U16 kPsipPid = 0x1FFB;
constexpr std::array<U8, 4> kNullPacketHeader = {0x47, 0x1F, 0xFF, 0x10};
constexpr U8 kStuffingByte = 0xFF;
constexpr U8 kSyncByte = 0x47;

struct ListedProgram {
    U64 number = 0;
    U64 mapPid = 0;
    U64 pcrPid = 0;
    std::vector<U64> elementaryPids;
    U64 majorChannel = 0;
    U64 minorChannel = 0;
    std::string name;
};

ListedProgram ReadProgram(const Parser::Map& entry) {
    return {
        .number = Parser::Get<U64>(entry, "number"),
        .mapPid = Parser::Get<U64>(entry, "mapPid"),
        .pcrPid = Parser::Get<U64>(entry, "pcrPid"),
        .elementaryPids = Parser::Get<std::vector<U64>>(entry, "elementaryPids"),
        .majorChannel = Parser::Get<U64>(entry, "majorChannel"),
        .minorChannel = Parser::Get<U64>(entry, "minorChannel"),
        .name = Parser::Get<std::string>(entry, "name"),
    };
}

}  // namespace

struct MpegtsProgramImplNativeCpu : public MpegtsProgramImpl,
                                    public NativeCpuRuntimeContext,
                                    public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result hasPendingCompute() override;
    Result computeSubmit() override;

 private:
    Result readPrograms();
    void selectProgram();
    bool keeps(U16 pid) const;

    std::optional<U64> programListVersion;
    std::vector<ListedProgram> programs;
    std::optional<ListedProgram> program;
    std::vector<U8> filtered;
    Tools::CircularBuffer<U8> queue;
};

Result MpegtsProgramImplNativeCpu::validate() {
    JST_CHECK(MpegtsProgramImpl::validate());

    if (inputs().contains("stream")) {
        const Tensor& tensor = inputs().at("stream").tensor;
        if (tensor.validShape() && tensor.size() > 0 && tensor.dtype() != DataType::U8) {
            JST_ERROR("[MODULE_MPEGTS_PROGRAM_NATIVE_CPU] Unsupported 'stream' data type: {}.", tensor.dtype());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result MpegtsProgramImplNativeCpu::create() {
    JST_CHECK(MpegtsProgramImpl::create());

    programListVersion.reset();
    programs.clear();
    program.reset();
    filtered.resize(input.size());
    queue = Tools::CircularBuffer<U8>(input.size(), Tools::CircularBufferOverflowPolicy::Reject);

    return Result::SUCCESS;
}

Result MpegtsProgramImplNativeCpu::readPrograms() {
    std::any value;
    JST_CHECK(ReadAttribute(input, "programList", value));
    if (!value.has_value() || value.type() != typeid(Parser::Map)) {
        if (programListVersion.has_value()) {
            programListVersion.reset();
            programs.clear();
            selectProgram();
        }
        return Result::SUCCESS;
    }

    const auto& list = std::any_cast<const Parser::Map&>(value);
    const U64 version = Parser::Get<U64>(list, "version");
    if (programListVersion == version) {
        return Result::SUCCESS;
    }
    programListVersion = version;

    programs.clear();
    for (const auto& entry : Parser::Get<Parser::Sequence>(list, "programs")) {
        if (entry.type() == typeid(Parser::Map)) {
            programs.push_back(ReadProgram(std::any_cast<const Parser::Map&>(entry)));
        }
    }
    selectProgram();

    return Result::SUCCESS;
}

void MpegtsProgramImplNativeCpu::selectProgram() {
    const auto matches = [this](const ListedProgram& candidate) {
        if (candidate.mapPid == 0) {
            return false;
        }
        if (selector.automatic) {
            return candidate.majorChannel > 0;
        }
        if (selector.byChannel) {
            return candidate.majorChannel > 0 &&
                   candidate.majorChannel == selector.majorChannel &&
                   candidate.minorChannel == selector.minorChannel;
        }
        return candidate.number == selector.number;
    };

    auto chosen = programs.end();
    if (selector.automatic && program) {
        chosen = std::find_if(programs.begin(), programs.end(), [this](const ListedProgram& candidate) {
            return candidate.mapPid != 0 && candidate.number == program->number;
        });
    }
    if (chosen == programs.end()) {
        chosen = std::find_if(programs.begin(), programs.end(), matches);
    }
    if (chosen == programs.end() && selector.automatic) {
        chosen = std::find_if(programs.begin(), programs.end(),
                              [](const ListedProgram& candidate) { return candidate.mapPid != 0; });
    }
    program = (chosen == programs.end()) ? std::nullopt : std::optional<ListedProgram>(*chosen);

    if (!program) {
        selectedService.publish(std::string("None"));
    } else if (program->majorChannel > 0) {
        selectedService.publish(jst::fmt::format("{}.{} {}", program->majorChannel, program->minorChannel,
                                                 program->name));
    } else {
        selectedService.publish(jst::fmt::format("Program {}", program->number));
    }
}

bool MpegtsProgramImplNativeCpu::keeps(const U16 pid) const {
    if (pid == kPatPid) {
        return true;
    }
    if (pid == kPsipPid) {
        return std::none_of(programs.begin(), programs.end(), [&](const ListedProgram& other) {
            const bool selected = program && other.number == program->number;
            return !selected && (other.mapPid == pid || other.pcrPid == pid ||
                                 std::find(other.elementaryPids.begin(), other.elementaryPids.end(), pid) !=
                                     other.elementaryPids.end());
        });
    }
    if (!program) {
        return false;
    }

    if (pid == program->mapPid || pid == program->pcrPid) {
        return true;
    }

    return std::find(program->elementaryPids.begin(), program->elementaryPids.end(), pid) !=
           program->elementaryPids.end();
}

Result MpegtsProgramImplNativeCpu::hasPendingCompute() {
    return queue.size() >= kPacketBytes ? Result::SUCCESS : Result::TIMEOUT;
}

Result MpegtsProgramImplNativeCpu::computeSubmit() {
    if (bufferHasInput()) {
        JST_CHECK(readPrograms());

        std::optional<U64> byteCount;
        JST_CHECK(ReadAttribute(input, "byteCount", byteCount));
        const U64 count = std::min(byteCount.value_or(input.size()), input.size()) / kPacketBytes * kPacketBytes;

        if (count > 0) {
            const U8* source = input.data<U8>();
            U8* target = filtered.data();
            for (U64 offset = 0; offset < count; offset += kPacketBytes) {
                const U16 pid = static_cast<U16>(((source[offset + 1] & kPidHighMask) << 8) | source[offset + 2]);
                if (source[offset] == kSyncByte && keeps(pid)) {
                    std::copy_n(source + offset, kPacketBytes, target + offset);
                    continue;
                }
                std::copy(kNullPacketHeader.begin(), kNullPacketHeader.end(), target + offset);
                std::fill(target + offset + kNullPacketHeader.size(), target + offset + kPacketBytes, kStuffingByte);
            }
            JST_CHECK(queue.push(filtered.data(), count));
        }
    }

    const U64 available = std::min(queue.size(), stream.size()) / kPacketBytes * kPacketBytes;
    if (available > 0) {
        JST_CHECK(queue.pop(stream.data<U8>(), available));
    }
    state->byteCount.store(available, std::memory_order_relaxed);

    return available > 0 ? Result::SUCCESS : Result::SKIP;
}

JST_REGISTER_MODULE(MpegtsProgramImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
