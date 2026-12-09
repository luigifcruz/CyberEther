#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/memory/attributes.hh>
#include <jetstream/parser.hh>

#include <algorithm>
#include <any>
#include <cctype>
#include <optional>
#include <string>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kCapacityUnits = 864;

std::string Lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](const unsigned char character) { return static_cast<char>(std::tolower(character)); });
    return text;
}

}  // namespace

struct DabServiceImplNativeCpu : public DabServiceImpl,
                                 public NativeCpuRuntimeContext,
                                 public Scheduler::Context {
 public:
    Result validate() final;

    Result computeSubmit() override;

 private:
    std::optional<Parser::Map> findService() const;
    void clearService();
};

Result DabServiceImplNativeCpu::validate() {
    JST_CHECK(DabServiceImpl::validate());

    if (!inputs().contains("cifs")) {
        return Result::SUCCESS;
    }

    const Tensor& cifsTensor = inputs().at("cifs").tensor;
    if (cifsTensor.validShape() && cifsTensor.size() > 0 && cifsTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_DAB_SERVICE_NATIVE_CPU] Unsupported 'cifs' data type: {}.", cifsTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

std::optional<Parser::Map> DabServiceImplNativeCpu::findService() const {
    std::any ensemble;
    if (ReadAttribute(cifs, "ensemble", ensemble) != Result::SUCCESS || ensemble.type() != typeid(Parser::Map)) {
        return std::nullopt;
    }

    const auto& map = std::any_cast<const Parser::Map&>(ensemble);
    if (!map.contains("services") || map.at("services").type() != typeid(Parser::Sequence)) {
        return std::nullopt;
    }

    const auto& services = std::any_cast<const Parser::Sequence&>(map.at("services"));
    const auto find = [&](const auto& matches) -> std::optional<Parser::Map> {
        for (const auto& entry : services) {
            if (entry.type() != typeid(Parser::Map)) {
                continue;
            }
            const auto& candidate = std::any_cast<const Parser::Map&>(entry);
            if (matches(candidate)) {
                return candidate;
            }
        }
        return std::nullopt;
    };

    if (serviceId) {
        const auto byId = find([&](const Parser::Map& candidate) {
            return Parser::Get<U64>(candidate, "serviceId") == *serviceId;
        });
        if (byId) {
            return byId;
        }
    }

    return find([&](const Parser::Map& candidate) {
        return label.empty() || Lowercase(Parser::Get<std::string>(candidate, "label")) == label;
    });
}

void DabServiceImplNativeCpu::clearService() {
    state->packetCount.store(0, std::memory_order_relaxed);
    state->bitrate.store(0, std::memory_order_relaxed);
    state->aacAudio.store(false, std::memory_order_relaxed);
    state->puncturingBlocks.publish({});
    state->puncturingVectors.publish({});
    selectedService.publish(std::string("None"));
}

Result DabServiceImplNativeCpu::computeSubmit() {
    F32* output = bits.data<F32>();
    std::fill_n(output, bits.size(), 0.0f);

    const auto service = findService();
    const U64 startCu = service ? Parser::Get<U64>(*service, "startCu") : 0;
    const U64 sizeCu = service ? Parser::Get<U64>(*service, "sizeCu") : 0;
    if (!service || sizeCu == 0 || startCu + sizeCu > kCapacityUnits) {
        clearService();
        return Result::SUCCESS;
    }

    std::optional<U64> packetCount;
    JST_CHECK(ReadAttribute(cifs, "packetCount", packetCount));
    const U64 rowCount = cifs.shape(0);
    const U64 rows = std::min(packetCount.value_or(rowCount), rowCount);

    const U64 firstBit = startCu * kCapacityUnitBits;
    const U64 subchannelBits = sizeCu * kCapacityUnitBits;
    for (U64 row = 0; row < rows; ++row) {
        for (U64 bit = 0; bit < subchannelBits; ++bit) {
            output[row * kCifBits + bit] = cifs.at<F32>(row, firstBit + bit);
        }
    }

    state->packetCount.store(rows, std::memory_order_relaxed);
    state->bitrate.store(Parser::Get<U64>(*service, "bitrate"), std::memory_order_relaxed);
    state->aacAudio.store(Parser::Get<std::string>(*service, "audio") == "DAB+", std::memory_order_relaxed);
    state->puncturingBlocks.publish(Parser::Get<std::vector<U64>>(*service, "puncturingBlocks"));
    state->puncturingVectors.publish(Parser::Get<std::vector<U64>>(*service, "puncturingVectors"));
    selectedService.publish(jst::fmt::format("{:04X} {}", Parser::Get<U64>(*service, "serviceId"),
                                             Parser::Get<std::string>(*service, "label")));

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(DabServiceImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
