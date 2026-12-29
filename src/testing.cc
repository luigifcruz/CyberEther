#include "jetstream/testing.hh"
#include "jetstream/logger.hh"
#include "jetstream/registry.hh"
#include "jetstream/module.hh"
#include "jetstream/runtime.hh"

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include "jetstream/backend/base.hh"
#include "jetstream/backend/devices/vulkan/helpers.hh"
#endif

#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace Jetstream {

struct TestContext::Impl {
    std::string moduleType;
    DeviceType deviceType;
    RuntimeType runtimeType;
    ProviderType providerType;

    std::unordered_map<std::string, Tensor> cpuInputs;
    std::unordered_map<std::string, Tensor> cpuOutputs;
    std::vector<std::pair<Tensor, Tensor>> copiedInputs;
    Parser::Map config;

    std::shared_ptr<Module> module;
    std::unique_ptr<Runtime> runtime;
    bool stalled = false;

    ~Impl() {
        (void)cleanup();
    }

    Result cleanup() {
        copiedInputs.clear();
        Result result = Result::SUCCESS;

        if (runtime) {
            const auto destroyResult = runtime->destroy();
            if (destroyResult != Result::SUCCESS && destroyResult != Result::RELOAD) {
                result = destroyResult;
            }
            runtime.reset();
        }

        if (module) {
            const auto destroyResult = module->destroy();
            if (destroyResult != Result::SUCCESS && destroyResult != Result::RELOAD &&
                (result == Result::SUCCESS || result == Result::RELOAD)) {
                result = destroyResult;
            }
            module.reset();
        }

        return result;
    }

    Result syncCopiedInputs() {
        for (auto& [cpuTensor, deviceTensor] : copiedInputs) {
            const U64 bytes = cpuTensor.buffer().sizeBytes();
            if (bytes != deviceTensor.buffer().sizeBytes()) {
                JST_ERROR("[TESTING] Copied input buffer size changed ({} -> {}).",
                          deviceTensor.buffer().sizeBytes(), bytes);
                return Result::ERROR;
            }
            if (bytes == 0) {
                continue;
            }
            if (deviceTensor.buffer().device() == cpuTensor.buffer().device()) {
                JST_CHECK(deviceTensor.buffer().copyFrom(cpuTensor.buffer()));
            } else if (deviceTensor.buffer().hostData() != nullptr && cpuTensor.buffer().hostData() != nullptr) {
                std::memcpy(const_cast<void*>(deviceTensor.buffer().hostData()), cpuTensor.buffer().hostData(), bytes);
            } else {
                Buffer mapped;
                JST_CHECK(mapped.create(deviceTensor.device(), cpuTensor.buffer()));
                JST_CHECK(deviceTensor.buffer().copyFrom(mapped));
            }
        }
        return Result::SUCCESS;
    }

    Result snapshotOutputs() {
        for (const auto& [name, entry] : module->outputs()) {
            if (!entry.tensor.validShape() || entry.tensor.device() == DeviceType::CPU) {
                cpuOutputs[name] = entry.tensor;
            } else if (entry.tensor.device() == DeviceType::CUDA &&
                       entry.tensor.contiguous() &&
                       entry.tensor.offset() == 0 &&
                       entry.tensor.sizeBytes() == entry.tensor.buffer().sizeBytes()) {
                Tensor cpuOutput;
                const bool isScalar = (entry.tensor.rank() == 0);
                JST_CHECK(cpuOutput.create(DeviceType::CPU,
                                           entry.tensor.dtype(),
                                           isScalar ? Shape{1} : entry.tensor.shape()));
                if (isScalar) {
                    JST_CHECK(cpuOutput.slice({0}));
                }

                Tensor deviceMappedOutput;
                JST_CHECK(deviceMappedOutput.create(entry.tensor.device(), cpuOutput));
                JST_CHECK(deviceMappedOutput.copyFrom(entry.tensor));
                JST_CHECK(cpuOutput.propagateAttributes(entry.tensor));

                cpuOutputs[name] = cpuOutput;
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
            } else if (entry.tensor.device() == DeviceType::Vulkan &&
                       entry.tensor.buffer().hostData() == nullptr) {
                const U64 backingBytes = entry.tensor.buffer().sizeBytes();
                Buffer::Config stagingConfig{};
                stagingConfig.residency = Residency::Shared;
                Buffer stagingBuffer;
                JST_CHECK(stagingBuffer.create(DeviceType::Vulkan, backingBytes, stagingConfig));
                if (backingBytes > 0) {
                    const auto& vkState = Backend::State<DeviceType::Vulkan>();
                    JST_CHECK(Backend::SubmitOnce(vkState->getDevice(),
                                                  vkState->getPhysicalDevice(),
                                                  vkState->getComputeQueue(),
                                                  [&](VkCommandBuffer& cmd) {
                        return stagingBuffer.copyFrom(entry.tensor.buffer(), static_cast<void*>(cmd));
                    }));
                }
                Tensor cpuOutput;
                JST_CHECK(detail::CopyTensorToDevice(cpuOutput, DeviceType::CPU, entry.tensor, {}, &stagingBuffer));
                cpuOutputs[name] = cpuOutput;
#endif
            } else {
                cpuOutputs[name] = Tensor(DeviceType::CPU, entry.tensor);
            }
        }

        return Result::SUCCESS;
    }
};

TestContext::TestContext(const std::string& moduleType,
                         DeviceType device,
                         RuntimeType runtime,
                         const ProviderType& provider)
    : pimpl(std::make_unique<Impl>()) {
    pimpl->moduleType = moduleType;
    pimpl->deviceType = device;
    pimpl->runtimeType = runtime;
    pimpl->providerType = provider;
}

TestContext::~TestContext() = default;

TestContext::TestContext(TestContext&&) noexcept = default;
TestContext& TestContext::operator=(TestContext&&) noexcept = default;

void TestContext::setInput(const std::string& name, Tensor& tensor) {
    pimpl->cpuInputs[name] = tensor;
}

void TestContext::setConfig(const Module::Config& config) {
    config.serialize(pimpl->config);
}

Result TestContext::run() {
    (void)pimpl->cleanup();

    auto result = start();
    if (result == Result::SUCCESS) {
        result = compute();
    }

    (void)pimpl->cleanup();
    return result;
}

Result TestContext::start() {
    if (pimpl->module || pimpl->runtime) {
        JST_ERROR("[TESTING] Test context session is already active: {}", pimpl->moduleType);
        return Result::ERROR;
    }

    std::shared_ptr<Module> builtModule;
    JST_CHECK(Registry::BuildModule(
        pimpl->moduleType,
        pimpl->deviceType,
        pimpl->runtimeType,
        pimpl->providerType,
        builtModule));

    TensorMap deviceInputs;
    std::vector<std::pair<Tensor, Tensor>> pendingCopiedInputs;
    for (auto& [name, cpuTensor] : pimpl->cpuInputs) {
        if (pimpl->deviceType == DeviceType::CPU || cpuTensor.device() == pimpl->deviceType) {
            deviceInputs[name].requested("test", name);
            deviceInputs[name].tensor = cpuTensor;
        } else {
            Tensor deviceTensor;
            if (deviceTensor.create(pimpl->deviceType, cpuTensor) != Result::SUCCESS) {
                Buffer::Config fallbackConfig{};
                if (pimpl->deviceType == DeviceType::Vulkan) {
                    fallbackConfig.residency = Residency::Shared;
                }
                JST_CHECK(detail::CopyTensorToDevice(deviceTensor, pimpl->deviceType, cpuTensor, fallbackConfig));
                pendingCopiedInputs.emplace_back(cpuTensor, deviceTensor);
            }
            deviceInputs[name].requested("test", name);
            deviceInputs[name].tensor = deviceTensor;
        }
    }

    pimpl->module = std::move(builtModule);

    auto createResult = pimpl->module->create("test", pimpl->config, deviceInputs);
    if (createResult != Result::SUCCESS) {
        JST_ERROR("[TESTING] Failed to create module: {}", pimpl->moduleType);
        if (createResult == Result::ERROR) {
            pimpl->module.reset();
        } else {
            pimpl->cleanup();
        }
        return createResult;
    }

    pimpl->runtime = std::make_unique<Runtime>("test", pimpl->deviceType, pimpl->runtimeType);
    auto runtimeCreateResult = pimpl->runtime->create({{"test", pimpl->module}});
    if (runtimeCreateResult != Result::SUCCESS) {
        JST_ERROR("[TESTING] Failed to create runtime: {}", pimpl->moduleType);
        pimpl->cleanup();
        return runtimeCreateResult;
    }

    pimpl->copiedInputs = std::move(pendingCopiedInputs);
    return Result::SUCCESS;
}

Result TestContext::compute() {
    if (!pimpl->module || !pimpl->runtime) {
        JST_ERROR("[TESTING] Test context session is not active: {}", pimpl->moduleType);
        return Result::ERROR;
    }

    JST_CHECK(pimpl->syncCopiedInputs());

    std::unordered_set<std::string> skippedModules;
    std::unordered_set<std::string> stalledModules;
    std::unordered_set<std::string> failedModules;
    const auto computeResult = pimpl->runtime->compute({}, skippedModules, stalledModules, failedModules);
    pimpl->stalled = !stalledModules.empty();
    if (computeResult != Result::SUCCESS) {
        JST_ERROR("[TESTING] Failed to run compute: {}", pimpl->moduleType);
        return computeResult;
    }

    return pimpl->snapshotOutputs();
}

bool TestContext::stalled() const {
    return pimpl->stalled;
}

Result TestContext::reconfigure(const Module::Config& config, const bool validateOnly) {
    if (!pimpl->module || !pimpl->runtime) {
        JST_ERROR("[TESTING] Test context session is not active: {}", pimpl->moduleType);
        return Result::ERROR;
    }

    Parser::Map candidate;
    JST_CHECK(config.serialize(candidate));
    const auto result = pimpl->module->reconfigure(candidate, validateOnly);
    if (!validateOnly && (result == Result::SUCCESS ||
                          result == Result::RELOAD ||
                          result == Result::RECREATE)) {
        pimpl->config = std::move(candidate);
    }
    return result;
}

Result TestContext::stop() {
    return pimpl->cleanup();
}

Tensor& TestContext::output(const std::string& name) {
    auto it = pimpl->cpuOutputs.find(name);
    if (it == pimpl->cpuOutputs.end()) {
        JST_FATAL("[TESTING] Output not found: {}", name);
        JST_CHECK_THROW(Result::ERROR);
    }
    return it->second;
}

DeviceType TestContext::device() const {
    return pimpl->deviceType;
}

RuntimeType TestContext::runtime() const {
    return pimpl->runtimeType;
}

const ProviderType& TestContext::provider() const {
    return pimpl->providerType;
}

}  // namespace Jetstream
