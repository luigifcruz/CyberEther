#include "picker.hh"

#include <algorithm>
#include <cctype>

namespace Jetstream {

namespace {

std::string FormatProviderLabel(const ProviderType& provider) {
    std::string formatted = provider;
    if (!formatted.empty()) {
        formatted[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(formatted[0])));
    }
    return formatted;
}

}  // namespace

std::vector<FlowgraphNode::DeviceOption> FlowgraphCatalogPresenter::buildDeviceOptions(const std::string& blockType,
                                                                                       const DeviceType& currentDevice,
                                                                                       const RuntimeType& currentRuntime,
                                                                                       const ProviderType& currentProvider) const {
    auto targets = Registry::ListAvailableBlockTargets(blockType);

    const bool hasCurrent = std::any_of(targets.begin(), targets.end(), [&](const auto& t) {
        return t.device == currentDevice && t.runtime == currentRuntime && t.provider == currentProvider;
    });
    if (currentDevice != DeviceType::None && !hasCurrent) {
        const auto lastOnDevice = std::find_if(targets.rbegin(), targets.rend(), [&](const auto& t) {
            return t.device == currentDevice;
        });
        targets.insert(lastOnDevice.base(), {
            .device = currentDevice,
            .runtime = currentRuntime,
            .provider = currentProvider,
        });
    }

    std::vector<FlowgraphNode::DeviceOption> options;
    options.reserve(targets.size());
    for (const auto& target : targets) {
        const bool hasMultipleRuntimes = std::any_of(targets.begin(), targets.end(), [&](const auto& other) {
            return other.device == target.device && other.runtime != target.runtime;
        });
        const bool hasMultipleProviders = std::any_of(targets.begin(), targets.end(), [&](const auto& other) {
            return other.device == target.device && other.provider != target.provider;
        });

        std::string label = GetDevicePrettyName(target.device);
        if (hasMultipleRuntimes) {
            label += " / ";
            label += GetRuntimePrettyName(target.runtime);
        }
        if (hasMultipleProviders && !target.provider.empty()) {
            label += " (" + FormatProviderLabel(target.provider) + ")";
        }

        const bool selected = target.device == currentDevice &&
                              target.runtime == currentRuntime &&
                              target.provider == currentProvider;
        options.push_back({
            .label = std::move(label),
            .selected = selected,
            .device = target.device,
            .runtime = target.runtime,
            .provider = target.provider,
        });
    }

    return options;
}

std::vector<FlowgraphBlockPicker::BlockOption> FlowgraphCatalogPresenter::buildBlockCatalog() const {
    std::vector<FlowgraphBlockPicker::BlockOption> options;
    for (const auto& entry : Registry::ListAvailableBlocks("")) {
        std::vector<Registry::BlockTarget> targets;
        for (const auto& target : Registry::ListAvailableBlockTargets(entry.type)) {
            const auto duplicate = std::find_if(
                targets.begin(), targets.end(), [&](const auto& selected) {
                    return selected.device == target.device;
                });
            if (duplicate == targets.end()) {
                targets.push_back(target);
            }
        }
        if (targets.empty()) {
            continue;
        }

        std::vector<FlowgraphBlockPicker::DeviceOption> devices;
        devices.reserve(targets.size());
        for (const auto& target : targets) {
            devices.push_back({
                .device = target.device,
                .runtime = target.runtime,
                .provider = target.provider,
            });
        }
        const auto defaultTarget = devices.front();

        options.push_back({
            .type = entry.type,
            .title = entry.title,
            .summary = entry.summary,
            .description = entry.description,
            .category = entry.domain,
            .devices = std::move(devices),
            .device = defaultTarget.device,
            .runtime = defaultTarget.runtime,
            .provider = defaultTarget.provider,
        });
    }

    return options;
}

}  // namespace Jetstream
