#include "picker.hh"

#include <algorithm>
#include <cctype>

namespace Jetstream {

namespace {

bool IsPreferredTarget(const Registry::BlockTarget& lhs, const Registry::BlockTarget& rhs) {
    const bool lhsNative = lhs.runtime == RuntimeType::NATIVE;
    const bool rhsNative = rhs.runtime == RuntimeType::NATIVE;
    if (lhsNative != rhsNative) {
        return lhsNative;
    }

    const bool lhsGeneric = lhs.provider == "generic";
    const bool rhsGeneric = rhs.provider == "generic";
    if (lhsGeneric != rhsGeneric) {
        return lhsGeneric;
    }

    if (lhs.runtime != rhs.runtime) {
        return static_cast<U8>(lhs.runtime) < static_cast<U8>(rhs.runtime);
    }

    return lhs.provider < rhs.provider;
}

std::vector<Registry::BlockTarget> OrderTargetsByDevice(const std::vector<Registry::BlockTarget>& input) {
    std::vector<DeviceType> deviceOrder;
    for (const auto& target : input) {
        if (std::find(deviceOrder.begin(), deviceOrder.end(), target.device) == deviceOrder.end()) {
            deviceOrder.push_back(target.device);
        }
    }

    std::vector<Registry::BlockTarget> ordered;
    ordered.reserve(input.size());
    for (const auto& device : deviceOrder) {
        std::vector<Registry::BlockTarget> group;
        for (const auto& target : input) {
            if (target.device == device) {
                group.push_back(target);
            }
        }
        std::stable_sort(group.begin(), group.end(), IsPreferredTarget);
        ordered.insert(ordered.end(), group.begin(), group.end());
    }
    return ordered;
}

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
        targets.push_back({
            .device = currentDevice,
            .runtime = currentRuntime,
            .provider = currentProvider,
        });
    }

    targets = OrderTargetsByDevice(targets);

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
        const auto ordered = OrderTargetsByDevice(Registry::ListAvailableBlockTargets(entry.type));
        std::vector<Registry::BlockTarget> targets;

        for (const auto& target : ordered) {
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
