#include <catch2/catch_test_macros.hpp>

#include <future>

#include "jetstream/backend/base.hh"
#include "jetstream/backend/devices/vulkan/helpers.hh"
#include "jetstream/memory/buffer.hh"
#include "jetstream/memory/devices/vulkan/buffer.hh"

namespace {

using namespace Jetstream;

TEST_CASE("Vulkan graphics and compute queues can fill separate regions of a buffer", "[core][memory][vulkan][queues]") {
    constexpr U64 kRegionBytes = 64;
    constexpr U32 kGraphicsFill = 0x12345678;
    constexpr U32 kComputeFill = 0x87654321;

    try {
        if (Backend::Initialize<DeviceType::Vulkan>({.headless = true}) != Result::SUCCESS ||
            !Backend::State<DeviceType::Vulkan>()->isAvailable()) {
            SKIP("Vulkan backend unavailable on this host.");
        }
    } catch (Result) {
        SKIP("Vulkan backend unavailable on this host.");
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    const auto device = state->getDevice();
    const auto physicalDevice = state->getPhysicalDevice();
    const auto graphics = state->getGraphicsQueue();
    const auto compute = state->getComputeQueue();
    REQUIRE(Backend::QueueFamilyForQueue(device, physicalDevice, graphics) == state->getGraphicsQueueFamily());
    REQUIRE(Backend::QueueFamilyForQueue(device, physicalDevice, compute) == state->getComputeQueueFamily());
    REQUIRE_FALSE(Backend::QueueFamilyForQueue(device, physicalDevice, VK_NULL_HANDLE));

    const Buffer::Config shared{.residency = Residency::Shared};
    Buffer buffer;
    REQUIRE(buffer.create(DeviceType::Vulkan, 2 * kRegionBytes, shared) == Result::SUCCESS);
    const auto handle = static_cast<VulkanBufferBackend*>(buffer.backend())->buffer();
    const auto fill = [&](VkQueue queue, U64 offset, U32 value) {
        return Backend::SubmitOnce(device, physicalDevice, queue, [&](VkCommandBuffer& command) {
            vkCmdFillBuffer(command, handle, offset, kRegionBytes, value);

            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(command,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 0,
                                 1, &barrier,
                                 0, nullptr,
                                 0, nullptr);

            return Result::SUCCESS;
        });
    };

    auto pending = std::async(std::launch::async, fill, graphics, 0, kGraphicsFill);
    REQUIRE(fill(compute, kRegionBytes, kComputeFill) == Result::SUCCESS);
    REQUIRE(pending.get() == Result::SUCCESS);
    REQUIRE(Backend::DeviceWaitIdle(device) == VK_SUCCESS);

    const auto* values = static_cast<const U32*>(buffer.data());
    REQUIRE(values != nullptr);
    for (U64 i = 0; i < kRegionBytes / sizeof(U32); ++i) {
        REQUIRE(values[i] == kGraphicsFill);
        REQUIRE(values[i + kRegionBytes / sizeof(U32)] == kComputeFill);
    }
}

}  // namespace
