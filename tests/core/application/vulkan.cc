#include <catch2/catch_test_macros.hpp>

#include "jetstream/backend/devices/vulkan/helpers.hh"

using namespace Jetstream;

TEST_CASE("Vulkan queue selection prefers dedicated compute with timestamps",
          "[core][application][backend][vulkan][queues]") {
    constexpr VkQueueFamilyProperties kUniversal{
        .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT,
        .queueCount = 1,
        .timestampValidBits = 64,
    };
    constexpr VkQueueFamilyProperties kCompute{.queueFlags = VK_QUEUE_COMPUTE_BIT, .queueCount = 1};
    constexpr VkQueueFamilyProperties kTimed{
        .queueFlags = VK_QUEUE_COMPUTE_BIT,
        .queueCount = 1,
        .timestampValidBits = 32,
    };

    const auto shared = Backend::SelectQueueFamilies({kUniversal});
    REQUIRE(shared.isComplete());
    REQUIRE(shared.graphicFamily == 0);
    REQUIRE(shared.computeFamily == shared.graphicFamily);
    REQUIRE(shared.computeTimestampValidBits == 64);
    REQUIRE(shared.presentFamily == shared.graphicFamily);

    const auto split = Backend::SelectQueueFamilies({kCompute, kUniversal});
    REQUIRE(split.isComplete());
    REQUIRE(split.graphicFamily == 1);
    REQUIRE(split.presentFamily == split.graphicFamily);
    REQUIRE(split.computeFamily == 0);
    REQUIRE(split.computeTimestampValidBits == 0);

    const auto timed = Backend::SelectQueueFamilies({kUniversal, kCompute, kTimed, kTimed});
    REQUIRE(timed.computeFamily == 2);
    REQUIRE(timed.computeTimestampValidBits == 32);
    REQUIRE(timed.graphicFamily == 0);
    REQUIRE(timed.presentFamily == 0);

    constexpr VkQueueFamilyProperties kEmpty{.queueFlags = VK_QUEUE_COMPUTE_BIT};
    constexpr VkQueueFamilyProperties kGraphics{.queueFlags = VK_QUEUE_GRAPHICS_BIT, .queueCount = 1};
    REQUIRE(Backend::SelectQueueFamilies({kEmpty, kUniversal}).computeFamily == 1);
    REQUIRE_FALSE(Backend::SelectQueueFamilies({kGraphics, kCompute}).isComplete());
    REQUIRE_FALSE(Backend::SelectQueueFamilies({}).isComplete());
}
