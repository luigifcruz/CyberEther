#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <fcntl.h>
#include <unistd.h>

#include "backend/devices/selection.hh"
#include "jetstream/backend/base.hh"
#include "jetstream/backend/devices/vulkan/helpers.hh"
#include "jetstream/memory/devices/vulkan/buffer.hh"
#include "jetstream/memory/tensor.hh"

namespace Jetstream::MemoryTest {

bool SupportsKcmpOnDescriptor(I32 fd);

}  // namespace Jetstream::MemoryTest

namespace {

using namespace Jetstream;

constexpr U64 kBytes = 64 * 1024;

void CheckVulkan(const Tensor& source, const U8 expected) {
    Tensor mapped;
    REQUIRE(mapped.create(DeviceType::Vulkan, source) == Result::SUCCESS);
    REQUIRE(mapped.nativeDevice() == DeviceType::CUDA);
    REQUIRE(mapped.device() == DeviceType::Vulkan);
    Tensor staging;
    REQUIRE(staging.create(DeviceType::Vulkan, DataType::U8, {kBytes}, {.residency = Residency::Shared}) == Result::SUCCESS);

    const auto& vulkan = Backend::State<DeviceType::Vulkan>();
    const auto* mappedVk = static_cast<const VulkanBufferBackend*>(mapped.buffer().backend());
    REQUIRE(mappedVk != nullptr);
    const bool concurrent = (vulkan->getGraphicsQueueFamily() != vulkan->getComputeQueueFamily());
    const U32 localQueueFamily = concurrent ? VK_QUEUE_FAMILY_IGNORED : vulkan->getComputeQueueFamily();

    REQUIRE(Backend::SubmitOnce(vulkan->getDevice(),
                                vulkan->getPhysicalDevice(),
                                vulkan->getComputeQueue(),
                                [&](VkCommandBuffer& commandBuffer) -> Result {
        VkBufferMemoryBarrier acquire = {};
        acquire.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        acquire.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        acquire.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        acquire.dstQueueFamilyIndex = localQueueFamily;
        acquire.buffer = mappedVk->buffer();
        acquire.size = VK_WHOLE_SIZE;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,
                             0,
                             nullptr,
                             1,
                             &acquire,
                             0,
                             nullptr);

        JST_CHECK(staging.copyFrom(mapped, static_cast<void*>(commandBuffer)));

        VkBufferMemoryBarrier release = {};
        release.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        release.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        release.dstAccessMask = 0;
        release.srcQueueFamilyIndex = localQueueFamily;
        release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        release.buffer = mappedVk->buffer();
        release.size = VK_WHOLE_SIZE;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0,
                             0,
                             nullptr,
                             1,
                             &release,
                             0,
                             nullptr);

        return Result::SUCCESS;
    }) == Result::SUCCESS);

    const auto* data = static_cast<const U8*>(staging.buffer().hostData());
    REQUIRE(data != nullptr);
    REQUIRE(std::all_of(data, data + kBytes, [&](U8 value) { return value == expected; }));
}

TEST_CASE("Vulkan reads CUDA storage before and after descriptor import", "[core][memory][shared][cuda][vulkan]") {
    try {
        if (Backend::Initialize<DeviceType::CUDA>({.headless = true}) != Result::SUCCESS ||
            Backend::Initialize<DeviceType::Vulkan>({.headless = true}) != Result::SUCCESS) {
            SKIP("Both CUDA and Vulkan are required for this test.");
        }
    } catch (Result) {
        SKIP("Both CUDA and Vulkan are required for this test.");
    }
    const auto& cuda = Backend::State<DeviceType::CUDA>();
    const auto& vulkan = Backend::State<DeviceType::Vulkan>();
    if (!cuda->isAvailable() || !vulkan->isAvailable() || !cuda->canExportDeviceMemory() ||
        !cuda->canImportDeviceMemory() || !vulkan->canImportDeviceMemory()) {
        SKIP("The selected devices do not support sharing memory by descriptor.");
    }
    REQUIRE(cuda->activate() == Result::SUCCESS);
    CUuuid uuid{};
    REQUIRE(cuDeviceGetUuid(&uuid, cuda->getDevice()) == CUDA_SUCCESS);
    if (Backend::FormatDeviceUuid(reinterpret_cast<const U8*>(uuid.bytes)) != vulkan->getDeviceUuid()) {
        SKIP("The CUDA and Vulkan backends selected different devices.");
    }

    constexpr U8 kInitial = 37;
    constexpr U8 kUpdated = 91;
    Tensor imported;
    Tensor mappedOwner;
    {
        Tensor owner;
        REQUIRE(owner.createShared(DeviceType::CUDA, DataType::U8, {kBytes}) == Result::SUCCESS);
        REQUIRE(cuMemsetD8(reinterpret_cast<CUdeviceptr>(owner.data()), kInitial, kBytes) == CUDA_SUCCESS);
        REQUIRE(cuStreamSynchronize(nullptr) == CUDA_SUCCESS);
        CheckVulkan(owner, kInitial);
        REQUIRE(mappedOwner.create(DeviceType::Vulkan, owner) == Result::SUCCESS);
        REQUIRE(mappedOwner.copyFrom(owner) == Result::SUCCESS);
        REQUIRE(owner.copyFrom(mappedOwner) == Result::SUCCESS);
        I32 fd = -1;
        REQUIRE(owner.buffer().exportFd(fd) == Result::SUCCESS);
        REQUIRE(fd >= 0);
        REQUIRE(fcntl(fd, F_GETFD) == FD_CLOEXEC);
        if (!MemoryTest::SupportsKcmpOnDescriptor(fd)) {
            REQUIRE(close(fd) == 0);
            SKIP("Linux kcmp(2) is unavailable in this environment.");
        }
        REQUIRE(imported.createShared(DeviceType::CUDA, DataType::U8, {kBytes}, fd) == Result::SUCCESS);
        REQUIRE(close(fd) == 0);
        REQUIRE(owner.sharesStorage(imported));
    }
    CheckVulkan(imported, kInitial);
    Tensor mappedImported;
    REQUIRE(mappedImported.create(DeviceType::Vulkan, imported) == Result::SUCCESS);
    const auto* vkOwner = static_cast<const VulkanBufferBackend*>(mappedOwner.buffer().backend());
    const auto* vkImported = static_cast<const VulkanBufferBackend*>(mappedImported.buffer().backend());
    REQUIRE(vkOwner != nullptr);
    REQUIRE(vkImported != nullptr);
    REQUIRE(vkOwner->buffer() != vkImported->buffer());
    REQUIRE(vkOwner->memory() != vkImported->memory());
    REQUIRE(mappedOwner.sharesStorage(mappedImported));
    REQUIRE(mappedImported.copyFrom(mappedOwner) == Result::SUCCESS);
    REQUIRE(Backend::SubmitOnce(vulkan->getDevice(),
                                vulkan->getPhysicalDevice(),
                                vulkan->getComputeQueue(),
                                [&](VkCommandBuffer& commandBuffer) -> Result {
        return mappedImported.copyFrom(mappedOwner, static_cast<void*>(commandBuffer));
    }) == Result::SUCCESS);
    CheckVulkan(imported, kInitial);
    REQUIRE(cuMemsetD8(reinterpret_cast<CUdeviceptr>(imported.data()), kUpdated, kBytes) == CUDA_SUCCESS);
    REQUIRE(cuStreamSynchronize(nullptr) == CUDA_SUCCESS);
    CheckVulkan(imported, kUpdated);
}

}  // namespace
