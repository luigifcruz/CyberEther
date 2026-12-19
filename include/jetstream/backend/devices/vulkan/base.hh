#ifndef JETSTREAM_BACKEND_DEVICE_VULKAN_HH
#define JETSTREAM_BACKEND_DEVICE_VULKAN_HH

#include <set>
#include <mutex>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>
#include <vulkan/vulkan_beta.h>
#if defined(JST_OS_LINUX)
#include <xcb/xcb.h>
#include <vulkan/vulkan_xcb.h>
#include <vulkan/vulkan_wayland.h>
#endif
#if defined(JST_OS_WINDOWS)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef ERROR
#undef FATAL
#include <vulkan/vulkan_win32.h>
#endif
#if defined(JST_OS_MAC) || defined(JST_OS_IOS)
#include <vulkan/vulkan_metal.h>
#endif
#if defined(JST_OS_ANDROID)
#include <vulkan/vulkan_android.h>
#endif

#include "jetstream/backend/config.hh"

namespace Jetstream::Backend {

class JETSTREAM_API Vulkan {
 public:
    explicit Vulkan(const Config& config);
    ~Vulkan();

    bool isAvailable() const;
    std::string getDeviceName() const;
    std::string getApiVersion() const;
    PhysicalDeviceType getPhysicalDeviceType() const;
    VkSampleCountFlagBits getMultisampling() const;
    U64 getPhysicalMemory() const;
    U64 getTotalProcessorCount() const;
    bool getLowPowerStatus() const;
    U64 getThermalState() const;

    bool hasUnifiedMemory() const;
    bool supportsMultiDrawIndirect() const;
    bool supportsShaderInt64() const;
    bool supportsShaderFloat16() const;
    bool supportsStorageBuffer16BitAccess() const;
    bool supportsShaderRoundingModeRTEFloat16() const;
    bool supportsShaderDenormPreserveFloat16() const;
    bool supportsShaderFloat64() const;
    bool supportsPresentWait() const;
    bool canExportDeviceMemory() const;
    bool canImportDeviceMemory() const;
    bool canImportHostMemory() const;
    bool canShareFrames() const;

    U64 getDeviceId() const;
    std::string getDeviceUuid() const;
    DeviceSelection getDeviceSelection() const;
    const std::vector<PhysicalDevice>& getDevices() const;

    constexpr const bool& headless() const {
        return config.headless;
    }

    constexpr VkDevice& getDevice() {
        return device;
    }

    constexpr VkPhysicalDevice& getPhysicalDevice() {
        return physicalDevice;
    }

    constexpr const VkPhysicalDeviceProperties& getPhysicalDeviceProperties() const {
        return properties;
    }

    constexpr VkInstance& getInstance() {
        return instance;
    }

    constexpr VkQueue& getGraphicsQueue() {
        return graphicsQueue;
    }

    constexpr VkQueue& getPresentQueue() {
        return presentQueue;
    }

    constexpr VkQueue& getComputeQueue() {
        return computeQueue;
    }

    constexpr U32 getGraphicsQueueFamily() const {
        return graphicsQueueFamily;
    }

    constexpr U32 getComputeQueueFamily() const {
        return computeQueueFamily;
    }

    constexpr U32 getPresentQueueFamily() const {
        return presentQueueFamily;
    }

    constexpr U32 getComputeTimestampValidBits() const {
        return computeTimestampValidBits;
    }

    constexpr VkDescriptorPool& getDescriptorPool() {
        return descriptorPool;
    }

    constexpr VkPipelineCache& getPipelineCache() {
        return pipelineCache;
    }

    constexpr VkFence& getDefaultFence() {
        return defaultFence;
    }

    constexpr VkCommandBuffer& getDefaultCommandBuffer() {
        return defaultCommandBuffer;
    }

    std::mutex& getQueueMutex(VkQueue queue);

 private:
    Config config;
    VkDevice device;
    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkPhysicalDeviceProperties properties;
    VkDescriptorPool descriptorPool;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    VkFence defaultFence;
    VkCommandBuffer defaultCommandBuffer;
    VkCommandPool defaultCommandPool;
    VkQueue graphicsQueue;
    VkQueue computeQueue;
    VkQueue presentQueue;
    std::set<std::string> supportedDeviceExtensions;
    std::set<std::string> supportedInstanceExtensions;
    std::vector<PhysicalDevice> devices;
    U64 deviceIndex = 0;
    DeviceSelection selection = DeviceSelection::Automatic;
    bool _isAvailable = false;

    struct {
        std::string deviceName;
        std::string deviceUuid;
        std::string apiVersion;
        PhysicalDeviceType physicalDeviceType;
        bool hasUnifiedMemory;
        bool supportsMultiDrawIndirect;
        bool supportsShaderInt64;
        bool supportsShaderFloat16;
        bool supportsStorageBuffer16BitAccess;
        bool supportsShaderRoundingModeRTEFloat16;
        bool supportsShaderDenormPreserveFloat16;
        bool supportsShaderFloat64;
        bool supportsPresentWait;
        U64 physicalMemory;
        U64 totalProcessorCount;
        bool lowPowerStatus;
        U64 getThermalState;
        bool canImportDeviceMemory;
        bool canImportHostMemory;
        bool canExportDeviceMemory;
        bool canShareFrames;
    } cache;

    VkDebugReportCallbackEXT debugReportCallback{};
    U32 computeQueueFamily = 0;
    U32 graphicsQueueFamily = 0;
    U32 presentQueueFamily = 0;
    U32 computeTimestampValidBits = 0;
    std::mutex graphicsQueueMutex;
    std::mutex computeQueueMutex;

    std::set<std::string> getRequiredInstanceExtensions();
    std::set<std::string> getOptionalInstanceExtensions();
    std::set<std::string> checkInstanceExtensionSupport(const std::set<std::string>& extensions);

    std::set<std::string> getRequiredValidationLayers();
    std::set<std::string> checkValidationLayerSupport(const std::set<std::string>& layers);

    std::set<std::string> getRequiredDeviceExtensions();
    std::set<std::string> getOptionalDeviceExtensions();
    std::set<std::string> checkDeviceExtensionSupport(const VkPhysicalDevice& device,
                                                      const std::set<std::string>& extensions);
    PhysicalDevice describePhysicalDevice(const VkPhysicalDevice& device,
                                          const VkPhysicalDeviceProperties& properties);
};

}  // namespace Jetstream::Backend

#endif
