---
name: backend
description: Change or extend a CyberEther device backend (CPU, CUDA, Metal, Vulkan, WebGPU), the process-wide device state behind Backend::State<D>(). Covers the per-device class and its accessors, capability queries, helpers and check macros, one accessor per resource, locking inside helpers, and availability flags. Load when adding a device capability, a queue/submission helper, or anything that reaches device state.
---

# Backend

A backend owns one device for the whole process. That covers the instance, the physical device, queues, pools, caches, and what the device can do. Everyone else reaches it through `Backend::State<D>()` and the device's helper header. They never reach it through their own copies.

## Where it lives

| What | Path |
|---|---|
| State access, config, instance | `include/jetstream/backend/base.hh`, `config.hh`, `src/backend/base.cc` |
| Device class | `include/jetstream/backend/devices/<device>/base.hh`, `src/backend/devices/<device>/base.cc` |
| Helpers and check macros | `include/jetstream/backend/devices/<device>/helpers.hh` |
| Device selection | `src/backend/devices/selection.hh` |
| meson | `src/backend/devices/<device>/meson.build`, behind `JETSTREAM_BACKEND_<DEVICE>_AVAILABLE` |

## Shape

```cpp
namespace Jetstream::Backend {

class JETSTREAM_API Vulkan {
 public:
    explicit Vulkan(const Config& config);
    ~Vulkan();

    bool isAvailable() const;
    std::string getDeviceName() const;
    U64 getPhysicalMemory() const;

    bool hasUnifiedMemory() const;
    bool supportsPresentWait() const;
    bool canImportHostMemory() const;

    constexpr VkDevice& getDevice() {
        return device;
    }

    constexpr const VkPhysicalDeviceProperties& getPhysicalDeviceProperties() const {
        return properties;
    }

    constexpr VkQueue& getComputeQueue() {
        return computeQueue;
    }

 private:
    VkDevice device;
    VkPhysicalDeviceProperties properties;
    VkQueue computeQueue;
    bool _isAvailable = false;

    struct {
        std::string deviceName;
        bool hasUnifiedMemory;
        U64 physicalMemory;
    } cache;
};

}  // namespace Jetstream::Backend
```

Callers:

```cpp
auto& vulkan = Backend::State<DeviceType::Vulkan>();
const auto& properties = vulkan->getPhysicalDeviceProperties();

JST_CHECK(Backend::ExecuteOnce(vulkan->getDevice(),
                               vulkan->getComputeQueue(),
                               vulkan->getDefaultFence(),
                               vulkan->getDefaultCommandBuffer(),
                               [&](VkCommandBuffer& commandBuffer) {
    // record
    return Result::SUCCESS;
}));
```

## Names

| Thing | Form | Example |
|---|---|---|
| Device class | Device name in `Jetstream::Backend` | `Vulkan`, `CUDA`, `Metal` |
| Handle accessors | `get<Thing>()` | `getDevice()`, `getComputeQueue()`, `getPipelineCache()` |
| Info accessors | `get<Thing>()` | `getDeviceName()`, `getApiVersion()` |
| Capabilities | `has<Thing>()`, `supports<Feature>()`, `can<Action>()` | `hasUnifiedMemory()`, `supportsMultiDrawIndirect()`, `canImportHostMemory()` |
| Helpers | PascalCase free functions in `helpers.hh` | `FindMemoryType`, `ExecuteOnce`, `SubmitOnce`, `LoadShader` |
| Check macros | `JST_<API>_CHECK(call, callback)` | `JST_VK_CHECK`, `JST_CUDA_CHECK`, `JST_NVRTC_CHECK` |
| Tags | `[VULKAN]`, `[CUDA]`, `[METAL]`, `[WEBGPU]` | |

## Rules

- **One accessor per resource.** Each handle, lock or property has exactly one way to reach it: a member accessor on the device class. Do not add a free function next to a member, or a member next to a free function.
- **Every queue operation has one locking helper** in `backend/devices/vulkan/helpers.hh`, and render, viewport, runtime and module code call it instead of touching the queue mutex:

  | Operation | Helper |
  |---|---|
  | Record, submit and wait once | `ExecuteOnce`, `SubmitOnce` (existing) |
  | Per-frame submit with the caller's fence | `QueueSubmit` |
  | Present | `QueuePresent` |
  | Wait for the queue to go idle | `QueueWaitIdle` |
  | Wait for the whole device to go idle | `DeviceWaitIdle` |

  Each helper takes the lock itself and keeps the Vulkan result codes and synchronization of the call it wraps. A new kind of queue operation gets a new helper here, named `Queue<Verb>` (or `Device<Verb>` when it waits on the whole device). The helpers are declared in `helpers.hh` and defined in `src/backend/devices/vulkan/base.cc`.
- **Only queue helpers call `getQueueMutex(queue)`.** The device owns the locks. Roles sharing a queue share its lock. A device-wide wait takes each distinct lock once.
- **Match command pools to their queues.** Use the cached graphics family for rendering and capture, and the compute family for the native runtime. The backend prefers a dedicated compute family with timestamps and falls back to the graphics family when no dedicated family exists. Tensor buffers use concurrent sharing when the two families differ. Swapchain images use only the graphics and presentation families. Sharing across families still requires synchronization between dependent submissions.
- **Query once, cache in the backend.** Properties, limits and capabilities are read at initialization and stored in the class. Callers use the accessor and never call `vkGetPhysicalDevice*`, `cudaGetDeviceProperties` or the like themselves.
- **Capabilities are flags, not guesses.** A feature some devices lack gets a `supports*`/`can*`/`has*` query. Callers branch on it and never on a device name.
- **Errors are `Result`.** Wrap API calls in `JST_VK_CHECK`/`JST_CUDA_CHECK` with a callback that logs with the device tag. The `_THROW` variants are only for constructors.
- **Availability flags.** All backend code compiles only under `JETSTREAM_BACKEND_<DEVICE>_AVAILABLE`, which meson sets.

## Mistakes already made

| Done | Do instead |
|---|---|
| The Vulkan queue mutex got two accessors, `VulkanQueueMutex()` (free) and `getQueueMutex()` (member), used interchangeably | `getQueueMutex(queue)`, called only inside the queue helpers |
| Render, viewport and the Vulkan runtime locked the queue mutex by hand at 8 call sites, around `vkQueueSubmit`, `vkQueuePresentKHR` and `vkQueueWaitIdle` | `QueueSubmit`, `QueuePresent`, `QueueWaitIdle` |
| A Samurai port called `vkGetPhysicalDeviceProperties` itself | A query on `SamuraiRuntimeContext<D>`, which reads `getPhysicalDeviceProperties()` |

## Checklist

- [ ] New device state is a private member with one `get*`/`has*`/`supports*`/`can*` accessor.
- [ ] Every queue operation goes through a `helpers.hh` helper that locks internally. Nothing else touches the mutex.
- [ ] Properties are queried once, at initialization.
- [ ] Calls are wrapped in the device check macro, with the device tag.
- [ ] Everything sits behind the availability flag.
