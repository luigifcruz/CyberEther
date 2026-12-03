---
name: viewport
description: Add or change a CyberEther viewport - the window or offscreen target the renderer presents into (GLFW, Headless, iOS) and frame capture - as a Platform<DeviceType::D> specialization of Adapter<D>. Covers the Generic/Adapter/Platform template shape, per-device swapchain API, files, ids and names, input and clipboard through the Platform hooks, availability flags, and consistency across platforms. Load when touching include/jetstream/viewport or src/viewport.
---

# Viewport

A viewport is where frames go. For a window, that is the swapchain, events, input, clipboard and cursor. For headless, it is an offscreen image. Three layers stack up:

| Layer | Type | Holds |
|---|---|---|
| `Viewport::Generic` | abstract class | What every viewport offers: `create`, `destroy`, sizes, scale, `pollEvents`, `waitEvents`, input, the nested `Platform` hooks |
| `Viewport::Adapter<D>` | specialization per render device | The device's present API: swapchain, drawables, semaphores |
| `Viewport::<Platform><D>` | specialization per platform and device | The real implementation (`GLFW<DeviceType::Vulkan>`, `Headless<DeviceType::Metal>`) |

`Instance` builds one (`std::make_shared<Viewport::Headless<D>>(viewportConfig)`) and hands it to `Render::WindowImp<D>`.

## Where it lives

| What | Path |
|---|---|
| `Viewport::Config`, `Generic` | `include/jetstream/viewport/adapters/generic.hh`, `src/viewport/generic.cc` |
| Device adapters | `include/jetstream/viewport/adapters/<device>.hh` |
| Platform template declaration | `include/jetstream/viewport/platforms/<platform>/generic.hh` |
| Platform specialization | `include/jetstream/viewport/platforms/<platform>/<device>.hh`, `src/viewport/<platform>/<device>.cc` |
| Platform helpers | `src/viewport/<platform>/tools/` |
| Frame capture | `include/jetstream/viewport/capture/<device>.hh`, `src/viewport/capture/` |
| Umbrella include | `include/jetstream/viewport/base.hh`, one block per platform behind its flags |
| meson | Windowed platforms set `JETSTREAM_VIEWPORT_<PLATFORM>_AVAILABLE` in `src/viewport/<platform>/meson.build` (GLFW, iOS). Headless has no platform flag and builds whenever its backend is available |
| Construction | `src/instance.cc` (`buildHeadless`, the GLFW lambda) |

## Shape

```cpp
// platforms/headless/generic.hh
namespace Jetstream::Viewport {

template<DeviceType DeviceId>
class Headless : Adapter<DeviceId> {};

}  // namespace Jetstream::Viewport
```

```cpp
// platforms/headless/vulkan.hh
namespace Jetstream::Viewport {

template<>
class Headless<DeviceType::Vulkan> : public Adapter<DeviceType::Vulkan> {
 public:
    explicit Headless(const Config& config);
    virtual ~Headless();

    std::string id() const {
        return "headless";
    }

    std::string name() const {
        return "Headless (Vulkan)";
    }

    constexpr DeviceType device() const {
        return DeviceType::Vulkan;
    };

    Result create();
    Result destroy();

    Result createSwapchain();
    Result destroySwapchain();

    Result waitEvents();
    Result pollEvents();
    bool keepRunning();

    Result nextDrawable(VkSemaphore& semaphore);
    Result commitDrawable(std::vector<VkSemaphore>& semaphores);

 private:
    static constexpr U32 kImageCount = 2;

    U32 _currentDrawableIndex = 0;
    VkExtent2D extent = {};
    std::array<VkImage, kImageCount> images = {};
    std::atomic<bool> running{true};
};

}  // namespace Jetstream::Viewport
```

```cpp
// base.hh
#ifdef JETSTREAM_VIEWPORT_GLFW_AVAILABLE
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include "jetstream/viewport/platforms/glfw/vulkan.hh"
#endif
#endif
```

## Names

| Thing | Form | Example |
|---|---|---|
| Platform class | The platform name as a template on `DeviceType` | `GLFW<D>`, `Headless<D>`, `iOS<D>` |
| Folder | lowercase platform | `glfw/`, `headless/`, `ios/` |
| Files | `<device>.hh` / `<device>.cc`, plus `generic.hh` | `headless/vulkan.cc` |
| `id()` | lowercase platform | `"glfw"`, `"headless"` |
| `name()` | `"<Platform> (<Device>)"` | `"GLFW (Vulkan)"`, `"Headless (Metal)"`, `"iOS (Native)"` (iOS has one device and says `Native`) |
| Swapchain methods | Same names on every platform of a device | `createSwapchain`, `nextDrawable`, `commitDrawable`, `getSwapchainExtent` |
| Tags | Copy the sibling: windowed platforms log `[VULKAN]`/`[METAL]`, headless logs `[HEADLESS-VULKAN]`, capture logs `[CAPTURE]` | |
| Flags | `JETSTREAM_VIEWPORT_<PLATFORM>_AVAILABLE` for windowed platforms only | `JETSTREAM_VIEWPORT_GLFW_AVAILABLE`, `JETSTREAM_VIEWPORT_IOS_AVAILABLE` |

## Rules

- **Same API on every platform.** A new platform implements every pure virtual of `Generic` and of its device `Adapter<D>`, with the same method names and the same `Result` semantics. A method that does not apply (vsync on headless) still exists and does the neutral thing.
- **Device code only through the adapter.** Use the swapchain and drawables API of `Adapter<D>`, and nothing device-specific in `Generic`.
- **Queue access through the backend.** Present, submit and wait-idle go through `QueuePresent`, `QueueSubmit`, `QueueWaitIdle` and `DeviceWaitIdle` in `backend/devices/vulkan/helpers.hh`. Never lock a backend mutex by hand.
- **Input and system services through `Platform`.** Time, poll, cursor, clipboard and focus are implemented in the nested `Generic::Platform` and attached with `attachPlatform`. Sakura and the compositor never call the viewport directly.
- **Sizes and scale** are reported through `displaySize()`, `framebufferSize()`, `contentScale()` and `scalePolicy()`, in the units `Render::WindowMetrics` expects.
- **Threads.** Resize requests from another thread go through atomics plus a mutex-guarded requested extent, as `Headless<Vulkan>` does (`resizeRequested`, `extentMutex`).
- **Availability.** A windowed platform compiles only behind its platform flag and the backend flag. Headless compiles behind the backend flag alone. Both apply in meson and in `base.hh`.
- **Include guards** follow the siblings (`JETSTREAM_VIEWPORT_PLATFORM_HEADLESS_VULKAN_HH`).

## Mistakes already made

| Done | Do instead |
|---|---|
| Headless, GLFW and capture Vulkan code locked the queue mutex by hand around `vkQueueSubmit` and `vkQueuePresentKHR` | `QueueSubmit`, `QueuePresent` |
| Two queue-mutex accessors used interchangeably across viewports | One accessor, used inside backend helpers |

## Checklist

- [ ] `<Platform><DeviceType::D> : Adapter<D>` with every `Generic` and `Adapter<D>` method.
- [ ] `id()` and `name()` follow the table.
- [ ] Files under `platforms/<platform>/` and `src/viewport/<platform>/`, included from `base.hh` behind the platform flag (windowed platforms) and the backend flag.
- [ ] No hand-locked queue, and no device code outside the specialization.
- [ ] `Instance` builds it the same way as the siblings.
