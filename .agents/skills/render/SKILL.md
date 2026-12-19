---
name: render
description: Change or extend CyberEther's render layer - the device-neutral primitives (Buffer, Texture, Program, Kernel, Surface, Draw, Vertex, Transfer, Window) with one XImp<DeviceType::D> per device, and the higher-level Render::Components. Covers the base-class + Factory + specialization shape, building through Window::build, per-device files, queue submission through backend helpers, and tags. Load when touching include/jetstream/render or src/render (not Sakura).
---

# Render

Render draws on Metal, Vulkan or WebGPU behind one device-neutral API. Each primitive the window builds (Buffer, Texture, Program, Kernel, Surface, Draw, Vertex) has three parts:
- a **base class** with a nested `Config`;
- a static `Factory<D>`;
- one **`XImp<D>` specialization** per device, which holds the API calls.

**Components** are device-neutral drawings (text, shapes, axes, maps) built only from primitives. `Transfer` and `Window` do not follow the Factory shape: `Instance` constructs `WindowImp<D>`, and transfers are batched by the window.

## Where it lives

| What | Path |
|---|---|
| Primitive base classes | `include/jetstream/render/base/<primitive>.hh`, `src/render/<primitive>.cc` |
| `XImp<D>` forward declarations | `include/jetstream/render/base/implementations.hh` |
| Device specializations | `include/jetstream/render/devices/<device>/<primitive>.hh`, `src/render/devices/<device>/<primitive>.cc` |
| Device-private helpers | `src/render/devices/<device>/` (`buffer_memory.hh`, `creation.hh`, ...) |
| Components | `include/jetstream/render/components/<name>.hh`, `src/render/components/<name>.cc` |
| Shaders | `resources/shaders/`, compiled per device by meson |
| meson | `src/render/devices/<device>/meson.build` sets `JETSTREAM_RENDER_<DEVICE>_AVAILABLE` |
| Tests | `tests/core/render/` |

## Shape

### Base primitive

```cpp
namespace Jetstream::Render {

class JETSTREAM_API Buffer : public WindowAttachment {
 public:
    enum class Target : U16 {
        VERTEX  = 1 << 0,
        STORAGE = 1 << 2,
    };

    struct Config {
        U64 size;
        Target target;
        U64 elementByteSize;
        void* buffer = nullptr;
        bool enableZeroCopy = false;
    };

    explicit Buffer(const Config& config);
    virtual ~Buffer() = default;

    const Config& getConfig() const {
        return config;
    }

    template<DeviceType D>
    static std::shared_ptr<Buffer> Factory(const Config& config) {
        return std::make_shared<BufferImp<D>>(config);
    }

 protected:
    Config config;
};

}  // namespace Jetstream::Render
```

### Device specialization

```cpp
#ifndef JETSTREAM_RENDER_VULKAN_BUFFER_HH
#define JETSTREAM_RENDER_VULKAN_BUFFER_HH

#include "jetstream/render/base/buffer.hh"
#include "jetstream/backend/base.hh"

namespace Jetstream::Render {

template<>
class JETSTREAM_API BufferImp<DeviceType::Vulkan> : public Buffer {
 public:
    explicit BufferImp(const Config& config);

    Result create() override;
    Result destroy() override;

 protected:
    constexpr const VkBuffer& getHandle() const {
        return buffer;
    }

 private:
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;

    friend class ProgramImp<DeviceType::Vulkan>;
    friend class DrawImp<DeviceType::Vulkan>;
};

}  // namespace Jetstream::Render

#endif  // JETSTREAM_RENDER_VULKAN_BUFFER_HH
```

```cpp
#include "jetstream/render/devices/vulkan/buffer.hh"
#include "jetstream/backend/devices/vulkan/helpers.hh"

namespace Jetstream::Render {

using Implementation = BufferImp<DeviceType::Vulkan>;

Implementation::BufferImp(const Config& config) : Buffer(config) {
}

Result Implementation::create() {
    // ...
    return Result::SUCCESS;
}

}  // namespace Jetstream::Render
```

### Using primitives

Build through the window, which dispatches to `Factory<D>` for the window's device. `Window::build` takes `const auto&`, so pass a typed `Config` variable (render code names it `cfg`), never a braced list. This is from `src/domains/visualization/frame/module_impl.cc`:

```cpp
{
    Render::Buffer::Config cfg;
    cfg.buffer = &FillScreenVertices;
    cfg.elementByteSize = sizeof(F32);
    cfg.size = 12;
    cfg.target = Render::Buffer::Target::VERTEX;
    JST_CHECK(window->build(fillScreenVerticesBuffer, cfg));
}
```

## Names

| Thing | Form | Example |
|---|---|---|
| Primitive | PascalCase noun in `Jetstream::Render` | `Buffer`, `Texture`, `Program` |
| Device class | `<Primitive>Imp<DeviceType::<Device>>` | `TextureImp<DeviceType::Vulkan>` |
| In-file alias | `using Implementation = <Primitive>Imp<DeviceType::<Device>>;` | |
| Component | PascalCase in `Render::Components`, derives `Generic` | `Shapes`, `Axis`, `GeoMap` |
| Device files | same name as the base header | `devices/vulkan/texture.hh` |
| Guards | `JETSTREAM_RENDER_<DEVICE>_<NAME>_HH` (no `DEVICES_`), `JETSTREAM_RENDER_BASE_<NAME>_HH` | |
| Tags | `[VULKAN]`, `[METAL]`, `[WEBGPU]` | |

## Rules

- **Device code only in `devices/<device>/`.** Base classes, components and Sakura never include a device API header and never branch on `DeviceType`. The one switch lives in `Window::build`.
- **Cross-primitive access through `friend`.** A device class exposes its handle as a `protected` getter, plus `friend` declarations for the sibling `XImp<D>` classes that need it. It never makes the handle public.
- **Queue operations through backend helpers.** Use the helpers in `backend/devices/vulkan/helpers.hh`: `ExecuteOnce`/`SubmitOnce`, `QueueSubmit`, `QueuePresent`, `QueueWaitIdle`, `DeviceWaitIdle` (see the `backend` skill). Never write `std::lock_guard` on a backend mutex in render code.
- **Device properties come from the backend** (`Backend::State<D>()->get...()`). Never query them again.
- **Uploads go through `update()`/`Transfer`.** Non-zero-copy updates respect `Buffer::UploadAlignment`.
- **Components stay device-neutral.** A component that needs a new GPU capability adds it to the primitive, for every device, or reports it unsupported through a capability query.
- **New primitive or device:** forward-declare in `implementations.hh`, add the device file to its `meson.build` list, and set the availability flag.

## Mistakes already made

| Done | Do instead |
|---|---|
| `program.cc`, `surface.cc`, `window.cc` (Vulkan) and the viewports locked the queue mutex by hand around `vkQueueWaitIdle` and `vkQueueSubmit`, 8 sites | `QueueWaitIdle`, `QueueSubmit` |
| Two accessors for that mutex used interchangeably (`Backend::VulkanQueueMutex()` and `backend->getQueueMutex()`) | `getQueueMutex(queue)`, used only inside the backend helpers |
| An example built a primitive with `window->build(buffer, {...})`, which cannot deduce | A typed `Render::Buffer::Config cfg` |

## Checklist

- [ ] Base class with nested `Config` and `Factory<D>`, plus one `XImp<D>` per supported device.
- [ ] Device API calls only in `devices/<device>/`.
- [ ] Handles shared via `protected` getters and `friend`.
- [ ] No hand-locked queue mutex, and no re-queried property.
- [ ] Guards, tags and meson lists match the siblings.
