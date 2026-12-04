---
name: plugin
description: >-
  Create or change an out-of-tree CyberEther plugin, the standalone Meson project that ships blocks
  and modules as a .cep bundle. Covers copying examples/plugins/blueprint, the plugin ID and its
  prefix rule, per-backend sources gated on the CyberEther dependency, tests, bundled data and
  examples, native dependencies, the manifest, bundler.py, and loading a bundle. Load for any plugin
  project; changes to the plugin loader or the gallery belong to the core and compositor skills.
---

# Plugin

A plugin is a standalone Meson project that builds blocks and modules outside the CyberEther tree. Its code uses the same APIs and registration macros as built-in code, so the `block`, `module` and `testing` skills apply unchanged. What is different is the project around it:
- the **plugin ID** prefixes everything it registers;
- CyberEther comes in as a **dependency**, which also tells the build which backends to compile;
- the build output is a **`.cep` bundle** for one CyberEther version and one CyberEther build.

The blueprint is the starting point for every plugin. It breaks a few house rules (see [Mistakes already made](#mistakes-already-made)); follow the skills, not those lines.

## Where it lives

| What | Path |
|---|---|
| Blueprint to copy | `examples/plugins/blueprint/` |
| Project, plugin metadata, bundle target | `meson.build` (`plugin_id`, `plugin_title`, `plugin_summary`, `plugin_author`, `plugin_license`) |
| Options | `meson_options.txt` (`tests`) |
| Public configs | `include/<id>/<name>/block.hh`, `module.hh` |
| Block, module, backends, tests, benchmarks | `src/<id>/<name>/` with the in-tree file names |
| Component list | `src/meson.build` (`subdir('<id>/<name>')`) |
| Test runner | `tests/meson.build`, `tests/main.cc` |
| Example flowgraphs | `examples/*.yml` |
| Bundler | `tools/bundler.py` |
| Fallback CyberEther and Catch2 | `subprojects/cyberether.wrap`, `subprojects/catch2.wrap` |
| Author docs | `docs/plugins.md` (user install docs: `docs/installing-plugins.md`) |
| Loader (read only, for exact rules) | `include/jetstream/plugin.hh`, `src/plugin.cc` |

## Shape

### Starting from the blueprint

Copy `examples/plugins/blueprint`, then rename every spelling of the ID and the component:

| Spelling | Where |
|---|---|
| `blueprint` | `plugin_id`, `src/meson.build`, folders `include/blueprint/` and `src/blueprint/`, `#include <blueprint/...>`, `plugins:` in `examples/*.yml` |
| `Blueprint` | `plugin_title`, `JST_BLOCK_DOMAIN`, test names |
| `cyberether-blueprint-plugin` | `project()` name, and the targets `cyberether_blueprint_plugin_code`, `cyberether_blueprint_plugin_cep`, `cyberether-blueprint-plugin-test-main`, `cyberether-blueprint-plugin-tests` |
| `blueprint_gain`, `BlueprintGain`, `BLUEPRINT_GAIN_*` | types, configs, impl classes, include guards, tags, `blueprint_gain_sources` |

Then replace the `gain` component with your own. It is a normal block plus module, written with the `block` and `module` skills.

### A component

```
src/<id>/<name>/
|-- block_impl.cc
|-- block_tests.cc
|-- meson.build
|-- module_benchmarks.cc
|-- module_impl.cc
|-- module_impl.hh
|-- module_impl_native_cpu.cc
`-- module_tests.cc
```

```meson
blueprint_gain_sources = files([
    'block_impl.cc',
    'module_benchmarks.cc',
    'module_impl.cc',
])

if plugin_device_cpu_enabled
    blueprint_gain_sources += files(['module_impl_native_cpu.cc'])
endif

plugin_sources += blueprint_gain_sources

plugin_test_lst += files([
    'block_tests.cc',
    'module_tests.cc',
])
```

### Adding a backend

The CyberEther dependency exports `build_id` and `backends` (a comma list of `cpu`, `cuda`, `vulkan`, `metal`, `webgpu`). Each backend gets one flag in the top `meson.build`, next to `plugin_device_cpu_enabled`:

```meson
plugin_device_cpu_enabled = 'cpu' in cyberether_backends
plugin_device_cuda_enabled = 'cuda' in cyberether_backends
if not plugin_device_cpu_enabled and not plugin_device_cuda_enabled
    error('This CyberEther build has no backend that the plugin implements.')
endif
```

The component compiles the backend file behind its flag, and the `summary()` at the end of `meson.build` lists the flag next to `'CPU'`:

```meson
if plugin_device_cuda_enabled
    blueprint_gain_sources += files(['module_impl_native_cuda.cc'])
endif
```

C++ code reads the same build as `JETSTREAM_BUILD_ID`.

### Bundled files

Code finds its own files through `Plugin::Path(id)`, the install folder, laid out like the bundle. It works from the moment the library opens, including inside static registrations:

```cpp
#include <jetstream/plugin.hh>

const auto root = Jetstream::Plugin::Path("blueprint");
const auto table = root / "data" / "taps.bin";
```

### Example flowgraph

An example names the plugins it needs and gives every node its full target. From `examples/gain.yml`:

```yaml
---
version: 2

title: Blueprint Gain
summary: Demonstrates the CyberEther plugin blueprint gain block.
description: A minimal flowgraph that routes a generated signal through the bundled blueprint gain block.

plugins:
  - blueprint

graph:
  - name: blueprint_gain
    module: blueprint_gain
    device: cpu
    runtime: native
    provider: generic
    config:
      gain: 2
    input:
      signal: '${graph.signal_generator.output.signal}'
```

Every example is listed in `plugin_examples` in `meson.build`, which passes it to the bundler.

### Bundle and manifest

`meson compile` builds the plugin library and runs `tools/bundler.py`, which writes the bundle and its `manifest.yml`:

```
<id>-<version>-cyberether-<cyberether version>-<build id>.cep
|-- manifest.yml
|-- lib/<id>.<so|dylib|dll>
|-- lib/...            bundled native libraries
|-- data/...           read-only files
`-- examples/*.yml
```

```yaml
id: blueprint
title: Blueprint
version: 0.1.0
cyberether: 2.0.0
build: macos-arm64
summary: A minimal gain block to start new plugins from.
author: CyberEther
license: MIT
```

Metadata comes from the `plugin_*` variables in `meson.build`. Extra files go through more bundler arguments in `plugin_bundle_args`: `--lib-file` for `lib/`, `--data` for `data/`, `--example` for examples. Each can be repeated.

## Names

| Thing | Form | Example |
|---|---|---|
| Plugin ID | 1 to 32 lowercase letters and digits, starting with a letter | `blueprint` |
| Block and module type | `<id>_<name>`, the same as the component folder path | `blueprint_gain` |
| Provider of an implementation for a built-in type | `<id>_<name>` | `blueprint_fast` for a CUDA `fft` |
| Config | `Blocks::<Id><Name>`, `Modules::<Id><Name>` | `Blocks::BlueprintGain` |
| Impl classes | the `module` skill's names, from the config | `BlueprintGainImpl`, `BlueprintGainImplNativeCpu` |
| Block domain | the plugin title | `JST_BLOCK_DOMAIN("Blueprint")` |
| Include guard | the path under `include/` or `src/`, uppercased, with `_HH` | `BLUEPRINT_GAIN_BLOCK_HH`, `BLUEPRINT_GAIN_MODULE_IMPL_HH` |
| Log tags | the `conventions` tags with the registered type | `[MODULE_BLUEPRINT_GAIN]`, `[MODULE_BLUEPRINT_GAIN_NATIVE_CPU]` |
| Test tags | the `testing` tags, with the plugin ID as the domain | `[modules][blueprint_gain]`, `[modules][blueprint][blueprint_gain][block]` |
| Backend flag | `plugin_device_<backend>_enabled` | `plugin_device_cuda_enabled` |
| Test binary | `cyberether-<id>-<name>-<module or block>-tests` | `cyberether-blueprint-gain-module-tests` |
| Bundle | `<id>-<version>-cyberether-<cyberether version>-<build id>.cep` | `blueprint-0.1.0-cyberether-2.0.0-linux-x86_64.cep` |

## Rules

- **Everything carries the ID.** The loader rejects a plugin that registers:
  - a block type without the `<id>_` prefix;
  - a module whose type is not a new `<id>_` type, unless its provider starts with `<id>_`.

  An implementation for a built-in type is therefore registered with an `<id>_` provider, never with `"generic"` or `"samurai"`.
- **Same code as in-tree.** Registration uses `JST_REGISTER_BLOCK`, `JST_REGISTER_MODULE` and `JST_BENCHMARKS`, as in the `block` and `module` skills. Static registrations drain when the library opens, so there is no exported entry point.
- **One build per bundle.** A bundle loads only into the exact CyberEther version (`cyberether`) and build (`build`) it was compiled against. To ship several builds, configure and bundle once per build.
- **Backends come from the dependency.** Compile a backend file only behind its `plugin_device_<backend>_enabled` flag, and fail with `error()` when the build has none of the plugin's backends. Never hard-code a backend list.
- **The manifest is strict.** Unknown keys are rejected. Leave `diagram` (`--diagram`) out while the plugin targets a CyberEther version released before the key existed.
- **The bundle is strict.** Only `manifest.yml`, `lib/`, `data/` and `examples/` at the top level, no symbolic links, and each path once. The bundler enforces the size limits listed in `docs/plugins.md`. Always build bundles with `tools/bundler.py`, never by hand.
- **Native dependencies need no setup on the user's machine.**
  - Link third-party libraries statically when possible.
  - Otherwise put them in `lib/` under their real soname, with an `$ORIGIN` run path on Linux, `@rpath`/`@loader_path` on macOS (sign again after changing them), and next to the library on Windows.
  - A library needed only sometimes, such as one backend's vendor SDK, is opened at first use from `Plugin::Path(id) / "lib"`, so the rest of the plugin loads without it.
- **Data files are read through `Plugin::Path`,** never through a path relative to the working directory or the source tree.
- **Tests live beside the component** and are listed in its `plugin_test_lst`. `tests/meson.build` builds one executable per file. They follow the `testing` skill.
- **Keep `docs/plugins.md` and the blueprint in step.** A change to the plugin build, the bundler or the manifest updates both, and the blueprint's `README.md`.

## Running

```sh
cd examples/plugins/blueprint
meson setup build
meson compile -C build
meson test -C build --suite plugin --print-errorlogs
```

- `meson setup build -Dtests=false` skips the tests when Catch2 is not needed.
- Without an installed CyberEther, Meson fetches it through `subprojects/cyberether.wrap`.
- The bundle is written to `build/`, named as in [Names](#names). The raw library in `build/` is an intermediate.

Loading a bundle in CyberEther is the user's step (the `conventions` skill: never launch the application). Hand them the command:

```sh
cyberether --plugin build/<bundle>.cep
cyberether benchmark <id>_<name> --plugin build/<bundle>.cep
```

While iterating, they rebuild and use **Reload** on the plugin's detail page, or **CyberEther** > **Developer** > **Reload Plugins**.

## Mistakes already made

| Done | Do instead |
|---|---|
| Blueprint `module_impl_native_cpu.cc` logs `[BLUEPRINT_GAIN_NATIVE_CPU]` | `[MODULE_BLUEPRINT_GAIN_NATIVE_CPU]` |
| Blueprint headers and block indent access labels by two spaces (`  public:`) | One space (` public:`) |
| Blueprint `module_tests.cc` names sections without the provider | Device, runtime and provider in every `DYNAMIC_SECTION` |
| Blueprint tests are tagged `[blueprint][gain][module]` | `[modules][blueprint_gain]` plus a topic |
| Blueprint `README.md` names the bundle `build/blueprint-<version>-<build-id>.cep` | The name `meson.build` writes: `<id>-<version>-cyberether-<cyberether version>-<build id>.cep` |

## Checklist

- [ ] Every spelling of `blueprint` and `gain` is renamed, including Meson project and target names.
- [ ] Every block and module type starts with `<id>_`. Implementations for built-in types use an `<id>_` provider.
- [ ] Block, module and tests follow the `block`, `module` and `testing` skills, with tags and section names from [Names](#names).
- [ ] Each backend file is behind its `plugin_device_<backend>_enabled` flag, and the build errors when no backend is available.
- [ ] Data files are read through `Plugin::Path`. Native dependencies are static or bundled in `lib/`.
- [ ] Examples are listed in `plugin_examples` and name the plugin under `plugins:`.
- [ ] `meson compile` writes the bundle, and `meson test --suite plugin` passes.
- [ ] `docs/plugins.md`, the blueprint and its `README.md` still agree.
