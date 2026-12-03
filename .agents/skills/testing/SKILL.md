---
name: testing
description: >-
  How CyberEther tests are written, named, tagged, placed, and run. Covers Catch2 file shape, module
  tests over every registered implementation with DYNAMIC_SECTION (device, runtime and provider),
  parity tests, block tests with FlowgraphFixture, core tests under tests/core, runtime skips for
  unavailable devices, self-contained fixtures, and build/run commands. Load before adding or changing
  any test.
---

# Testing

Tests use Catch2. Module and block tests live next to the code they test. Everything else lives under `tests/`. A feature is not done until its tests are in the same change and pass. Every new module ships a `module_tests.cc`, and every new block ships a `block_tests.cc`.

## Where it lives

| Test | File | Registered in | Binary |
|---|---|---|---|
| Module | `src/domains/<domain>/<name>/module_tests.cc` | `module_test_lst` in the module's `meson.build` | `build/tests/modules/jetstream-modules-<domain>-<name>-module-tests` |
| Block | `src/domains/<domain>/<name>/block_tests.cc` | same | `build/tests/modules/jetstream-modules-<domain>-<name>-block-tests` |
| Core area | `tests/core/<area>/<topic>.cc` | `core_test_domains` in `tests/core/meson.build` | `build/tests/core/jetstream-core-<area>-tests` |
| Sakura | `tests/core/sakura/<family>.cc` | same | `build/tests/core/jetstream-core-sakura-tests` |
| Hardware | `tests/hardware/` | `tests/hardware/meson.build` | |

| Helper | Where |
|---|---|
| `TestContext` (one module, one target) | `include/jetstream/testing.hh` |
| `FlowgraphFixture` (`flowgraph`, `viewBlock(name)`) | `tests/support/flowgraph_fixture.hh` |
| Other fixtures (surface, synthetic graph, scripted radio) | `tests/support/` |

## Shape

### Module test

A module test runs every registered implementation in a `DYNAMIC_SECTION` named after its full target: device, runtime and provider. A new backend is then tested automatically, and a failure names its target. Without the provider, generic CUDA and Samurai CUDA get the same section name.

```cpp
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "jetstream/testing.hh"
#include "jetstream/registry.hh"
#include "jetstream/domains/dsp/fold/module.hh"

using namespace Jetstream;

TEST_CASE("Fold - 1D CF32 Uniform", "[modules][fold][cf32]") {
    auto implementations = Registry::ListAvailableModules("fold");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("fold", impl.device,
                            impl.runtime, impl.provider);

            Modules::Fold config;
            config.size = 4;
            ctx.setConfig(config);

            Tensor input;
            REQUIRE(input.create(DeviceType::CPU, DataType::CF32, {16}) == Result::SUCCESS);
            ctx.setInput("buffer", input);

            REQUIRE(ctx.run() == Result::SUCCESS);

            const Tensor& output = ctx.output("buffer");
            REQUIRE(output.shape(0) == 4);
        }
    }
}
```

### Parity test

Compute the reference first, outside the sections. Catch reruns the test case once per section, so a reference built inside one section is gone in the next. Then compare every implementation in its own `DYNAMIC_SECTION`:

```cpp
const std::vector<CF32> reference = ComputeFoldReference(signal, kSize);

for (const auto& impl : Registry::ListAvailableModules("fold")) {
    DYNAMIC_SECTION("Device: " << impl.device
                    << " Runtime: " << impl.runtime
                    << " Provider: " << impl.provider) {
        // run the module, then compare with reference
    }
}
```

The reference is a plain C++ function in the test's anonymous namespace, or the CPU implementation run through its own `TestContext`.

### Block test

```cpp
#include <catch2/catch_test_macros.hpp>

#include "flowgraph_fixture.hh"
#include "jetstream/domains/dsp/fold/block.hh"
#include "jetstream/domains/dsp/signal_generator/block.hh"

using namespace Jetstream;

TEST_CASE_METHOD(FlowgraphFixture,
                 "Fold block reconfigures size in place",
                 "[modules][dsp][fold][block]") {
    Parser::Map sourceConfig;
    sourceConfig["bufferSize"] = std::string("64");
    REQUIRE(flowgraph->blockCreate("src", "signal_generator", sourceConfig, {}) == Result::SUCCESS);

    TensorMap inputs;
    inputs["buffer"].requested("src", "signal");

    Parser::Map foldConfig;
    foldConfig["size"] = std::string("16");
    REQUIRE(flowgraph->blockCreate("fold", "fold", foldConfig, inputs) == Result::SUCCESS);

    Parser::Map reconfig;
    reconfig["size"] = std::string("8");
    REQUIRE(flowgraph->blockReconfigure("fold", reconfig) == Result::SUCCESS);
}
```

- Name configs `sourceConfig`, or after the block (`foldConfig`).
- Build reconfigure maps as a `Parser::Map`.
- Separate the create, reconfigure, disconnect and reconnect steps with blank lines.
- A block test that covers several devices gets them from `Registry::ListAvailableBlockTargets(type)` (as `src/domains/dsp/spectrum_engine/block_tests.cc` does), never from an `#ifdef`-built device list.

### Skipping what is not built

Skip at run time, in the form the file already uses:
- `SUCCEED("...")` and `return` (as `src/domains/core/flatten/block_tests.cc` does);
- or `SKIP("...")` (as `src/domains/core/python/block_tests.cc` does).

Never use `#ifdef` around a test body, and never use `REQUIRE_FALSE` to mark a skip.

```cpp
if (Registry::ListAvailableModules("flatten", DeviceType::CUDA).empty()) {
    SUCCEED("Required CUDA modules are unavailable in this build.");
    return;
}
```

### Fixtures

Tests are self-contained, so a clean checkout runs every case.
- **Generate input data in the test.** For a file, write it under `std::filesystem::temp_directory_path()` with a test-specific name and remove it afterwards, as `src/domains/io/file_reader/block_tests.cc` does.
- **Never reference a personal path** (`/home/...`, `~/Downloads`) or a fixed `/tmp/...` name.
- **Never shell out** to an external tool (FFmpeg) from the normal suites.
- **Optional recordings.** A test that needs a real recording reads its path from an explicitly supplied environment variable, and skips at run time when the variable is unset.

## Names

| Thing | Form | Example |
|---|---|---|
| Module test name | `"<ConfigStruct> - <case>"` (most files), or a plain sentence (some files). Keep one form per file | `"OverlapAdd - 3D CF32 Batched Heads"`, `"Phase correction tracks independent channel phases"` |
| Block and core test name | a plain sentence describing the behavior | `"Fold block creates for valid size"`, `"Registry defers every registration kind until lookup"` |
| Module tags | `[modules][<type>]` plus a dtype or topic | `[modules][fold][cf32]` |
| Block tags | `[modules][<domain>][<type>][block]` plus a topic | `[modules][dsp][fold][block][validation]` |
| Core tags | `[core][<area>]` plus a topic | `[core][registry][deferred]`, `[core][sakura][retention]`, `[core][samurai][compiler]` |
| Section name | `"Device: " << ... << " Runtime: " << ... << " Provider: " << ...` | |
| File-local helpers | PascalCase free functions in an anonymous namespace | `MakeFoldTensor`, `ComputeFoldReference` |
| File-local constants | `k` prefix, named for what they are | `kInputSize`, `kTapCount` |
| Locals | the same words as production code | `config`, `input`, `output`, `ctx`, `impl` |

Test names never contain C++ identifiers (`"PickDefaultTarget returns CUDA"`). Describe the behavior instead (`"Picker prefers CUDA when the block supports it"`).

Some existing files under `tests/core` start their tags with `[agent]`, `[render]`, `[tools]` or `[wayland]`. Leave them as they are. New core tests start with `[core]`.

## Rules

- **Loop over the registry.** A module test never hard-codes a device list. It uses `Registry::ListAvailableModules(type)` and a `DYNAMIC_SECTION` per implementation, never plain `{}` scopes or a lambda called in a loop.
- **Every tag set starts with its family:** `[modules]` for domain tests, and `[core]` for new tests under `tests/core`, Samurai included.
- **Never weaken an assertion to pass.** A failing test is a bug in the code until proven otherwise. Do not loosen tolerances, remove checks or add skips to get a green run.
- **No printing or timing in tests.** No `std::cout` and no `std::chrono` measurements. Benchmarks go in `module_benchmarks.cc`.
- **Same include order as the siblings:**
  1. Catch2;
  2. the standard library;
  3. support and project headers.
- **New core files are listed** in `core_test_domains` in `tests/core/meson.build`, in the right area.
- **Test the contract, not the implementation.** Cover:
  - validation errors through the public API (`module->create` returns `Result::ERROR` and the state is `ERRORED`);
  - shapes, attributes and values of outputs;
  - reconfigure paths;
  - sliced, offset and broadcast inputs wherever the module accepts them.
- **Braces on every loop and branch body,** as in production code.

## Running

```sh
ninja -C build
./build/tests/modules/jetstream-modules-dsp-fold-module-tests
./build/tests/modules/jetstream-modules-dsp-fold-block-tests
./build/tests/core/jetstream-core-registry-tests "[core][registry]"
meson test -C build --suite core
meson test -C build --suite modules
```

If the worktree has no `build` folder, run `meson setup build` first, with whatever toolchain environment the machine needs (sysroot `PATH`/`PKG_CONFIG_PATH`/`CPATH` on Linux, a Homebrew bison on `PATH` on macOS). Do not cap build parallelism. Run the tests of what you touched, and the full suite only when asked.

The core suites run serially. The Python runtime suite can fail intermittently, so rerun it alone before you call it a regression. What never to run or commit is in the `conventions` skill.

## Mistakes already made

| Done | Do instead |
|---|---|
| New Vulkan block tests wrapped the body in `#ifdef` with `REQUIRE_FALSE` | A runtime skip, like the CUDA test next to it |
| `module_tests.cc` ran cases in plain `{}` scopes | `DYNAMIC_SECTION` per implementation |
| Section names without the provider | Device, runtime and provider in the name |
| Samurai and picker tests used `[samurai][compiler]` with no `[core]` | `[core][samurai][compiler]` |
| Picker test named after C++ identifiers, used `kType` naming and a different include order | Sentence names, `k` constants that describe the value, sibling include order |
| Parity tests looped over implementations with a lambda and no sections, and used `cfg`, `res`, `sig` | A reference outside the sections, one `DYNAMIC_SECTION` per implementation, full-word locals |
| Block tests read recordings from a personal folder, wrote a fixed `/tmp` file and shelled out to an external tool | Generated fixtures, or an opt-in recording path from the environment |
| A block test built its device list with `#ifdef` | `Registry::ListAvailableBlockTargets` |
| A block test printed with `std::cout` and timed with `std::chrono` | Assertions only, and benchmarks in `module_benchmarks.cc` |
| 3 new modules without `module_tests.cc`, and 9 new blocks without `block_tests.cc` | Tests in the same change |
| `for (U64 i = 0; i < n; ++i) sig.at(i) = host[i];` | Braces on every loop body |

## Checklist

- [ ] Every new module has `module_tests.cc`, and every new block has `block_tests.cc`.
- [ ] Module tests loop over `ListAvailableModules` with a `DYNAMIC_SECTION` naming device, runtime and provider. Parity references are built outside the sections.
- [ ] Names and tags follow the table.
- [ ] Unavailable devices skip at run time, never with `#ifdef`.
- [ ] Fixtures are generated in the test, with no personal or fixed paths and no external tools.
- [ ] New files registered in meson.
- [ ] The build and the touched suites pass, with no assertion weakened.
