---
name: core
description: Change CyberEther's core - Registry (module/block/benchmark registration, targets, module requirements), Flowgraph (block lifecycle, config, view), Scheduler, Plugin, Instance, and the agent tools that drive them. Covers static registration, target discovery and default-target rules shared by every frontend, child-module target overrides, and core tests. Load when touching src/registry.cc, flowgraph*, scheduler*, plugin*, instance*, or src/agent/tools.
---

# Core

Core is the layer every frontend talks to:
- the **Registry** knows what exists;
- the **Flowgraph** owns the blocks of one graph and their lifecycle;
- the **Scheduler** runs it;
- **Plugin** loads more of everything;
- **Instance** ties it to a window.

The compositor (UI) and the agent tools (LLM) are two frontends over the same calls. They must behave the same.

## Where it lives

| What | Public | Private | Tests |
|---|---|---|---|
| Registry | `include/jetstream/registry.hh` | `src/registry.cc` | `tests/core/registry/registry.cc` |
| Flowgraph, view, environment, metadata | `include/jetstream/flowgraph*.hh` | `src/flowgraph*.cc` | `tests/core/flowgraph/` |
| Block and module base | `include/jetstream/block*.hh`, `module*.hh`, `detail/` | `src/block*.cc`, `src/module*.cc` | `tests/core/lifecycle/` |
| Scheduler | `include/jetstream/scheduler*.hh` | `src/scheduler*.cc` | `tests/core/runtime/scheduler.cc` |
| Plugins | `include/jetstream/plugin.hh` | `src/plugin*.cc` | `tests/core/extensions/` |
| Instance | `include/jetstream/instance*.hh` | `src/instance*.cc` | `tests/core/application/` |
| Parser (config maps, YAML) | `include/jetstream/parser*.hh` | `src/parser_*.cc` | `tests/core/serialization/` |
| Agent tools | `include/jetstream/agent/tools.hh` | `src/agent/tools/<tool>.cc`, `support/` | `tests/agent/tools/` |

## Shape

### Registration

Registration is static and deferred. The macros queue a callback, and the registry drains the queue on first lookup.

```cpp
JST_REGISTER_MODULE(FoldImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");
JST_REGISTER_BLOCK(FoldImpl, {"fold"});
JST_REGISTER_BLOCK(FlattenImpl,
                   {"flatten"},
                   {"duplicate", true});
JST_REGISTER_BLOCK_NO_MODULES(NoteImpl);
JST_REGISTER_BLOCK(ReceiverImpl,
                   {"rrc_filter"},
                   {"packet_deframer", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});
```

A `BlockModuleRequirement` is `{type, conditional, device, runtime, provider}`:
- `conditional` is `true` when the block creates that module only in some configurations (`core/flatten`);
- an empty target means "follow the block";
- a filled target pins that child module, and the block must pass the same target to the six-argument `moduleCreate` overload.

A block with no child modules registers with `JST_REGISTER_BLOCK_NO_MODULES`. A plain `JST_REGISTER_BLOCK` with an empty list requires a module of the block's own type.

### Lookup

```cpp
std::shared_ptr<Module> module;
JST_CHECK(Registry::BuildModule("fold", device, runtime, provider, module));

const auto modules = Registry::ListAvailableModules("fold", DeviceType::CUDA);
const auto blocks = Registry::ListAvailableBlocks();
const auto targets = Registry::ListAvailableBlockTargets("fold");
```

- **`BuildModule` is exact.** It builds only the module registered for that device, runtime and provider.
- **Block children go through `BuildBlockModule`** (`Block::Impl::moduleCreate` does this). A provider without a module of that type falls back to the device's `"generic"` module.
- **The registry owns the default target.** `ListAvailableBlockTargets` lists targets grouped by device, and puts the preferred one first on each device:
  1. native runtimes;
  2. then targets that can build every child, conditional ones included;
  3. then `"generic"`.

  The picker and the agent tools take the first target on a device as its default. They never sort targets themselves.

### Flowgraph

```cpp
JST_CHECK(flowgraph->blockCreate("fold", "fold", config, inputs));

Parser::Map saved;
JST_CHECK(flowgraph->blockConfig("fold", saved));

Flowgraph::View::BlockData block;
JST_CHECK(flowgraph->view().block("fold", block));
```

## Names

| Thing | Form | Example |
|---|---|---|
| Registry queries | `ListAvailable<Things>`, `Build<Thing>`, `Register<Thing>`, `Unregister<Thing>` | `ListAvailableBlockTargets` |
| Flowgraph block operations | `block<Verb>` | `blockCreate`, `blockConfig`, `blockDestroy` |
| Agent tool file | `src/agent/tools/<noun>.cc`, in `Jetstream::Agent::Detail` | `patch.cc`, `catalog.cc` |
| Tags | `[REGISTRY]`, `[FLOWGRAPH]`, `[SCHEDULER]`, `[SCHEDULER_SYNCHRONOUS]`, `[BLOCK]`, `[MODULE]`, `[PLUGIN]` | |

## Rules

- **Frontend rules live here.** If the compositor and the agent tools both need a rule, it is a `Registry` or `Flowgraph` function, and both call it. Examples:
  - the default target for a new block;
  - target ordering (native before Python, generic before Samurai), which the picker currently does in `IsPreferredTarget`;
  - name generation;
  - which targets are valid.

  A rule written in a presenter or a tool drifts. The other frontend then behaves differently.
- **Frontends do not re-filter registry results.** If a frontend needs a different list, add the query to the registry.
- **Targets pinned in one place are honored everywhere.** A child module override is declared in `JST_REGISTER_BLOCK` and passed to `moduleCreate`. Target discovery and flowgraph export read the registration, not the block code.
- **Lifecycle errors are explicit.**
  - A block that fails becomes `Errored` with its last log line as the diagnostic.
  - Downstream blocks become `Incomplete`.
  - Never swallow a `Result`.
- **The scheduler never blocks.** Modules yield with `YIELD`/`TIMEOUT`, sources answer `hasPendingCompute()` immediately, and frames stay aligned (see `docs/module-contract.md`).
- **Every registration kind stays deferred.** Do not call into the registry from static initializers except through the macros.
- **Agent tools are thin.** They parse arguments, call core, and serialize results through `src/agent/tools/support/`. A tool contains no rule that the compositor would also need.

## Mistakes already made

| Done | Do instead |
|---|---|
| The default-target rule (`IsPreferredTarget`: native first, generic first) was written in the compositor picker, so the agent tools picked targets differently | A `Registry` query used by the picker and by `patch.cc`/`serialize.cc` |
| Picker tests named after C++ identifiers, without `[core]` | Sentence names, `[core][compositor][picker]` |

## Checklist

- [ ] Any rule two frontends share is a core function, called by both.
- [ ] Registrations use the macros and list every child module, with pinned targets where needed.
- [ ] No frontend-side filtering of registry results.
- [ ] Tags match the subsystem.
- [ ] Tests under `tests/core/<area>`, tagged `[core][<area>]`.
