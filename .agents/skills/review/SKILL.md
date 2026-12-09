---
name: review
description: Review a CyberEther branch, PR or diff. By default, a consistency review against the existing codebase (naming, placement, shape, contracts, necessity), reported as a flat numbered list backed by existing code. When the user asks for a full PR review or a merge verdict, it also covers security and gives merge/adopt recommendations. Use when asked whether code "meets the repository standard", "is consistent", or to review a PR or branch.
---

# Review

A review answers one question by default: **does the new code do things the way the existing code already does them?** Every finding names the existing code that does it differently. If you cannot point to a precedent, it is not a finding.

A **full PR review** adds security and a merge recommendation. Do it only when the user asks for a PR verdict ("should we merge this", "full review").

## Where it lives

| Input | How to get it |
|---|---|
| Branch | `git merge-base origin/main HEAD`, then `git diff <base>...HEAD --stat`, then read every changed file in full |
| PR | `gh pr diff <n>` and `gh pr view <n>` |
| Stash or WIP | `git show <stash>^3:<path>` for untracked files, `git stash show -p <stash>` for tracked ones |
| Precedent | The skill's rules first (see the precedence rule in `conventions`), then `origin/main`, never a stale local `main` |
| Owning skills | `.agents/skills/<domain>/SKILL.md` |

## Shape

A consistency review is a flat numbered list, one line per finding, with no headers, no severity labels and no recommendations:

```text
1. The Samurai ports log with [MODULE_X_SAMURAI], while every backend file uses [MODULE_X_NATIVE_<SUFFIX>] (src/domains/dsp/fold/module_impl_native_cpu.cc).
2. impl.cc names locals modName and res, where the CUDA runtime uses name and result (src/runtime/native/cuda/impl.cc).
3. The new Vulkan block tests skip with #ifdef and REQUIRE_FALSE, unlike the SUCCEED skip in the CUDA test next to them (src/domains/core/flatten/block_tests.cc).
```

Each line has three parts:
1. what the new code does;
2. what the existing code does instead;
3. the file that proves it.

Group the same deviation across many files into one line with a count ("79 of 110 functions ...").

A full PR review adds sections after that list. See [Full PR review](#full-pr-review).

## Names

Write findings in the codebase's terms: module, block, runtime context, provider, residency, Mail, presenter, view. Name the file and the symbol, not "this part".

## Rules

### In scope

- **Naming.** Files, types, fields, locals, tags, guards, test names and tags.
- **Placement.** See [Placement](#placement).
- **Shape.** Nested `Config`, `Impl`, member order, include order, lifecycle method order, and a blank line before the final return. See [Code shape](#code-shape).
- **Contracts.** Validate/define/create split, typed submit handles, each runtime casting only to its own context, no device API in device-neutral code, async copies, and frontend rules in core.
- **Necessity.** See [Necessity](#necessity).
- **One way to do a thing.** A second accessor, upload path or kernel-source builder next to an existing one.
- **Reuse.** A re-implemented helper, with the existing helper named.
- **Prose.** See [Prose](#prose).
- **Comments.** Newly added explanatory comments in domain, block, module, compositor and Sakura code. Comments in very low-level code, such as the Samurai compiler, are fine.

### Out of scope

Leave these out unless the user asks:
- bugs and logic errors (except in a full PR review);
- intended product decisions (a minimum Vulkan version, a supported platform);
- policy opinions ("unused public API, remove it"). `main` already exports helpers and APIs without in-tree callers;
- line length.

### Necessity

Be very skeptical of new core features, methods, public APIs and abstractions.

Before accepting one:
1. Search the current code for an equivalent capability.
2. Read its implementation and call sites.
3. Check whether reuse, composition, or a change local to the affected module meets the concrete requirement without growing the core.

Require evidence of a real gap. Report an addition that duplicates or could reuse something existing, and name the existing code.

Look inside every new module and block, not only at its names and files:
- **Duplicated algorithms.** For each step the change implements (FFT, resampling, filtering, demapping, deinterleaving, Viterbi, LDPC, BCH, Reed-Solomon, CRC, descrambling), search `src/domains`. A second implementation is a finding that names the module that already has it.
- **Shared code.** An `#include "../` inside `src/domains`, a folder that registers no type, or a class used by several modules is a finding.
- **Wrappers.** A module whose work happens in a class outside its own folder is a finding.
- **Dead code.** A private function nothing calls is a finding.

### Placement

- **One module type per folder,** named after the folder. Helpers live in the folder of the module that owns them, and only that module uses them. A helper-only folder under `src/domains/<domain>/` is a finding.
- **Blocks.** A block lives in `include/jetstream/domains/<domain>/<name>/block.hh` and `src/domains/<domain>/<name>/`. The domains are:
  - `core` for tensor plumbing;
  - `dsp` for signal processing;
  - `io` for hardware or network transport;
  - `ml`;
  - `visualization` for views.
- **Modules.**
  - A module used by one block lives in that block's folder, with `module.hh` next to `block.hh` (`fold`, `constellation`).
  - A module shared by several blocks gets its own folder with only `module.hh` (`signal_view`).
  - A block built only from other blocks' modules has only `block.hh` (`lineplot`, `decimator`).
- **Source folder contents.**
  - Files: `block_impl.cc`, `module_impl.hh`, `module_impl.cc`, one `module_impl_native_<device or provider>.cc` per backend, `block_tests.cc`, `module_tests.cc`, `meson.build`.
  - Its `meson.build` adds sources to `src_lst` and tests to `module_test_lst`, in the same order as the siblings.
  - The domain `meson.build` lists `subdir()` entries alphabetically.
- **Public headers** expose entry points and config only. Domain headers (`module.hh`, `block.hh`) hold only config fields and macros, with no functions or constants. Helpers, constants and state stay in `module_impl.hh` or an anonymous namespace in a `.cc` file.
- **One module or block per file.** A source file that implements or registers a second module or block is a finding (a Samurai port registering one module per device is fine).
- **Helpers.** Before writing one, search `include/jetstream/platform.hh`, `src/tools/` and the owning skill's helper list.
- **No non-code files.** Never add a README or design doc under `src/` or `include/`.
- **`apps/ios`.** Never edit it. It is unmaintained.

### Code shape

The owning skill has the full shape. These are the points reviews miss most often:
- **Module validation.**
  - The base `validate()` checks the candidate config first, then returns success when the input is missing or has no valid shape, then checks the rank and other rules every backend shares.
  - Dtype checks live in each backend's `validate() final`, which calls the base first.
- **Errors.** One check per `JST_ERROR`, with a message that names the setting and the value. When splitting a combined check, keep the same accept and reject set.
- **Errors name only proven causes.** Every message that names a specific cause is reachable only from that cause. Trace each one back through ignored return values, null handles and failed queries. If another path can reach it, make it generic and include the library's error text.
- **`define()` in blocks.** Each `defineInterfaceConfig` argument goes on its own line, with a blank line between settings. Dropdown options use one `Parser::Map{{"label", ...}, {"value", ...}}` per line.
- **Long loops** are split into blank-line separated steps, like the siblings.
- **Tests** follow the `testing` skill: provider in every `DYNAMIC_SECTION` name, runtime skips, self-contained fixtures, and the block test style. Restyle tests, never weaken them.

### Prose

These rules apply to:
- UI labels and help strings in `define()`;
- log and error messages;
- block docs (which have more rules in the `block` skill);
- Markdown under `docs/` and in the skills;
- view text.

The rules:
- ASCII only. No em dashes, en dashes or arrows.
- No semicolons. Avoid a colon used as a semicolon.
- Never start a sentence with inline code, an acronym or a number.
- Capitalize every word of key combos (Shift+Click, Shift+Right Click).
- Name settings by their exact UI label in bold, and write lists with a serial comma.
- Drop sentences that only make sense to a reviewer, such as what an earlier version did.

### Method

1. Read the whole diff, not just the hunks.
2. For each new unit, open one or two siblings on `origin/main` that do the same job. Examples:
   - a new DSP module compares against `dsp/fold`;
   - a Samurai port compares against the `module` skill's Samurai rules and the CUDA sibling of the same module (main has no Samurai port to copy);
   - a view with its own module compares against `visualization/constellation` and `visualization/frame`;
   - a view that wraps `signal_view` compares against `visualization/lineplot`;
   - a runtime compares against `src/runtime/native/cuda`;
   - a Sakura component compares against a component of the same layer.
3. Load the skill that owns each part and check its Rules and Mistakes table. Run every check the skill asks for, such as `blockdoc.py check` for block docs.
4. Write the list. Re-read each line and delete any finding without a precedent.
5. Do not edit code during a review. Fix only the items the user names afterwards. When fixing, never change behavior: the same inputs are accepted and rejected, and outputs, readouts and saved values stay the same. List any changed error text in your report.

## Full PR review

Only when the user asks for a PR verdict.

1. **Inspect before building.** Read the source and any changed build scripts, dependency declarations and setup hooks before you configure or compile anything. If inspection finds an unsafe build or setup action, do not run it. Report it, and say which verification it prevents.
2. **Security.**
   - Trace changed inputs through validation, side effects and outputs. Read the relevant callers and failure paths, not just the changed lines.
   - Look at:
     - memory and numeric safety, allocation bounds;
     - concurrency and lifetimes;
     - injection, filesystem and network access, secrets;
     - privilege boundaries;
     - cleanup and rollback on failure.
   - For each finding, give the severity, file and line, trigger, impact and evidence.
   - Separate new regressions from pre-existing issues and optional hardening. Do not label a hypothetical concern as a confirmed vulnerability.
   - If nothing is found, say so, and state the limits (for example, static inspection only).
3. **Consistency.** Do the review above.
4. **Independent read (optional).** If the user wants a second opinion, ask an independent reviewer for a read-only review. Give it:
   - the diff, base and head;
   - this skill, and the relevant domain skills;
   - the closest siblings.

   Do not give it your conclusions. Reconcile its findings, and state any disagreement.
5. **Verify.**
   - Set up the toolchain the machine needs, then build with `ninja -C build`.
   - Check that no warning comes from a touched file.
   - Run the tests of each touched block or area.
   - Follow the `testing` skill for what not to run and when not to commit.
6. **Report.**
   - Lead with a plain summary of what the PR does, including the user-visible behavior before and after.
   - Give two separate judgments with reasons: **merge this implementation or hold it**, and **adopt the feature or behavior or reject it**. A useful feature can still have an implementation that should not merge.
   - Name blockers and conditions.
   - Then add: security findings, the consistency list, judgment calls, skipped checks, and problems noticed but not fixed.
   - Identify the reviewed head revision, and separate checks you ran from results reported by the author or CI.

## Mistakes already made

| Done | Do instead |
|---|---|
| Reported line length, the Vulkan 1.2 requirement and "unused API" as findings | Consistency only |
| Gave findings under headers with severity and "decision" framing | One flat numbered list |
| Applied a cosmetic cleanup nobody asked for | Report, then fix only the items the user marks |
| Compared against a stale local `main` | `origin/main` and the merge base |
| Called a comment in the Samurai compiler a finding | Comments are fine there |
| Checked the names, tags and folders of the stashed ATSC 3.0 code, and missed that its modules wrapped one 2,349-line class duplicating six shared modules | Look inside: search for duplicated algorithms, shared classes and dead code |

## Checklist

- [ ] Every finding names the existing code that does it differently.
- [ ] Necessity checked for every new core API.
- [ ] New modules and blocks looked inside: no duplicated algorithm, shared class, cross-folder include or dead code.
- [ ] Nothing out of scope.
- [ ] Flat numbered list, one line each.
- [ ] No code edited during the review.
- [ ] Full PR review only when asked, with security, verification and the two judgments.
