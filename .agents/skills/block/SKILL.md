---
name: block
description: Create or change a CyberEther block, the flowgraph node users place. Covers block.hh (config, JST_BLOCK_* macros, the markdown doc in JST_BLOCK_DESCRIPTION), block_impl.cc (configure/define/create, child modules, target overrides, readouts), registration, and the blockdoc.py helper. Load whenever a block, its settings, its docs or its readouts are added or changed.
---

# Block

A block is what the user sees on the canvas. It has:
- a config, whose fields are the settings;
- ports;
- readouts;
- a markdown doc.

It does no math itself. It creates modules and wires them together. The math goes in the `module` skill.

## Where it lives

| What | Path |
|---|---|
| Public config and doc | `include/jetstream/domains/<domain>/<name>/block.hh` |
| Implementation | `src/domains/<domain>/<name>/block_impl.cc` |
| Tests | `src/domains/<domain>/<name>/block_tests.cc` |
| meson | `src/domains/<domain>/<name>/meson.build`, plus `subdir('<name>')` in `src/domains/<domain>/meson.build` (alphabetical) |
| Doc helper | `.agents/skills/block/blockdoc.py` |
| Block catalog | `docs/blocks.md`, one row per block |

The block's own module sits in the same folder (`module.hh` next to `block.hh`). A module shared by several blocks gets its own folder with no `block.hh` (`signal_view`). A block built only from other modules has no `module.hh` (`decimator`, `lineplot`).

## Shape

### `block.hh`

```cpp
#ifndef JETSTREAM_DOMAINS_DSP_FOLD_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_FOLD_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Fold : public Block::Config {
    U64 offset = 0;
    U64 size = 0;

    JST_BLOCK_TYPE(fold);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_PARAMS(offset, size);
    JST_BLOCK_DESCRIPTION(
        "Fold",
        "Folds the input signal along its sample axis.",
        "# Fold\n"
        "\n"
        "..."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_FOLD_BLOCK_HH
```

The header has fields first, then the macros in this order:
1. `TYPE`;
2. `DOMAIN`;
3. `NODE_SIZE` when needed;
4. `PARAMS`, listing every field in declaration order;
5. `DESCRIPTION`.

It holds only configuration: no functions, helpers, enums or constants. Those live in `block_impl.cc`, in an anonymous namespace.

### `block_impl.cc`

```cpp
#include <jetstream/domains/dsp/squelch/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/dsp/squelch/module.hh>

namespace Jetstream::Blocks {

struct SquelchImpl : public Block::Impl, public DynamicConfig<Blocks::Squelch> {
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Squelch> moduleConfig = std::make_shared<Modules::Squelch>();
};

Result SquelchImpl::configure() {
    moduleConfig->threshold = threshold;

    return Result::SUCCESS;
}

Result SquelchImpl::define() {
    JST_CHECK(defineInterfaceInput("signal", "Input", "Signal to be gated by squelch."));
    JST_CHECK(defineInterfaceOutput("signal", "Output", "Input signal passed through while squelch is open."));

    JST_CHECK(defineInterfaceMetric("amplitude",
                                    "Signal Level",
                                    "How strong the incoming signal is right now.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto amplitude = moduleReadout<F32>("squelch", "amplitude");
            if (!amplitude) {
                return std::string("0.000");
            }

            return jst::fmt::format("{:.2f}", *amplitude);
        }));

    JST_CHECK(defineInterfaceConfig("threshold",
                                    "Threshold",
                                    "Minimum signal level needed to open the squelch.",
                                    {{"type", "float"}, {"precision", 3}}));

    return Result::SUCCESS;
}

Result SquelchImpl::create() {
    JST_CHECK(moduleCreate("squelch", moduleConfig, {
        {"signal", inputs().at("signal")}
    }));
    JST_CHECK(moduleExposeOutput("signal", {"squelch", "signal"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(SquelchImpl, {"squelch"});

}  // namespace Jetstream::Blocks
```

| Method | Does | Does not |
|---|---|---|
| `configure()` | Copies block fields into module configs, one blank-line group per module | Validate, allocate, or read inputs |
| `define()` | Declares ports, settings and readouts, in UI order. It runs **before** `validate()`, so anything that depends on config reads `candidate()`, has no side effects, and bounds candidate-controlled port counts | Touch modules |
| `validate()` (optional) | Rules that belong to the block itself: interface choices, module selection, topology, cross-module constraints (`dsp/filter`, `dsp/decimator`) | Repeat a range, dtype, shape or axis check a module already does |
| `reconfigure()` (optional) | Applies an edit in place, or returns `Result::RECREATE` | |
| `create()` | `moduleCreate` per module in data order, `moduleExposeOutput`, then `moduleBindConfigEdit` when the view edits saved state | Compute, or repeat a module's validation |

Values a module reports with `notifyBlock` reach `configure()` and `create()` as `notice<T>(key, default)`. They survive config edits and rebuilds, and clear when an input is connected, disconnected or removed, or on `blockRecreate`.

Validation of config and inputs belongs to the module, because a module can also be built directly or by another block. A block that checks a rule its module already checks is a duplicate. `docs/block-lifecycle.md` has the full split.

### Child module on a fixed target

A child module that only exists on one target names that target in both `create()` and the registration:

```cpp
JST_CHECK(moduleCreate("packet_deframer", packetDeframerConfig, {
    {"payload", moduleGetOutput({"decoder", "payload"})},
}, DeviceType::CPU, RuntimeType::NATIVE, "generic"));
```

```cpp
JST_REGISTER_BLOCK(ReceiverImpl,
                   {"rrc_filter"},
                   {"packet_deframer", false, DeviceType::CPU, RuntimeType::NATIVE, "generic"});
```

### Registration forms

```cpp
JST_REGISTER_BLOCK(SquelchImpl, {"squelch"});
JST_REGISTER_BLOCK(FlattenImpl,
                   {"flatten"},
                   {"duplicate", true});
JST_REGISTER_BLOCK_NO_MODULES(NoteImpl);
```

- A requirement is `{type}`, or `{type, true}` when the block creates that module only in some configurations (`core/flatten`).
- A block with no child modules uses `JST_REGISTER_BLOCK_NO_MODULES`. A plain `JST_REGISTER_BLOCK` with no list registers a requirement on a module of the block's own type.

## Names

| Thing | Form | Example |
|---|---|---|
| Folder and `JST_BLOCK_TYPE` | snake_case | `phase_correction` |
| Config struct | PascalCase of the type, in `Jetstream::Blocks` | `Blocks::PhaseCorrection` |
| Impl struct | `<Config>Impl` | `PhaseCorrectionImpl` |
| Port keys | camelCase noun, often `buffer` or `signal` | `"buffer"`, `"constellation"` |
| Port and setting labels | Title Case UI words | `"Sample Rate"` |
| Child module config, single module | `moduleConfig`, or `<camelModuleType>Config` | `moduleConfig`, `foldConfig` |
| Child module config, several modules | `<camelModuleType>Config`, with a role prefix when one type repeats | `rrcFilterConfig`, `fftSignalConfig`, `castFilterConfig` |
| Module instance name in `moduleCreate` | the module type, or `<type>_<role>` when it repeats | `"fold"`, `"cast_signal"`, `"reshape_filter"` |
| Local holding a readout | the readout key | `const auto amplitude = moduleReadout<F32>("squelch", "amplitude");` |
| Error tag | `[BLOCK_<TYPE>]` | `[BLOCK_FOLD]` |

Never use generic names such as `plotConfig`, `demodConfig` or `tsConfig` when the module is `psk_demod` or `packet_deframer`.

## Rules

- **`define()` formatting.** Inside `defineInterfaceConfig` and `defineInterfaceMetric`, every argument goes on its own line, aligned under the first. A blank line separates settings. Short `defineInterfaceInput`/`Output` calls may stay on one line.
- **Dropdowns are built inline,** one `Parser::Map` per line, as in `core/arithmetic`. Never build them in a local `Parser::Sequence` with `emplace_back`, and never wrap literals in `std::string(...)`:

  ```cpp
  JST_CHECK(defineInterfaceConfig("operation",
                                  "Operation",
                                  "Arithmetic operation to apply.",
                                  {{"type", "dropdown"}, {"options", Parser::Sequence{
                                      Parser::Map{{"label", "Add"}, {"value", "add"}},
                                      Parser::Map{{"label", "Subtract"}, {"value", "sub"}},
                                  }}}));
  ```
- **Help strings are plain sentences** for the user, with no dtype or shape in parentheses ("Recovered data bytes." not "Recovered data stream (U8, 64-byte frames).").
- **Readouts read module readouts by key,** never tensor attributes or the module's impl. The module declares them with `defineReadout` (see the `module` skill), and the metric lambda calls `moduleReadout<T>("<module>", "<key>")` and handles the empty optional first. It is empty until the module is created, and when the key or type is wrong.
- **`getImpl` is only for settings.** A block may call `getImpl` on a module in its own folder to build setting formats from the module's applied state, as SDR does for its gain range and antennas. Never for readouts.
- **Rates come from the input first.** A block that needs its input's sample rate does what `io/audio` and `dsp/fm` do:
  - a private `inputRate()` reads the input's `sampleRate` attribute with `ReadAttribute`, and returns an empty optional when it is missing;
  - `configure()` passes `inputRate().value_or(sampleRate)` to the modules. Never apply it only in `create()`, because an in-place reconfigure runs `configure()` again and would push the setting back into a live module;
  - `define()` defines the Sample Rate setting only when `inputRate()` is empty;
  - `block_tests.cc` checks that the setting appears for an input without a rate and is hidden for one with a rate.

  Sources and blocks without a signal input (SDR, Signal Generator, Filter Taps) keep a plain setting, and Signal Attributes keeps its own, since it is what sets the rate. A setting the code never reads is removed, not hidden.
- **Fixed values are named constants** in an anonymous namespace, with no explanatory comment. This covers roll-offs, tap counts, packet budgets and standard names.
- **`JST_REGISTER_BLOCK` lists every module the block creates,** with continuation lines aligned under the first argument.
- **One block per folder and per file.** `block.hh` declares one `JST_BLOCK_TYPE`, and `block_impl.cc` implements and registers that one block.
- **No device logic in a block.** A block does not branch on device, except to pin a child module's target as shown above.
- **Switch devices sparingly.** A device change usually adds a `duplicate` copy, so prefer keeping the chain on one device. When a stage really has to run elsewhere, place the change where the data is smallest, and consider porting a CPU-only stage before wiring a round trip around it.
- **The catalog follows the headers.** Every change that adds, removes or renames a block, or changes its domain, display name or summary, updates `docs/blocks.md` in the same change:
  - each row is ``| <Display Name> | `<type>` | <summary> |``, with the name and summary copied exactly from `JST_BLOCK_DESCRIPTION`;
  - the row sits in the table of the block's `JST_BLOCK_DOMAIN`, and each table is sorted by type;
  - every block registered under `include/jetstream/domains` has a row. Test-only blocks and internal blocks outside those domains (`dynamic_tensor_import`) have none;
  - removing or renaming a block also means searching every `block.hh` See Also and `docs/*.md` for its name, as with the Spectrum Engine mention that stayed in Invert's help.
- **A composite block only wires modules.** It creates children with `moduleCreate`, connects their tensors, and reads their readouts with `moduleReadout`. It never includes a module's implementation headers or helpers, never calls their code, and never reads their constants or tables. A value a child needs, such as an FFT size, is a named constant of the block or comes from another child's output.

## Docs (`JST_BLOCK_DESCRIPTION`)

Every block carries its documentation as markdown in the third argument of `JST_BLOCK_DESCRIPTION` in `include/jetstream/domains/<domain>/<block>/block.hh`. It shows in the editor's documentation pane, which is a narrow side panel, and the built-in agent reads it too.

A block doc is a reference card, not an article. The reader has the block on the canvas and wants to know:
- what it does;
- what it accepts;
- what each setting means;
- why it is not working.

Write a short intro, then tables.

Brevity is the hardest rule. A careful writer who includes every true fact produces a doc that is too long. A doc is judged on brevity and accuracy together, and an accurate doc that runs long has failed. Respect the limits below. When a fact does not fit, leave it to the tables or cut it. The helper script enforces the limits (see [Helper script](#helper-script)).

Thirteen finished examples show the target exactly. Read the ones closest to your block before writing:

- `include/jetstream/domains/dsp/filter/block.hh`: Filter, a big block with a core-idea model.
- `include/jetstream/domains/dsp/fm/block.hh`: FM Demodulator, with modes that change the output.
- `include/jetstream/domains/dsp/decimator/block.hh`: Decimator, a small block with a full model.
- `include/jetstream/domains/dsp/squelch/block.hh`: Squelch, a gate with Readouts.
- `include/jetstream/domains/dsp/signal_generator/block.hh`: Signal Generator, a source with settings that depend on another setting.
- `include/jetstream/domains/visualization/waterfall/block.hh`: Waterfall, an interactive view with Controls and no model.
- `include/jetstream/domains/dsp/rational_resampler/block.hh`: Rational Resampler, a stateful stream with a SciPy model.
- `include/jetstream/domains/core/reshape/block.hh`: Reshape, a structural block with an invalid default.
- `include/jetstream/domains/io/sdr/block.hh`: SDR, a hardware source with Readouts and Setup.
- `include/jetstream/domains/core/slice/block.hh`: Slice, a syntax-heavy block with Reference.
- `include/jetstream/domains/io/audio/block.hh`: Audio, a sink with no output port.
- `include/jetstream/domains/core/python/block.hh`: Python, a programmable block with task sections in Reference.
- `include/jetstream/domains/visualization/note/block.hh`: Note, rich markup with task sections in Reference.

### Workflow

1. **Read the code first.** The code is the only source of truth, and the old doc is often wrong. Read:
   - **The config struct in `block.hh`**, for defaults.
   - **`define()` in `src/domains/<domain>/<block>/block_impl.cc`**, for port labels, setting labels, units and dropdown options.
   - **`validate()`, `configure()` and `create()` in `block_impl.cc`**, for the real rules.
   - **The module code**, for accepted types, validation ranges, metadata changes and state.
     - When the block has its own module, read its `module_impl.cc` and each `module_impl_native_*.cc`.
     - A block built from other modules (Decimator, Filter) has none. Read every module named in its `moduleCreate` calls and in `JST_REGISTER_BLOCK`, because the type and contiguity rules live there.
   - **Contiguity, for each input port on its own,** since two ports can feed different modules.
     - A module whose `defineTaint` call lacks `Taint::DISCONTIGUOUS` rejects strided input with "Contiguous tensor expected" (from `src/module.cc`).
     - So the block needs a contiguous buffer when the first module that reads that input lacks the taint.
     - A Cast that already has the target type passes the input through, so the module after it decides.
   - **Device limits a user can hit**, such as a setting whose module registers only a CPU kernel with `JST_REGISTER_MODULE`.
     - Such a limit goes in that setting's effect cell ("Not available on CUDA.").
     - Never write a general statement, anywhere in the doc, about which devices the block runs on or draws on.
2. **List the facts.**
   - Accepted types, and the shape and axes of each port.
   - Every default and range.
   - Every `JST_ERROR` and `JST_WARN` a user can trigger.
   - What happens to `sampleAxis`, `batchAxis`, `channelAxis`, `sampleRate` and `frequency`.
   - Whether the block keeps state across buffers.
3. **Compute every number.** Recipe shapes, rates, ratios and limits come from the code. Work them out, and do not copy them from the old doc.
4. **Write the doc** in a scratch markdown file, using the layout and style below.
   - Start from `blockdoc.py extract` to see the old doc.
   - Check the summary too, the second argument of `JST_BLOCK_DESCRIPTION`: run `blockdoc.py check <block.hh>` on the old header first. Rewrite the summary when it is not one sentence starting with a verb (see [Title](#title)).
5. **Cut.** Reread the draft and remove every sentence the tables or the model already say. Cut repetition, never information.
6. **Carry over what is useful from the old doc.**
   - Run `blockdoc.py compare <block.hh> <scratch.md>`. It lists terms from the committed doc that the draft no longer mentions.
   - Then reread the old doc for facts with no distinctive term.
   - Carry a fact over only when, by these standards, it helps the user wire, configure, read or troubleshoot the block.
   - Convert it to the current form: a Settings row, a bullet, a Recipes row with named dimensions, a Troubleshooting row, or a Reference entry. Never paste old prose as it was.
   - Drop on purpose what fails that test (implementation steps, generic filler, internal names, claims the code proves wrong). List each dropped fact with its reason in your report.
   - Keep an old code example only when it meets the model rules.
   - A block whose Reference documents an API (Python's `ctx`, Note's `${ }` paths) keeps every public name a user can call, read or write: methods, attributes, returned keys and syntax options. The usefulness test applies to prose, never to that API surface.
7. **Check.** Run `blockdoc.py check` on the markdown with `--model`, and fix every problem until it prints OK. Treat warnings as problems and shorten every narrow cell it flags. The one accepted warning is a cell that lists fixed option labels that cannot be shortened, such as Waterfall's colormaps. Never work around a limit; shorten the text instead.
8. **Run the model** and check it against the recipes and any values the block's tests assert (see [Under the Hood](#under-the-hood)). Also test at least one boundary input the code branches on, against a line-by-line port of the C++, since recipes rarely reach those branches. Examples are a center halfway between two bins, a sweep boundary, or equal bounds.
9. **Embed** with `blockdoc.py embed`, adding `--summary "<text>"` when the summary changes. Then run `blockdoc.py check` on the header once more, and update the block's row in `docs/blocks.md` when the summary or display name changed.
10. **Verify.** Run `ninja -C build` and the block's tests (`build/tests/modules/jetstream-modules-<domain>-<block>-block-tests`). The `conventions` skill covers what not to run and when not to commit.

### Layout

Sections appear in this order. Drop a section that would be empty, and never pad one.

````markdown
# <Display Name>

<What it does, one sentence.> <Where it usually sits in a chain, one sentence.>

- **<Short bold lead-in.>** <One short sentence.>
- **<Short bold lead-in.>** <One short sentence.>
- ...

## Ports

| Port | Type | Shape |
|---|---|---|
| **<Label>** (in) | ... | ... |
| **<Label>** (out) | ... | ... |

## Settings

| Setting | Default | Range | Effect |
|---|---|---|---|
| **<Label>** | ... | ... | ... |

## Recipes

<One line stating shared assumptions, if any.>

| Goal | Settings | Input | Output |
|---|---|---|---|
| ... | ... | ... | ... |

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| ... | ... | ... |

## Under the Hood

<Up to three sentences.>

```python
<Simplified model of the core idea, when one fits.>
```

## See Also

- **<Block>** <short clause, one line>.
````

#### Title

The H1 is exactly the block's display name, the first argument of `JST_BLOCK_DESCRIPTION`. The second argument is the summary shown in the block picker. It is one sentence that starts with a verb ("Demodulates a frequency modulated signal."). Aim for about 7 words and 40 characters, the average of the existing blocks ("Resamples a signal by a rational factor.", "Decimates a signal along its sample axis."). Never exceed 12 words or 70 characters. `blockdoc.py check` warns above the target and fails above the limit.

#### Intro

Exactly two sentences, each 25 words at most.
- The first says what the block does.
- The second says where it usually sits in a chain ("It usually follows a Filter that isolates one station, and feeds an Audio block that plays the result.").

No framing, no history, no "you care about". Keep it in words, with no formulas or setting arithmetic ("a ratio of two whole numbers", not "Interpolation / Decimation").

#### Key points

Two to four bullets, never more.
- **Form.** A bold lead-in of eight words at most, then one sentence of eighteen words at most that states a single fact.
- **No code in bold.** Bold text never holds code font, because the renderer does not parse inside bold and shows the backticks. Metadata names go in the sentence after the lead-in.
- **What they carry.** Only what a user must know before wiring the block and cannot see in the Python model: rate or metadata changes, a new axis, and the one trap most people hit (for example, a setting that is not read from the input).
- **What they leave out.** What the model already shows (type conversion, how each method combines samples), and metadata the block leaves unchanged.
- **Lanes.** When the block treats every batch and channel on its own, say it with the standard bullet "**Each lane is independent.** Every batch and channel is processed separately." Check the code first: some blocks treat batches as consecutive pieces of one stream (Rational Resampler keeps one filter history per channel across batches), so say that instead.
- **Words only.** Like the intro, bullets have no formulas or setting arithmetic ("follows the new rate", not "is multiplied by Interpolation / Decimation"). Details belong in the tables.
- **No Behavior section.** There is no separate section for behavior.

Special cases:
- **Source block.** It has no input to change, so the bullets carry what the user must know about the output, such as which modes are complex or whether the block paces itself.
- **Hidden fixed value.** A fixed value that comes from a field the user cannot see, such as Audio's 48 kHz playback rate, goes in a bullet, not a Settings row. Leave out a hidden field that changes neither the data nor a value the user reads, such as axis labels.
- **View with detached input.** When a view's mouse and keyboard input only reaches the detached window, use the standard bullet "**Controls work in a detached window.** Click the expand icon on the view to open it."

Calibrate against the examples:

```markdown
- **Wideband is stereo.** Left and right come out on a new `channelAxis`.
- **The rate comes from the input.** The Sample Rate setting appears only when the input has no `sampleRate` attribute.
```

A first draft, and the same bullets cut down:

```markdown
Before:
- **The sample rate drops by Ratio.** The `sampleRate` metadata is divided by Ratio when present, and `frequency` passes through.
- **Anti-aliasing is up to you.** Subsample does no filtering, and Sum and Average only apply a short boxcar.

After:
- **The sample rate drops by Ratio.** The `sampleRate` attribute is divided by Ratio.
- **Nothing filters the aliases.** Band-limit the signal first when content sits above the new rate.
```

The cuts removed:
- unchanged metadata (`frequency` passes through);
- a second fact in one sentence;
- an implementation detail (the boxcar) that belongs in Under the Hood.

#### Ports

One row per port.

- **Port column.** The UI label from `define()` in bold, followed by `(in)` or `(out)`. When the labels come from a user-supplied model or spec, write a placeholder label (**Model input name** (in)) and say where the names come from.
- **Type column.** The accepted dtypes (`F32 or CF32`). When the accepted types depend on a setting, give the common case and the exception in one more short sentence ("F32 or CF32. Subsample takes any type.").
- **Shape column.** The axis rules, with the exact metadata names in code font (`sampleAxis`, `batchAxis`, `channelAxis`), and what the output adds or changes.
  - When the block resolves its axes, write "Needs a `sampleAxis`, implied for one-dimensional input.", since a one-dimensional input needs no metadata.
  - When the block reads no axis, write "Any shape".
- **Input cell.** Requirements that always apply.
  - Write the contiguity rule as "The buffer must be contiguous."
  - When the cell is at its sentence limit, fold it into the first sentence ("Needs a contiguous buffer with a `sampleAxis`, implied for one-dimensional input.").
  - Add the Troubleshooting row "The block reports that it expects a contiguous tensor" only when that table has room.
- **Output cell.** Metadata the block changes, such as `frequency` set to 0 or `sampleRate` set to the new rate, even when a bullet also mentions it. When the output keeps the input shape and metadata, write "Same shape, with every axis and attribute kept."

Keep cells short.

#### Settings

One row per setting the user can see, using the exact UI label in bold.

- **Units.** Default and range use the unit the editor shows. Write MHz when the interface scales Hz to MHz, so a 240 kHz default is `0.24 MHz`.
- **Range.** It comes from the validation code, not from the slider.
  - When the slider is narrower than what the code accepts, give both ("1 or more, slider up to 64").
  - When the device sets the range, write "Within the radio's range" and leave the numbers to the device.
  - Leave out limits that only reject non-finite values or the float maximum, and write "Any" or "Above 0" instead.
- **Numbers.** No padded zeros (0.1, 0.24 MHz, 2 MHz, never 0.100 or 0.240 MHz). Write very small or very large values in e-notation (1e-12), even when the editor pads them.
- **Order.** Keep one row per setting in UI order, even for a setting that only appears for some values of another setting. End its effect cell with a short fragment such as "Chirp only." or "Hidden for Noise and DC.".
- **Changing labels.** When a label changes with another setting, keep the default label in bold and add "Labeled Level for DC." to the effect cell.
- **Dropdowns.** List the option labels.
- **Effect cell.** Say what the setting changes, and call out a setting that must match something upstream.
- **Fallback rate.** A Sample Rate that only applies to an input without a rate reads "Rate of an input without a `sampleRate` attribute. Hidden when the input has one."
- **Live vs rebuild.** Do not mention whether a change applies live or rebuilds the block, except in a Troubleshooting row when the symptom differs while running.

#### Readouts

A Readouts section is for blocks that publish live values on the node. Place it right after Settings.
- Use one table of `Readout | Shows`, with the UI label in bold, the values it takes, and the scale it uses.
- Say what the value means. Never describe when it turns amber or red.

#### Recipes

Three to five real configurations a user would build. Every row must be computed from the code.

- **Shapes.**
  - Write named dimensions in tensor order ("8,190 complex samples", "3 heads x 819 samples at 200 kS/s"), never `CF32[3, 819]`.
  - Name every dimension by its role (samples, heads, batches, channels), and write "values" for a dimension with no role ("8 x 1,024 values").
- **Numbers.** Use thousands separators. Add "real" or "complex" only where the type matters (it changes, or the row is about it). Give the rate in samples per second when it matters.
- **Settings cells.**
  - Settings not listed use their defaults.
  - Use the unit the editor shows (Bandwidth 0.2 MHz, Interval 100 ms), and never mix units for one setting across rows.
  - A count that can apply to any axis (Pad Size, Axis) has no unit, in Settings or Recipes.
- **Shared assumption.** Put it above the table ("All rows assume a 2 MS/s source.").

How the table adapts:
- **Source block** (no input): drop the Input column, leaving `Goal | Settings | Output`. State the length and rate in the output cell.
- **Sink** (no output port): the Output column states what the user hears or what gets written ("4.1 ms of mono audio per buffer").
- **View:** the Output column states what the user sees, such as rows of history and the time they cover at a stated source rate ("1,024 rows covering 4.2 seconds"). The Input column gives values per buffer, such as bins or symbols.
- **Few or no settings of its own:** keep Recipes when the rows differ by input shape or by the settings of the block that feeds it. Name those upstream settings with the block ("Filter Taps with Heads 3").
- **Drop Recipes** when every row would read Defaults (no visible settings), or when the shapes come entirely from a user-supplied model (ONNX Inference).
- **Programmable block** (Python, ONNX): show the examples in Reference task sections instead, and drop Recipes when those sections cover it.
- **Shape unchanged** (a gate, a pass-through): the rows show what decides the output instead of shape arithmetic ("819 samples with a peak of 0.8" in, "Nothing, the chain skips the buffer" out). Input conditions such as a signal peak may be illustrative, but the output must follow from the code.

#### Troubleshooting

Five rows at most. Pick the problems users actually hit, most common first:

- errors and log warnings reachable from the editor or from upstream data, including those raised by the modules the block creates and by the framework (contiguity, device);
- silent pitfalls that raise no error, such as a default that adds gain or a missing anti-aliasing filter.

Leave out errors that only a hand-edited flowgraph file can trigger (an invalid dropdown value), and rare ones that do not fit in five rows.

Each row has three cells:
- **Symptom:** what the user sees.
- **Cause:** the condition in the code.
- **Fix:** the action that resolves it.

Phrasing:
- An error is "The block reports that ..." or "The block reports an ...", paraphrasing the message in the code.
- A warning is "The log warns that ...".
- A silent pitfall is what the user observes ("The level rises by Ratio").
- When the cause is a syntax error, point to Reference ("The entries break a rule in Reference, such as a repeated role") instead of listing every fault.

#### Under the Hood

Three sentences at most, each 25 words at most, followed by a simplified Python model when one fits. This is the only place for internals.

The sentences:
- name the algorithm and the filters, in words only;
- contain no numbers, units, formulas, or variables such as R, and no step lists or module chains;
- describe what a formula achieves rather than spell it out in words. "The reference over the root of the mean power" still counts as a formula; write "the gain that brings each tile to the reference level" instead. Numbers belong in the tables and the math belongs in the model;
- end with what the model covers and what it leaves out ("The model below covers Narrowband for one buffer.");
- never mention devices.

When nothing about the internals is worth saying and there is no model, drop the section. The text must stand on its own, so a reader who skips the code still understands the block.

Model the core idea of the block in about ten lines. A feedback loop, such as a carrier or timing loop, may use fourteen, with one statement per line. A block with many modes uses small functions instead. Leave the model out when no core fits:

- **Small blocks** (Decimator, Squelch, FM Narrowband) get a model of their full behavior.
- **Big blocks** (Filter, PSK Demodulator, FM Wideband) get a model of the one idea that defines them, such as a single Filter head without the decimation conditions. The text says what the model leaves out, and the rest stays in the bullets and tables.
- **Blocks with many modes that produce different outputs** (Signal Generator) get one small function per mode instead of one function with branches, plus shared helpers such as a phase ramp. Each function is six lines at most, and the whole model thirty-two lines at most.
- **Blocks where code adds nothing** get no model, and Under the Hood stays words only. That covers:
  - views (Spectrum Analyzer, Waterfall);
  - IO (SDR, Audio, File Reader, File Writer);
  - protocol decoders (ADS-B);
  - blocks that only pace or route data (Throttle, Duplicate);
  - programmable blocks (Python, ONNX, Note).

The model is a short Python function named after what the block does (or one function per mode, each named after its mode). It uses NumPy, and SciPy only when that saves real complexity.

- **Scope.** Model one buffer along the sample axis, without state, batches or metadata.
  - When state across buffers is the point of the block (Overlap Add's saved tail, PSK's loops), pass it in as an argument and return it with the output.
  - When state only accumulates display history (a waterfall's rows, a trace average), leave it out and say so in the sentence before the model.
- **C++ number semantics.**
  - `std::round` rounds halves away from zero, so write `np.sign(k) * np.floor(abs(k) + 0.5)` instead of `np.round`, which rounds halves to even.
  - Count a period measured in samples with integer modulo on the sample index, never with float `%` on time.
  - Reproduce every special case the code handles explicitly (equal bounds, swapped bounds, non-finite values), or name the ones left out in the sentence before the model.
- **Return value.** Return what the block outputs. A gate returns None for a dropped buffer. A block with readouts may also return them (`return (x if level > threshold else None), level`).
- **Arguments.** Use the block's setting names and defaults as keyword arguments.
  - When a default is invalid (Reshape's empty Shape), make that argument required instead.
  - When a setting name shadows a Python builtin, add a trailing underscore (`slice_`).
- **Fidelity.** Simplify the structure, never the result. Plain convolution can stand in for overlap-add, but the taps must match.
- **Formatting.** No comments, and no lines much longer than 80 characters.
- **Run it.** Before publishing, check that it reproduces the recipe shapes and any values the block's tests assert.

#### See Also

Related blocks in bold, each with a short clause on how they relate.
- Every entry fits on one line of the pane, about eight words after the block name ("**Rational Resampler** handles non-integer rate changes.").
- When the block name starts with an acronym, lead with the clause instead ("Amplitude-modulated signals go to the **AM Demodulator**.").
- A block with a website guide in `docs/` links it as the first entry, using the URL `https://cyberether.org/docs/<file name without .md>` ("The [Python Block guide](https://cyberether.org/docs/python-block) covers runtimes and dependencies.").

#### Extra sections

Some blocks need a section the template lacks. Add it only when the block needs it, in the same table-first style.

**Controls** is for interactive views. It goes after Troubleshooting, in any order with Setup and Reference, as one table of `Action | Input`.
- Copy the rows the view supports from this standard set, word for word and in this order.
- Add rows only for gestures the view has on its own.
- When a view supports only part of a standard gesture, write its own row in the same voice ("Reset zoom" for a view without pan).

| Action | Input |
|---|---|
| Zoom the frequency axis around the cursor, up to 10x | Scroll |
| Pan while zoomed | Drag |
| Reset zoom and pan | Right Click |
| Freeze or resume the view | Space |
| Place a marker, or remove the one under the cursor | Shift+Click |
| Clear every marker | Shift+Right Click |
| Move a marker | Drag its line |
| Show the distances to neighboring markers | Hover a marker tag, click it to pin |
| Unpin every tag | Escape |

- A gesture that works in one mode only ends its Input cell with the mode ("3D Waterfall only.").
- A standard gesture a mode lacks is noted in that mode's Settings effect cell ("without markers").
- The example is `include/jetstream/domains/visualization/waterfall/block.hh`.

**Setup** is for hardware, drivers, runtimes or providers. It goes after Troubleshooting, as one table of `Platform | Requirement`.
- The first column may also name a provider or a file the block needs (CUDA provider, Model file) when the requirement is not tied to a platform.
- List only the drivers, platforms and providers found in the build files, never ones from general knowledge.

**Reference** goes after Troubleshooting.
- A block gets Reference only when the user writes something the block parses or runs (a mini-language or code) and its rules do not fit in a Settings cell of two or three sentences.
- Python (code), Slice (expressions with several forms) and Note (markdown with placeholders) qualify.
- Reshape does not, since a shape fits its Settings range cell. Neither does ONNX Inference (model requirements go in Setup), nor any block set only through fields and dropdowns.
- Controls, hardware setup and live values have their own sections and never justify Reference.

Reference takes one of two shapes:

- **Syntax table**, for a small grammar of self-contained forms the user picks from (Slice expressions).
  - Open with one sentence on how the syntax applies.
  - Then one table of `Entry | Meaning`, with each syntax form in bold in the first column (**start:end**).
  - End with at most one line of rules after the table, such as how it differs from NumPy.
- **Task sections**, for anything the user composes, such as code (Python) or rich markup (Note). The reader has the editor open and wants to know how to do one thing, and a table cannot show how the pieces combine. Every section has the same shape:
  - The `###` heading names a task in the imperative (Show a Live Value, Pass Attributes Along).
  - One to three plain sentences follow, then one short code block that does exactly that task.
  - The first sentence answers the heading with a direct instruction in plain language. It points to the code block with "as below" instead of repeating it inline ("Write the path of the value inside `${ }`, as below.").
  - The first sentence never restates the heading with "To ...", since the heading already names the task. Short syntax tokens such as `${ }` or `[*]` are fine.
  - A visible feature gets a few words on what it looks like ("Start a quote with the title in brackets, as below, to get a tinted box with that title.").
  - The rules come after the first sentence, still in plain language.
  - A task that is a setting rather than code (Declare Output Axes) has no code block, and its first sentence does not say "as below".
  - Never introduce a term the user does not need (placeholder, repeating row).
  - Never open with an abstract description of the syntax or with background the heading did not ask for, and never write an opening that only announces what follows.
  - No API tables, and no code block that tries to show everything at once.

  How the task sections fit with the rest of the doc:
  - Useful rules from the old doc and the website guide go in the section of the task they belong to.
  - Run every code block before publishing. For Python, run it against a stand-in `ctx`.
  - Bullets do not repeat a section, except for one bullet that names a pitfall the section explains (Python's attribute copy).
  - Recipes is dropped when the sections cover it.
  - Troubleshooting points to a section by name ("as in Pass Attributes Along").
  - The examples are `include/jetstream/domains/core/python/block.hh` and `include/jetstream/domains/visualization/note/block.hh`.

  Openings that miss, each rejected before:

  ```markdown
  Write env, the top-level key, and the field path inside `${ }`, separated by dots.
  A placeholder such as `${env.receiver.snr}` shows the `snr` field that a block published under `receiver` in the environment.
  To show a live value, write a placeholder, which is text inside `${ }` that the note replaces with a value from the flowgraph environment.
  To show a live value, write its path inside `${ }`, such as `${env.receiver.snr}` for the `snr` field that a block such as Python published under `receiver`.
  Outputs start with no attributes, so copy the input attributes and change what the script alters.
  Every script defines `compute(ctx)`. This one decimates a signal and touches each part of `ctx` once.
  ```

  In order, they are:
  1. abstract syntax;
  2. an undefined term;
  3. an internal term;
  4. an inline example that repeats the code block;
  5. background before the answer;
  6. an announcement.

  Opening every section with "To" plus the heading was also rejected as repetitive. The targets:

  ```markdown
  ### Show a Live Value

  Write the path of the value inside `${ }`, as below. The note updates the value when it changes.

  ### Pass Attributes Along

  Copy the attributes from the input and change what the script alters, as below, since outputs start with none.
  ```

### Style

- Write in the present tense and state what happens ("Real input is converted to complex."). No "will", "attempts to", or "may".
- One fact per sentence or bullet.
- A table cell holds up to three short sentences, and may be a fragment. A cell only states facts about its own row. A fact about something else goes where it belongs (a rule for one-dimensional input goes in Ports, not in a Reference row).
- Write from what the user sees and does. Name settings by their bold UI label, give results as named shapes and rates the user can check, and phrase problems as symptoms.
- Use concrete numbers instead of adjectives in the bullets and tables ("2,048 samples at 500 kS/s", not "a lower rate"). The Under the Hood text is the exception and stays in words.
- No filler, hedging or marketing (simply, easily, powerful, for convenience).
- Keep terminology consistent: sample rate, head, channel, batch, and the exact metadata names in code font.
- Do not use stats tiles.

### Mechanical rules

- ASCII only. No em dashes, en dashes, or arrows (`->`).
- No semicolons in the text.
- Write "such as" instead of "e.g.".
- Never start a sentence with inline code, an acronym or a number. The exceptions:
  - the first fragment of a table cell may start with a type name such as F32;
  - a Default, Range, Recipes Input or Recipes Output cell may start with a number;
  - a first-column cell may be a bold UI label such as **DC Offset**;
  - a Default, Range or Recipes Settings cell may start with a dropdown option label such as QPSK.

  Reword any other acronym at the start of a cell, a later sentence in a cell, a bullet, or a bold lead-in ("Broadcast FM band", not "FM broadcast band").
- Capitalize every word of key combos (Shift+Click, Shift+Right Click).
- Write any syntax the user types in code font (`[*, C]`, `[_]`), because the renderer turns a bare `*` or `_` into italics. A syntax form in bold in the first column of a Reference table escapes it instead (**\***).
- The renderer has no math. Write simple formulas inline with parentheses (Sample Rate / (N + Taps - 1)), and longer ones in a code fence.

### Helper script

`.agents/skills/block/blockdoc.py` does the mechanical work. Run it from the repository root:

```sh
python3 .agents/skills/block/blockdoc.py extract <block.hh> <scratch.md>
python3 .agents/skills/block/blockdoc.py check <scratch.md> --model <scratch_model.py>
python3 .agents/skills/block/blockdoc.py embed <block.hh> <scratch.md>
python3 .agents/skills/block/blockdoc.py check <block.hh>
python3 .agents/skills/block/blockdoc.py compare <block.hh> <scratch.md>
```

- **`extract`** writes the current markdown of a block to a file.
- **`check`** enforces the layout, the length limits and the mechanical rules. It exits with an error until the doc passes. With `--model`, it also writes the Python model to a file so it can be run.
- **`compare`** lists terms from the committed doc (git HEAD, or `--against <ref>`) that the new doc no longer mentions: inline code, bold labels, headings, numbers with units, and names used in old code examples.
  - They are candidates, not requirements.
  - Each is either carried over in converted form or dropped with a reason, such as an internal port name the editor shows under another label.
- **`embed`** replaces the markdown inside `JST_BLOCK_DESCRIPTION` with the scratch file.
  - Each markdown line becomes one string literal ending in `\n`.
  - Long lines wrap at a space.
  - The last line has no `\n`.

The limits live at the top of the script. They were calibrated on the finished examples, which all pass. Change a limit only when the user approves a doc that fails it, never to make a draft pass.

## Readouts (`defineInterfaceMetric`)

Users read readouts to decide whether the chain keeps up, so the same quantity must look, read and color the same in every block. Before adding one, find the closest existing readout and copy it, then check the result against this page:

```sh
git grep -n 'defineInterfaceMetric("<key>"' -- src/domains
```

### Defining a metric

Metrics are declared in the block's `define()`:

```cpp
JST_CHECK(defineInterfaceMetric("bufferFill",
                                "Buffer Fill",
                                "How full the internal buffer is. Near 100% means the chain is falling behind.",
                                {{"type", "progressbar"}, {"warning_above", 0.5f}, {"error_above", 0.75f}},
    [this]() -> std::any {
        const auto fill = moduleReadout<F32>("udp_receiver", "bufferFill");
        if (!fill) {
            return std::pair<std::string, F32>{"0.0%", 0.0f};
        }

        const F32 bufferFill = *fill;
        return std::pair<std::string, F32>{jst::fmt::format("{:.1f}%", bufferFill * 100.0f),
                                           bufferFill};
    }));
```

- **Key.** camelCase. A metric that shows one module readout as it is shares its key (`bufferFill`, `defineReadout("bufferFill", ...)`, `Tools::Snapshot<F32> bufferFill`). A metric that derives its text keeps its own key (Squelch's `state` shows the `passing` readout). Keys are not saved in flowgraphs, so renaming one only breaks tests and code that reads it.
- **Label.** Title Case, two words at most when possible. It names the quantity, never a judgment ("Buffer Fill", not "Buffer Health").
- **Help.** One or two sentences ending in a period. Say what is measured, and say which direction is bad whenever the label alone does not.
- **Type.**
  - `label` returns a `std::string`.
  - `progressbar` returns `std::pair<std::string, F32>`, with a fraction from 0 to 1.
  - `table`.
- **Value source.** Call `moduleReadout<T>("<module>", "<key>")`, with `T` the exact type the module returns. Never tensor attributes or the module's impl.
- **No module yet.** The `moduleReadout` call returns an empty optional. Labels return `"N/A"`, or the neutral value in their own format when one reads better (Squelch returns `"Closed"` and `"0.000"`). Progress bars return their zero text and `0.0f`.

### Attention thresholds

Progress bars can turn amber or red when a reading needs attention. Add one pair of keys to the format:

| Keys | Meaning |
|---|---|
| `warning_above`, `error_above` | Higher is worse. Amber when the fraction is above `warning_above`, red above `error_above`. |
| `warning_below`, `error_below` | Lower is worse. Amber when the fraction is below `warning_below`, red below `error_below`. |

- **Comparisons are strict.** `{"warning_above", 0.0f}` means amber on anything above zero.
- **One direction per metric.** `Block::Interface::ValidateFormat` rejects:
  - mixed directions;
  - an error threshold on the wrong side of the warning threshold (equal is accepted, and so is a single threshold);
  - non-finite values;
  - thresholds on anything but a progress bar.
- **Nominal stays the default color.** There is no green. A bar only changes color when the user should act.
- **Only the fill is colored.** Do not tint the bar background.
- **No reading yet.** Return `std::numeric_limits<F32>::quiet_NaN()` as the fraction. The bar shows empty in the default color, so a startup does not flash red. Throughput does this until its first measurement.
- **Pick thresholds where the user should act,** not where the value is merely nonzero. The exception is when any nonzero value is already a problem (Buffer Loss).
- **Do not narrate colors in block docs.** The Readouts row says what the value means, not when it turns amber.

The colors are `progress_warning` and `progress_error`, defined in both themes in `src/render/sakura/themes.cc` and picked in `src/compositor/default/views/flowgraph/editor/metrics/progressbar.cc`.

### Standard readouts of streaming blocks

Every block that buffers a stream shows the same three readouts, with the same keys, labels and thresholds. There are two value formats: one for radios (SDR, SDR Sweep), and one for network receivers (UDP, TCP, WebSocket, ZeroMQ). A new streaming block copies the family it belongs to.

| Key | Label | Thresholds | Radios (`io/sdr`, `io/sdr_sweep`) | Network receivers (`io/udp_receiver`, ...) |
|---|---|---|---|---|
| `bufferFill` | Buffer Fill | progress bar, above 0.5 and 0.75 | `{:.0f}%` | `{:.1f}%` |
| `bufferLoss` | Buffer Loss | progress bar, above 0 and 0.01 | `{:.1f}%`, or `<0.1%` when above 0 and below 0.001 | `{:.2f}%`, or `<0.01%` when above 0 and below 0.0001 |
| `throughput` | Throughput | SDR: progress bar, below 0.95 and 0.8. Receivers: label | `{:.1f} / {:.1f} MB/s` (actual over expected) | `{:.1f} MB/s` |

Help text:
- **Buffer Fill:** "How full the internal buffer is. Near 100% means the chain is falling behind."
- **Buffer Loss:** "Share of samples overwritten before the chain read them since the stream started."
- **Throughput:** "Rate the chain reads.", and SDR adds "next to the rate the radio sends".

Variants:
- **SDR** appends device gaps to the Buffer Loss text (`(3 GAP)`) and adds one help sentence for them. The fraction stays the overwritten share. Device drivers such as SoapySDR live inside `io/sdr`, not in their own block.
- **SDR Sweep** keeps its own Buffer Fill and Buffer Loss help, since its buffer is one finished sweep, and uses the radio formats.
- **Transmitters** show `throughput` as a label with help "Smoothed recent send rate.".
- **File Reader and File Writer** use "Smoothed recent read rate." and "Smoothed recent write rate.".
- **Counters** (Dropped Packets, Lost Messages, Peers, Clients) are labels with the plain number.

### Units and smoothing

- **Rates are decimal.** MB/s divides bytes by `1e6`, never by `JST_MB`. A 2 MS/s CF32 stream reads 16 MB/s everywhere.
- **Sizes are binary and say so:** B, KiB, MiB, GiB.
- **Buffer Fill** is an exponential average updated on every receive: `fill = fill * 0.99f + level * 0.01f`.
- **Buffer Loss** is overwritten over pushed, from the ring buffer statistics.
- **Rates computed in a module** use the shared shape:
  1. accumulate bytes;
  2. every 0.1 s, publish `0.3 * instant + 0.7 * previous` into a `Tools::Snapshot<F32> throughputMBs`;
  3. the `throughput` readout reads it.

  Receivers use `CircularBuffer::throughput()` instead, which measures what the chain pops.

### Tests

Block tests pin the exact format map of each readout, thresholds included, so a changed threshold must change the test with it:

```cpp
REQUIRE(metric->format == Parser::Map{{"type", "progressbar"}, {"warning_above", 0.5f}, {"error_above", 0.75f}});
```

New format keys get valid and malformed cases in `tests/core/serialization/interface_format.cc`. Metric-only cases call `ValidateFormat(format, true)`.

### Readout checklist

1. The label names a quantity and matches the same readout in sibling blocks.
2. The help says which direction is bad when the label does not.
3. Units are decimal for rates and binary for sizes, formatted like the table above.
4. Progress bars that need attention have one threshold pair, and NaN while there is no reading.
5. Block tests pin the format. The block doc has a Readouts row (see [Docs](#docs-jst_block_description)), with no color narration.
6. Build and run the block's tests. Leave visual judgment of colors to the user.

## Mistakes already made

| Done | Do instead |
|---|---|
| `demodConfig`, `tsConfig`, `rrcConfig` for `psk_demod`, `packet_deframer`, `rrc_filter` | `pskDemodConfig`, `packetDeframerConfig`, `rrcFilterConfig` |
| `rollOff = 0.35f`, `taps = 41`, `maxFramesPerTick = 512` inline | Named `k` constants |
| A five-line comment deriving a sample rate | The constant's name says it, with no comment |
| `defineInterfaceConfig("sampleRate", "Sample Rate", "...",` on one line | One argument per line |
| Readouts parsed tensor attributes with `std::any_cast` and locals `mod`, `cnt`, `a` | `moduleReadout`, full-word locals |
| 15 blocks kept a `Modules::XImpl* moduleImpl` to call readout getters, so a composite block could not read a child in another folder without including its `module_impl.hh` | `defineReadout` in the module, `moduleReadout` in the block |
| `if (!mod) return std::string("N/A");` | Braces |
| Help text "Recovered data stream (U8, 64-byte frames)." | A plain sentence for the user |
| Own block header included after the module headers | Own `block.hh`, `detail/block_impl.hh`, blank line, module headers |
| 8 blocks built dropdowns in a local `Parser::Sequence` with `emplace_back` and `std::string(...)` | Inline `Parser::Sequence{...}` |
| 9 new blocks shipped without `block_tests.cc` | Tests in the same change |
| `JST_REGISTER_BLOCK(\n    ReceiverImpl,` | `JST_REGISTER_BLOCK(ReceiverImpl,` with aligned continuation lines |
| No blank line before `return Result::SUCCESS;` in `configure()` and `create()` | Blank line |
| Filter, FM, RRC Filter and PSK Demod made the user type a Sample Rate matching the source, the ATSC receivers failed without the attribute, and AM showed a Sample Rate it never used | `inputRate().value_or(sampleRate)` in `configure()`, the setting shown only for an input without a rate, unused settings removed |
| `docs/blocks.md` missed 21 blocks, about 60 of its summaries had drifted from the headers, and Invert's help still named the removed Spectrum Engine | Update the catalog row and every mention of the block in the same change |
| `atsc3_receiver` included `../atsc3_common/atsc3_phy.hh` to read `Atsc3Phy::kFftSize` and four other constants | Block constants, or values from a child's outputs |

## Checklist

- [ ] `block.hh`: fields, then `TYPE`, `DOMAIN`, `NODE_SIZE`, `PARAMS`, `DESCRIPTION`, with every field in `JST_BLOCK_PARAMS`, and nothing else.
- [ ] One block per folder and per file.
- [ ] `block_impl.cc`: include order, child configs named after their module, `configure`/`define`/`create` doing only their own job.
- [ ] `define()` formatting and help strings match the siblings.
- [ ] Readouts use `moduleReadout` and follow the table.
- [ ] Every module listed in `JST_REGISTER_BLOCK` (or `JST_REGISTER_BLOCK_NO_MODULES`), with fixed targets in both places.
- [ ] The block includes only its children's public `module.hh`, and uses none of their code or constants.
- [ ] A block that needs its input's rate reads `sampleRate` first and shows its Sample Rate setting only for an input without one.
- [ ] Block `validate()` only for block-owned rules. `define()` reads `candidate()` when config changes the ports.
- [ ] Doc written from the code, with `blockdoc.py check` OK and the model run.
- [ ] meson updated (`subdir` alphabetical, sources, tests).
- [ ] `docs/blocks.md` row matches `JST_BLOCK_DESCRIPTION` and sits in the domain's table, sorted by type. A removed or renamed block is gone from every See Also and doc page.
- [ ] Block tests pass (see the `testing` skill).
