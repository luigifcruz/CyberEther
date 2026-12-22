---
title: Metadata
description: Sharing values between blocks with the environment, tensor attributes, metrics, and C++/Python type conversion.
order: 340
category: Development
---

Tensors carry bulk sample streams through a flowgraph, while most real-world blocks also need to exchange lightweight typed values: a stream's sample rate, a calibration table fetched from a server, or a live throughput readout for the UI.

CyberEther provides three distinct metadata channels, each tailored to a different scope and direction. This guide covers how native C++ blocks produce and consume all three, how Note blocks interpolate live environment values, and how metadata converts between C++ and Python.

## Choosing a Channel

| Property | [Environment](#flowgraph-environment) | [Tensor Attributes](#tensor-attributes) | [Metrics](#block-metrics) |
|---|---|---|---|
| **Scope** | Whole flowgraph | One tensor, following its wires | One block |
| **Direction** | Any block or host code (read/write) | Producer writes, downstream reads | Owner publishes, anyone reads |
| **Lifetime** | Persists for the flowgraph's lifetime | Travels with the tensor | Computed lazily on demand |
| **Best for** | Shared state, server values, calibration | Stream properties (`sampleRate`, `frequency`) | Progress, throughput, diagnostics |
| **Where it shows in UI** | Environment tile | Wire and pin tooltips | Block node body |

Let the data guide your choice:

- If a value describes a specific signal stream, attach it as a **tensor attribute** so it follows the wire.
- If a value reports one block's internal status for observers, publish it as a **metric**.
- If a value is global across the graph or must arrive before blocks start, store it in the **environment**.

All three channels share the same typed value system (see [Type Conversion](#type-conversion)): scalars up to 64 bits including complex numbers, strings, typed vectors, and nested maps and sequences. None of these channels are meant for high-rate bulk data. A filter kernel of a few thousand taps is fine, while a live sample stream belongs in a tensor.

## Flowgraph Environment

The environment is a graph-wide, timestamped key-value store owned by the flowgraph where every top-level key holds a map. Access it via `environment()` inside `Block::Impl` or a module context, `flowgraph->environment()` from host code, and `ctx.env` from Python.

### Typed Reads and the `INCOMPLETE` Gating Pattern

Any struct annotated with `JST_SERDES` serializes directly to and from a nested map:

```cpp
struct StationInfo {
    F64 frequency = 0.0;
    F32 gain = 1.0f;
    std::string callsign;

    JST_SERDES(frequency, gain, callsign);
};

Result create() override {
    StationInfo station;
    if (!environment()->tryGet("station", station)) {
        JST_ERROR("[MY_BLOCK] Waiting for 'station' environment value.");
        return Result::INCOMPLETE;
    }

    JST_CHECK(moduleCreate("source", makeConfig(station), {}));
    return Result::SUCCESS;
}
```

Returning `Result::INCOMPLETE` here is the standard gating pattern for blocks that wait on values delivered after startup (such as configuration arriving from a server). The block rests cleanly in the incomplete state, and the flowgraph automatically destroys and recreates it the moment a new environment key becomes visible. Updating an existing key in place never triggers recreation, keeping per-cycle status updates cheap.

### Writing Environment Entries

Writing works symmetrically with typed structs, or with a raw `Parser::Map` when defining a struct is unnecessary:

```cpp
Parser::Map status;
status["locked"] = true;
status["snr"] = F32{23.4f};
JST_CHECK(environment()->set("receiver_status", status));
```

Key details to keep in mind:

- **Entries are timestamped.** The full API is `set(key, value, start, end)` and `get(key, value, timestamp)`, returning the newest entry covering that timestamp. The defaults span all time, which is right for most use cases unless you record time-varying history.
- **Poll `epoch()` for cheap change detection.** Every write increments `environment()->epoch()`, letting you refresh cached values only when something changed instead of deserializing every cycle. The Python bridge uses the same mechanism.
- **Treat keys as a public schema.** Environment values are visible in the **Environment** tile, so choose clear, stable names rather than using the environment as scratch space.
- **Keep types consistent.** Python writes coerce to whatever type is already stored, so seeding a key with exact C++ widths (such as `F32` gain or `std::vector<CF32>` taps) preserves those widths across Python edits. Native `set()` calls overwrite the stored value verbatim, so C++ writers are responsible for maintaining consistent types.

For Python write tracking and rollback details, see [Flowgraph Environment](/docs/python-context#flowgraph-environment) in the Python Context API guide.

### Live Markdown in Note Blocks

Note blocks can interpolate live environment values directly into formatted Markdown using `${env.<path>}` placeholders with optional Python-style format specifiers:

```markdown
The SNR is **${env.receiver_status.snr:.1f} dB** and the lock state is ${env.receiver_status.locked}.
```

Paths navigate nested fields with dots and sequence elements with brackets (including negative indices counting from the end). Unavailable values display as `--`.

Use a `[*]` wildcard to repeat a line once per element, turning a list into a live table:

```markdown
| Station | Freq (MHz) |
|---|---:|
| ${env.stations.list[*].name} | ${env.stations.list[*].freq:.3f} |
```

Use a fenced `stats` block to render dashboard tiles (one per line: `Label | Value | Optional Tone` such as `green` or `red`):

````markdown
```stats
SNR | ${env.receiver.snr:.1f} dB | green
Uptime | ${env.receiver.uptime:.0f} s
```
````

## Tensor Attributes

Attributes are named values attached to a tensor that travel along every wire connected to it. Producers set them during `create()` (or whenever a stream property changes), and downstream blocks read them from their input tensors:

```cpp
Result create() override {
    JST_CHECK(buffer.create(device(), DataType::CF32, {size}));
    JST_CHECK(SetSignalAxes(buffer, {.sample = Index{0}}));
    buffer.setAttribute("sampleRate", sampleRate);
    buffer.setAttribute("frequency", frequency);
    outputs()["signal"].produced(name(), "signal", buffer);
    return Result::SUCCESS;
}
```

Consumers inspect attributes with `hasAttribute()` and `attribute()`:

```cpp
const auto& signal = inputs().at("signal").tensor;
if (signal.hasAttribute("sampleRate")) {
    const auto rate = std::any_cast<F64>(signal.attribute("sampleRate"));
}
```

Attributes do not propagate across blocks automatically. A processing block that wants to preserve upstream metadata copies what still applies, either selectively with `setAttribute()` or wholesale with `propagateAttributes(source)`, and then updates anything it changed. A decimator, for instance, propagates input attributes and divides `sampleRate`.

### Sample Scale

The `sampleScale` attribute tells downstream consumers how to interpret integer samples as normalized floating-point values. It is a finite, positive `F32` multiplier applied after unsigned integer types subtract their midpoint (such as `128` for `CU8`).

A producer of raw integer samples sets `sampleScale` to `1 / fullScale` (for example, `1/2048` for 12-bit samples stored in `CI16`) and keeps it constant for the lifetime of the stream.

The **Cast** block honors `sampleScale` automatically:

- **Integer to float:** Multiplies samples by `sampleScale` and writes `sampleScale = 1` on the float output.
- **Integer to integer:** Adjusts `sampleScale` on the output to preserve the same normalized signal level in the new integer type.
- **Float to integer:** Sets `sampleScale` to one over the full scale of the destination integer type.
- **Missing attribute:** Falls back to the full scale of the storage type.

### Signal Axes

Signal tensors describe the meaning of their dimensions through three standard attributes:

- The `sampleAxis` attribute identifies the sample dimension processed by sequence-oriented DSP blocks. A rank-one tensor with no axis attributes implicitly treats axis `0` as its sample axis.
- The `batchAxis` attribute optionally identifies ordered frames processed together.
- The `channelAxis` attribute optionally identifies independent channels. A channel-only tensor without samples may set only `channelAxis` (plus an optional `batchAxis`), and consumers explicitly declare whether they accept channel-only layouts.

No other axis semantics are inferred from tensor shape. Every axis index must be stored as an exact zero-based `Index` (`U64`, never `I64`), within the tensor's rank, with no two roles pointing to the same dimension. For example, a `[batch, channels, samples]` tensor sets `batchAxis=Index{0}`, `channelAxis=Index{1}`, and `sampleAxis=Index{2}`. Rank-one producers may still publish `sampleAxis=Index{0}` explicitly.

Use the framework helpers instead of guessing from tensor rank:

- **Sample-oriented consumers** call `ResolveSignalAxes()` and process `sampleAxis` independently across other dimensions unless they explicitly sequence batches or combine channels.
- **Channel-only consumers** validate optional roles with `MapSignalAxes()`.
- **Producers and shape-preserving modules** publish or preserve roles with `SetSignalAxes()`.

#### The Signal Axes Block

Users can assign or fix axis roles in a flowgraph without copying or reordering data using the **Signal Axes** block with positional `[B, C, S, _, *]` notation:

- Letters `B`, `C`, and `S` assign batch, channel, and sample roles.
- An underscore (`_`) leaves a dimension unlabeled.
- An asterisk (`*`) preserves the valid input role already on that dimension.

Each role may appear at most once, omitted trailing dimensions carry no explicit role, and a layout containing only `_` clears all three roles. Conflicting assignments (such as assigning a role on one axis while inheriting the same role via `*` on another) are rejected. An untagged rank-one output still remains implicitly sampled. Leaving the layout empty validates and preserves all input metadata unchanged, whereas an explicit layout without `*` can replace malformed input roles. To change tensor shape or dimension order, pair it with structural blocks like Slice, Squeeze Dims, or Permutation.

Structural tensor blocks remain explicitly axis-configured because modifying dimensions is their job. Built-in structural blocks remap `sampleAxis`, `batchAxis`, and `channelAxis` to the output layout (or drop a role when its dimension disappears or becomes ambiguous). Custom structural blocks must do the same rather than copying stale axis indices.

### Frame and Map Annotations

Use the same drawing data on a **Frame** image and a **Map** grid. Frame reads tensor attributes. Map reads `ctx.env` and needs no wires. For example, given a two-dimensional NumPy array named `field` with dtype `float32`, a Python block can show the same contours and a labeled box in both views.

```python
marks = {
    "contours": {"levels": [0.25, 0.5, 0.75], "color": "#FFFFFF"},
    "boxes": [{"x": 120, "y": 40, "width": 30, "height": 12, "label": "pulse"}],
}
ctx.outputs[0][...] = field
for key, value in marks.items():
    ctx.output_attrs[0][key] = value
ctx.env["geo/A/survey"] = {
    "kind": "annotations",
    "grid": list(field),
    "bounds": {"west": -5, "east": 9, "north": 51, "south": 43},
    **marks,
}
```

- **Coordinates** start at the upper left edge. Pixel centers are at half integers. Map places the outer grid edges at the supplied bounds in degrees, with north at the top. A west edge greater than the east edge crosses the date line. Without a grid, Map accepts `latitude` and `longitude`, sizes in meters, and paths of `[latitude, longitude]` pairs.
- **Shapes** use a map or a list of maps per key. A box starts at `x`, `y` and takes `width` and `height`. A circle uses a center and `radius`. An ellipse uses a center and full `width` and `height`. Boxes and ellipses rotate clockwise about their centers by `rotation` degrees. Use the keys `boxes`, `circles`, and `ellipses`.
- **Markers and paths** use `markers` with `symbol` set to `crosshair`, `diamond`, `dot`, or `arrow`, or `polylines` and `polygons` with up to 256 pairs in `points`. Marker `size` and line `stroke` stay fixed in screen pixels as you zoom.
- **Appearance** defaults to yellow with a 1.5 pixel stroke. Supply `color` as RGB or RGBA numbers between 0 and 1 or a `#RRGGBB[AA]` string. Optional `opacity` multiplies alpha. A `label` uses the shape color and up to 48 characters.
- **Contours** use 1 to 32 explicit `levels` in the original scalar units. Frame reads them from the scalar base input before **Auto Range**. Map uses the first valid grid in key order, with up to 1,048,576 finite `F32` samples. Publish small grids when they change. Use tensors for high-rate data.
- **Updates** replace the drawings for that source. Frame accepts shapes on any input, up to 128 entries including at most 64 boxes, in port order. In Python, assign `[]` to a shape attribute to clear it and `{}` to `contours` to hide the lines. Deleting a key from `ctx.output_attrs` leaves its previous tensor value in place.

### Attribute Best Practices

- **Reuse established names.** Built-in blocks and UI pin tooltips expect standard names like `sampleRate` and `frequency`. Inventing alternate spellings silently breaks interoperability.
- **Update only on stream changes.** Attributes describe the stream, not individual frames. Update them when a property actually changes (such as retuning a radio) so downstream change detection stays fast. Frame annotations describe the current frame and can change with each image.
- **Guard against width mismatches.** Because `std::any_cast` throws if types differ, an `F32` attribute cannot be read as `F64`. Agree on widths for shared names and read defensively, as some blocks in the tree currently store `sampleRate` and `frequency` at different widths.
- **Remember concrete Python types.** Assigning `np.float32` to `ctx.output_attrs` stores `F32`, while plain Python `float` stores `F64`, replacing the previous type rather than coercing to it (see [Tensor Attributes](/docs/python-context#tensor-attributes)).

## Block Metrics

Metrics are read-only status values a block publishes about itself. Register them in `define()` alongside ports and config fields, providing a callback that computes the current value on demand:

```cpp
Result define() override {
    JST_CHECK(defineInterfaceMetric("progress",
                                    "Position",
                                    "Current file position.",
                                    {{"type", "progressbar"}},
        [this]() -> std::any {
            const F32 progress = currentProgress();
            return std::pair<std::string, F32>{jst::fmt::format("{:.1f}%", progress * 100.0f), progress};
        }));

    JST_CHECK(defineInterfaceMetric("throughput",
                                    "Throughput",
                                    "Smoothed recent transfer rate.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            return jst::fmt::format("{:.1f} MB/s", currentBandwidth());
        }));

    return Result::SUCCESS;
}
```

### Module Readouts

Most metrics show a value from a module the block created. The module declares it as a readout in its own `define()`, and the block reads it by module name and key:

```cpp
// Module define()
JST_CHECK(defineReadout("bufferFill", [this]() -> std::any { return bufferFill.get(); }));

// Block define()
JST_CHECK(defineInterfaceMetric("bufferFill",
                                "Buffer Fill",
                                "How full the internal buffer is.",
                                {{"type", "progressbar"}},
    [this]() -> std::any {
        const auto fill = moduleReadout<F32>("udp_receiver", "bufferFill");
        if (!fill) {
            return std::pair<std::string, F32>{"0.0%", 0.0f};
        }
        return std::pair<std::string, F32>{jst::fmt::format("{:.1f}%", *fill * 100.0f), *fill};
    }));
```

The `moduleReadout` call returns an empty optional until the module is created, and when the key or the type does not match. Because the block needs only the module's name, a block can show readouts from any module it creates. Other C++ code holding a module reads the same values with `module->readout(key, value)`, which fails unless the module is created. Like every other call on a module, it must not run at the same time as that module's `create()`, `reconfigure()` or `destroy()`. Block metrics meet this because the flowgraph evaluates them under its block lock.

### Supported Display Formats

| Format `type` | Expected Return Value | Options and Behavior |
|---|---|---|
| `label` | `std::string` | Displays formatted text such as `"12.3 MB/s"` or `"Connected"`. Convert numbers to strings first. |
| `progressbar` | `std::pair<std::string, F32>` | Displays a label and a fill fraction from `0` to `1`. Add `warning_above` or `error_above` (higher is worse), or `warning_below` or `error_below` (lower is worse) to color the bar amber or red. Return `NaN` when no reading is available yet to keep the bar empty and uncolored. |
| `table` | `Parser::Map` with `columns` and `rows` | Renders tabular readings with one cell per column per row. Build vectors with `Parser::Serialize`, and note that cell strings may include tabs and line breaks. |

Metrics render inside the block node by default. Set `visibility` to `internal` for metrics meant for dedicated views (such as Python diagnostics). Internal metrics stay hidden from the node body while remaining readable from C++ and from Python (when convertible). The `visibility` property applies to metrics only.

Other C++ code reads metrics via `Flowgraph::View::metrics(blockName, entries)`. Python scripts read them through `ctx.metrics` (see [Block Metrics](/docs/python-context#block-metrics)).

Execution timing belongs to the flowgraph. In C++, hold `auto request = flowgraph.requestTiming();` while the graph runs and read `flowgraph.view().timing()` before releasing the request. Pass a block name to `timing()` for the complete execution groups involving that block, including fused work shared with other blocks. Standalone schedulers and runtimes support `requestTiming()` and `timing()` after creation. Overlapping requests share statistics. The last release stops collection, and the next request starts fresh.

The full flowgraph snapshot includes scheduler `nodes`, `links`, and host `waits` by runtime segment. Link endpoints index `nodes`. Use each node's `firstGroup` and `lastGroup` to look up execution IDs in `entries`. These counters span the session, which can start partway through a cycle. To calculate recent rates like those in [Execution](/docs/editor#profiling-a-flowgraph), subtract snapshots with the same `session` and divide by the change in `elapsedMs` converted to seconds.

For work per cycle, divide each group's change in `totalMs` by the graph's change in `workCycles`. This counter advances once per completed cycle that submitted work and made progress on the main compute thread. A standalone runtime has no scheduler cycles. When `workCycles` is unchanged, report work over the window instead.

### Metric Best Practices

- **Keep callbacks fast and thread-safe.** Metric lambdas run outside the compute path on the UI thread, potentially every frame. Return cached values updated by compute and guard shared state appropriately.
- **Separate human display from machine data.** Formatted strings like `"12.3 MB/s"` look great in nodes though they force code consumers to parse text, whereas raw numbers reach Python cleanly though they fail in a `label` widget. When both audiences need a value, publish the formatted string as a metric and mirror the raw number into the environment.
- **Metrics are pull-only.** Nothing is stored or timestamped, and an unread metric costs nothing. If a value needs history or must outlive the block, store it in the environment instead.

## Type Conversion

Metadata crossing between C++ and Python (in `ctx.env`, `ctx.input_attrs`, `ctx.output_attrs`, and metric `"value"` fields) converts using the rules below. When NumPy is importable, numeric types keep their exact bit widths across round trips. Without NumPy, reads fall back to plain Python types.

### C++ to Python (Reading)

| C++ Type | Python (With NumPy) | Python (Fallback) |
|---|---|---|
| `F32`, `F64` | `np.float32`, `np.float64` | `float` |
| `I8` to `I64`, `U8` to `U64` | `np.int8` to `np.uint64` | `int` |
| `CF32`, `CF64` | `np.complex64`, `np.complex128` | `complex` |
| `bool` | `bool` | `bool` |
| `std::string` | `str` | `str` |
| `std::vector<U64/F32/F64/CF32/CF64>` | Read-only `np.ndarray` of matching dtype | `tuple` |
| `Parser::Map` | `dict` (recursive) | `dict` (recursive) |
| `Parser::Sequence` | `tuple` (recursive) | `tuple` (recursive) |
| null | `None` | `None` |

Typed vectors transfer as contiguous raw buffers in both directions (one buffer copy, zero per-element Python objects). Because returned arrays are read-only, copy them before modifying.

### Python to C++ (Writing)

- **Existing environment entries keep their schema.** Writing a number onto an existing environment entry coerces it to the stored width: an `F32` stays `F32`, integers are range-checked strictly, floats only fit integer slots when integral, and complex values with non-zero imaginary parts are rejected for real slots. Rejected writes roll back with a console warning rather than silently truncating. Writing a different category (such as a number over a string or a dict over a scalar) replaces the entry.
- **Output attributes adopt the assigned type.** Just like C++ `setAttribute`, assigning to `ctx.output_attrs` replaces both value and type (`np.float32` stores `F32`, plain `float` stores `F64`).
- **New environment entries use native widths.** Plain Python values map to `bool`, `I64` (`U64` above signed range), `F64`, `CF64`, and `str`. NumPy scalars keep their exact width (`np.float32` to `F32`, `np.int16` to `I16`, `np.complex64` to `CF32`). Homogeneous lists or 1D arrays of floats and complex numbers become typed vectors of the matching width. Non-negative integer collections become `std::vector<U64>` (no narrower integer vector exists), while mixed collections become generic sequences.
- **Writing `None` always stores null**, whether at the top level of a value, inside a dict, or inside a sequence.

Multi-dimensional arrays, half-precision floats (use tensors for bulk data), and framework types (`Range`, `Extent2D`, `Tensor`, and device enums) are not supported in metadata. They are skipped on read and rejected with a console warning on write.
