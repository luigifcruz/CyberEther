---
title: The Editor
description: Navigate the canvas, manage dock tiles, use keyboard shortcuts, and explore built-in workbench tools and examples.
order: 200
category: Usage
---

The CyberEther editor is a live, GPU-rendered workbench where you assemble flowgraphs, tune parameters, inspect signals, and organize views into dockable tiles. Everything runs continuously as you edit, so changes appear immediately without a separate compile or run step.

## Canvas Controls and Shortcuts

Every flowgraph opens in its own tab. Use these controls to move around the canvas and edit nodes comfortably:

| Action | Control |
|---|---|
| Open the block browser | Double-click empty canvas, or click **Add block** in the bottom-right toolbar |
| Add a recording as a File Reader | Drag and drop a recording file directly onto the canvas |
| Pause or resume flowgraph | **Space** (or the play and pause button in the toolbar) |
| Select a block | Click the block |
| Add blocks to selection | **Shift + Click** additional blocks |
| Select a group | **Shift + Drag** across empty canvas |
| Clear selection | Click or pan empty canvas |
| Cut, copy, paste, duplicate, delete | **Cmd/Ctrl + X**, **C**, **V**, **D**, and **Delete** |
| Freeze or unfreeze selected block | **Cmd/Ctrl + B** (or **Freeze Block** in the block menu) |
| Undo and redo edits | **Cmd/Ctrl + Z** and **Cmd/Ctrl + Shift + Z** (or **Cmd/Ctrl + Y**) |
| Open, save, save as | **Cmd/Ctrl + O**, **Cmd/Ctrl + S**, and **Cmd/Ctrl + Shift + S** |
| New tab or close tab | **Cmd/Ctrl + T** and **Cmd/Ctrl + W** |
| Open Settings | **Cmd/Ctrl + Comma** |
| Zoom canvas in, out, or reset | **Cmd/Ctrl + Plus**, **Minus**, or **0** (session-only, not saved) |
| Move a block with an inline plot | Drag the block header |
| Zoom, pan, or place markers on a plot | Scroll, drag, or **Shift + Click** directly inside the plot |
| Detach a plot into its own tile | Click the pop-out icon in the block header. If several plots are attached, choose one or **Detach All Plots**. |
| Attach or detach a plot from the block menu | Right-click the block and open **Plots**. Blocks with one plot show **Attach Plot** or **Detach Plot** directly. |
| Resize two stacked plots | Hover over the gap between the plots and drag the divider up or down. The flowgraph saves both heights. |
| Open in-app documentation | **F1** |
| Search inside documentation viewer | **Cmd/Ctrl + K** (when the documentation tab is active) |
| Toggle integrated terminal | **Ctrl + Backtick** (when built with terminal support) |
| Toggle Assistant panel | **Cmd/Ctrl + L** (when enabled in Settings) |
| Toggle Inspector, timing, reload plugins, or send feedback | **Cmd/Ctrl + I**, **Cmd/Ctrl + Alt + T**, **Cmd/Ctrl + Alt + R**, and **Cmd/Ctrl + G** |

Plots inside a block support the same mouse interactions as detached plots. Because dragging inside a plot pans or zooms the visualization itself, grab the block header whenever you want to reposition the node on the canvas.

## Running, Pausing, and Freezing

CyberEther gives you two levels of execution control while inspecting live signals:

- **Pause the flowgraph:** Press **Space** or click the play and pause button (the first button in the editor toolbar) to pause the entire compute loop and freeze every view on its latest frame.
- **Freeze an individual block:** Right-click a visualization or processing block and choose **Freeze Block** (or press **Cmd/Ctrl + B**) to freeze just that node while the rest of the pipeline continues running.

## Dock Tiles and Workspace Panels

Detached plots, configuration panes, and workbench tools live in dockable tiles that you can split, resize, and rearrange around the canvas:

- **Detached plots:** Move any plot into its own tile for a larger view while keeping the canvas tidy. Detached tile positions are saved with your flowgraph.
- **Block documentation tile:** Right-click any block and choose **Documentation** to open its built-in reference beside the editor. Opening docs for another block replaces that tile, and documentation tiles are not saved with your flowgraph.
- **Environment tile:** Open the **Environment** tile to inspect live key-value pairs shared across the flowgraph by C++ and Python blocks. See [Metadata](/docs/metadata) for how blocks publish environment data.
- **In-app documentation viewer:** Press **F1** to browse this full documentation set offline inside CyberEther, or press **Cmd/Ctrl + K** inside the viewer to search headings and body text across every page.
- **Integrated terminal:** Native builds with terminal support enabled include a built-in terminal tile powered by `libghostty-vt` (**Ctrl + Backtick**), letting you run scripts or inspect devices without leaving the app.
- **Assistant panel:** Opt in under **Settings** > **Intelligence** to open the **Assistant** tile (**Cmd/Ctrl + L**) or enable the built-in MCP server. See [Intelligence](/docs/intelligence).

## Settings

Open **Settings** from the titlebar (or press **Cmd/Ctrl + Comma**) to configure CyberEther across its sidebar sections:

- **General:** Appearance (Theme, Interface Scale, Background Particles, Show Tips), Input (Touchpad Scroll Speed), and Rendering (Graphics Renderer, Graphics Device).
- **Remote:** Self-hosted WebRTC streaming settings, codec selection, and access controls. See [Remote Streaming](/docs/remote).
- **Maps:** High-resolution map rendering options for blocks such as **Map**.
- **Runtime:** Choose which Python interpreter runs **Python** blocks and configure PEP 723 dependency installation policies. See [Python Runtime And Dependencies](/docs/python-runtime).
- **Registry:** Install, inspect, and remove `.cep` plugin bundles. See [Installing Plugins](/docs/installing-plugins).
- **Intelligence:** Optional Assistant providers, models, voice mode, and the built-in MCP server. See [Intelligence](/docs/intelligence).
- **Developer:** Show Timing, Show Render Stats, Log Level, Benchmarks, and Plugins reload controls.
- **About:** Build version and application details.
- **Legal:** License terms and third-party acknowledgments.

## Profiling a Flowgraph

Turn on **Show Timing** with **Cmd/Ctrl + Alt + T** to open **Execution** for the active flowgraph. Profiling is off by default. You can dock the tile beside the editor or maximize it. Drag anywhere to pan, or use the zoom controls. The nodes stay where they are, since the scheduler owns their order and connections.

The controls stay in place as you pan and zoom. The cycle time sits at the top left, and search, copy, and zoom at the lower right.

1. **Find the bottleneck.** Stages run from top to bottom inside a box for each device, and the pipeline continues in the next column when the tile is wide enough. Each stage shows its name and its average cost per cycle over the last two seconds or so. The tint that fills a stage from the left compares that cost with the most expensive stage. The number at the top right of a box adds up its stages. Every stage and the cycle time use the same count of completed compute cycles that made progress on the main thread. A stage that runs on half the cycles contributes half its per-call cost. The cycle time covers the main thread only. If no cycle completed, the costs cover the whole measurement window instead.
2. **Check the threads.** Most stages run on the main thread, one after another. A box labeled **Thread 2** or higher runs at the same time on a thread of its own, and its top right shows how much of the window its stages took. Open the cycle time to see the same reading for the main thread. A reading above 90% turns amber, because that thread has little room left to keep up.
3. **Locate a stage.** Search by block, module, kernel, device, or thread. A blue outline marks each matching stage in place, and unrelated stages and wires dim. In an open stage, a blue row marks the matching module or kernel, or the closed branch that contains it. Searching leaves the camera, the open branches, and the scroll position as they are. **Escape** clears the search.
4. **Open a stage.** Click a stage to see its share of all measured work, its call rate, and its session peak. The average cost per call appears when the stage does not run once every cycle, and the number of kernel launches when one call makes several. Retries and polls appear only when they happen, and skips only when no badge on the outgoing wire already shows them. The tree below lists the modules and kernels in launch order. Click the crosshair to locate a block in the editor. Click the top row of the stage to close it.
5. **Follow a wire.** One wire joins two stages, however many inputs they share. An amber badge appears only when inputs are skipped, throttled, or discarded. Click a wire to see its rates and what the badge means. When a wire carries several inputs, the rates show the busiest one. Click elsewhere to dismiss the popover.

A name such as **fft +2** marks stages that run as one execution group: the first module and two more. The profiler counts their shared duration once. **Idle** means the stage made no calls in the current window, and **Last seen** then shows when it last ran. **Settled** means the scheduler can reuse a static output. **Waiting** means the stage has no completed calls yet.

In the tree, click a module or **Sequence** to open or close its branch. Rest the pointer on a module or kernel to see its full block, module, and kernel names. A sequence shows one copy of an exact pattern of consecutive launches. The count on the right includes that copy. For example, **Sequence x6** with a **Sequence x50** inside it repeats the inner pattern 50 times in each of six passes. A **Fused launch** branch holds the stages that share one launch. CPU calls and opaque libraries can appear without kernel names. A note marks a GPU duration estimated from wall time when device timestamps are unavailable.

A direct `SKIP` can send an empty frame through several links without running the downstream modules. A buffered worker can accept input and skip output. A retry (`YIELD` or `TIMEOUT`) keeps the input. Polls count checks for input that was not ready.

Click the cycle time to expand its card with the session totals and include earlier execution groups in the canvas and search results. **Window** is the time covered by the current measurements. **Elapsed** is the time since profiling started. The profiler keeps up to 64 execution variants per submitting module and up to 1,024 stages per group. Additional calls still count toward total work and appear as unlisted calls.

Click the copy button to put the current measurements on the clipboard as text, including the readings and trees of closed stages. Paste them into a report or an AI assistant. The built-in Assistant can read the same timing on its own, as [Intelligence](/docs/intelligence) describes.

Switching away from the flowgraph, closing the tile, or turning off **Show Timing** releases the editor's request. Another tool sampling the same graph can keep collection active. A new session or a runtime rebuild starts fresh statistics. The tile stays out of saved layouts.

## Live Markdown in Note Blocks

Drop a **Note** block onto any canvas to document a pipeline or build a live dashboard. Note blocks support standard Markdown along with live `${env.<path>}` placeholders, `[*]` list wildcards for dynamic tables, and fenced `stats` tiles that update in real time from the flowgraph environment. See [Live Markdown in Note Blocks](/docs/metadata#live-markdown-in-note-blocks) for the complete syntax and examples.

## Example Gallery

Open ready-made pipelines from the gallery on the **Start** tab. The first time you browse the gallery online, CyberEther downloads the published flowgraphs and keeps a local copy for offline use. Until that first download finishes, the gallery sections stay empty. Each loaded plugin that bundles examples gets its own section after the gallery sections. Each example opens in its own tab and begins running once its inputs and devices are ready.

| Example | What You Will See |
|---|---|
| **CyberEther First Steps** | Interactive tutorial starting from a single Signal Generator. Add a display, wire it up, tune live settings, open block docs, and save. |
| **Signal Generator** | Combines a synthetic tone with noise and plots the result on a spectrum trace and waterfall. |
| **Simple FM Receiver** | Tunes an FM broadcast station on an RTL-SDR, demodulates it, and plays live audio. |
| **Multi-FM Receiver** | Uses the `Filter` block to extract two FM stations from one RTL-SDR stream, showing both spectra while playing audio from one. |
| **Python Block** | Generates noisy QPSK signals in Python and displays spectrum, waterfall, and constellation views. Requires [Python with NumPy](/docs/python-runtime#choosing-a-python-runtime). |
| **Overlap-Add-Fold** | Walks through FFT filtering and resampling in an RTL-SDR FM receiver, with notes on zero padding, spectral folding, and overlap-add reconstruction. |
| **Spectrum Analyzer** | Applies a window and FFT to live RTL-SDR samples and plots them on a line plot and waterfall. |
| **ADS-B Flight Tracker** | Receives 1090 MHz ADS-B transmissions from an SDR and decodes live aircraft positions and flight data. |

> [!TIP]
> If you want a guided ten-minute tour inside the app itself, open **CyberEther First Steps**. It requires no radio hardware and no Python setup.
