---
title: Intelligence
description: Set up the Assistant and its providers, and connect it to other tools over MCP.
order: 260
category: Usage
---

CyberEther includes an optional **Assistant** panel and a built-in **MCP Server** that can inspect open flowgraphs, read block documentation, diagnose errors, and apply structured edits. Both features are disabled by default and are available in native desktop and server builds (browser builds do not support Intelligence).

## Enabling Intelligence

Open **Settings** > **Intelligence** and turn on **Enable Intelligence** under the **Assistant** group. Turning Intelligence off hides every AI feature and disconnects all configured providers.

Once enabled, press **Cmd/Ctrl + L** to toggle the **Assistant** tile on the right side of the workbench.

## Providers and API Keys

Under **Settings** > **Intelligence** > **Providers**, CyberEther includes seven provider presets:

| Provider Preset | Request API | Notes |
|---|---|---|
| **OpenAI API** | Responses | Billed to your OpenAI API key. Supports chat, reasoning models, and live Voice mode. |
| **ChatGPT Plan** | Responses | Signs in with your ChatGPT account and uses your ChatGPT plan for eligible requests instead of API credits. Desktop builds only. |
| **Anthropic** | Messages | Claude models through the Anthropic Messages API. |
| **OpenRouter** | Chat Completions | Aggregates third-party models. Its model catalog lists models even without a valid key, so a passing catalog test does not guarantee chat access. |
| **OpenCode Go** | Chat Completions | Hosted OpenAI-compatible endpoint. |
| **Fireworks AI** | Chat Completions | Hosted OpenAI-compatible endpoint. |
| **Custom** | Chat Completions, Responses, or Messages | Point to any local or remote compatible server (such as Ollama, vLLM, or a proxy). Blank API keys are allowed for unauthenticated local servers. |

Before saving a provider, CyberEther requires a passing connection test.

### Managing Credentials

Every provider except **ChatGPT Plan** supports two mutually exclusive API key sources:

- **Keychain:** Stores the secret in your operating system's native secret store (`CyberEther Intelligence`). Only a secret identifier (`apiKeyId`) is written to `settings.yaml`, never the raw key.
- **Environment:** Reads the key on each request from a named environment variable (`apiKeyEnv`) without storing the secret on disk. A configured environment variable that is missing or unset does **not** fall back to Keychain.

### ChatGPT Plan

The **ChatGPT Plan** preset uses a ChatGPT sign-in instead of an API key. Click **Continue with ChatGPT**, sign in from your browser, and the provider is saved once the sign-in succeeds. The sign-in is stored in Keychain, and usage counts toward your ChatGPT plan limits. Voice mode is not supported.

### Models and Reasoning Effort

After adding a provider, open the **Models** group and click **Add** to open the **Add Model** picker and choose models from that provider's catalog. CyberEther automatically pulls metadata such as context length, output limits, optional pricing, and supported reasoning levels. When a model supports reasoning effort, that setting is stored per model rather than globally.

## Voice Mode

When CyberEther is compiled with live voice support, the **Voice** group lets you speak directly with the Assistant. Voice mode currently requires a configured **OpenAI** backend model and API key.

Voice uses a two-model architecture rather than a separate speech-to-text and text-to-speech pipeline:

- **Voice Model:** A live audio model that listens and speaks over a real-time connection.
- **Backend Model:** The configured model that performs deeper reasoning and executes flowgraph tool calls.
- **Voice:** Picks the spoken voice preset (such as `marin`, `cedar`, `alloy`, `ash`, `ballad`, `coral`, `echo`, `sage`, `shimmer`, or `verse`). This selects the speaker voice rather than a system audio device.

## Using the Assistant

Open the **Assistant** tile (**Cmd/Ctrl + L**) to ask questions or modify your active pipeline.

- **Mid-turn steering:** Sending a message while the Assistant is streaming a text reply queues it so it can steer the next model step (or run as the next turn). You can withdraw a queued message before it is absorbed. Message queueing is unavailable during active voice sessions.
- **Turn-scoped focus:** When you start a chat turn or voice session, the Assistant binds to the flowgraph active at that moment. Clicking another tab mid-turn does not redirect running tools unless the Assistant explicitly switches tabs using its flowgraph tools.

### Available Tool Groups

Both the built-in Assistant and the MCP server expose the same toolset, except for scheduled prompts, which only the Assistant chat has:

- **Workspace and flowgraphs:** List and open favorite or recent files (`list_flowgraphs` and `open_flowgraph`, restricted to exact paths returned by `list_flowgraphs`), list or focus open tabs (`list_open_flowgraphs` and `focus_flowgraph`), and inspect or arrange dock tiles (`inspect_tiles` and `arrange_tiles`).
- **Catalog and examples:** Search built-in and plugin blocks (`search_blocks`), read per-block docs (`get_block_docs`), and browse or open gallery examples (`list_examples`, `get_example`, `open_example`).
- **Inspection and diagnostics:** Inspect graph structure (`inspect_flowgraph`), block configs and metrics (`inspect_block`, `read_block_text`), CPU tensor values (`inspect_tensor`), environment keys (`inspect_environment`), rendered surface snapshots (`inspect_block_view`, when the renderer supports capture), valid wiring options (`find_connection_options`), validation state (`validate_flowgraph`), and logs (`read_log`).
- **Editing:** Apply structured edits with `apply_flowgraph_patch` (creating, reconfiguring, deleting, connecting, and laying out blocks, or creating a new flowgraph). Patches run sequentially rather than atomically, so if a later operation fails, earlier changes remain applied. Inspect the graph before retrying.
- **Documentation:** Search and read this bundled documentation set (`search_docs` and `read_docs`).
- **Scheduled prompts (Assistant chat only):** Schedule a follow-up to run later as a new chat turn, once or at a repeating interval (`schedule_prompt`), and list or cancel scheduled prompts (`list_scheduled_prompts` and `cancel_scheduled_prompt`). A due prompt appears in the chat as a message starting with `[Scheduled prompt <id>]` and waits while a turn or voice session is running or queued messages are paused. It acts on the flowgraph active when it runs. Pending prompts are listed above the composer with the time until they run, and the **X** next to one cancels it. Clearing the chat or turning off Intelligence cancels every scheduled prompt.

To profile a running graph, call `inspect_flowgraph` with `{"timing_ms":500}`. The `timing` object reports elapsed time, total measured work, calls, skips, traced launches, launches saved by fusion, and settled modules. Its `executions` list is ordered by total time. Each entry gives the average, last, and peak times in milliseconds, time since the last call (`last_call_age_ms`), a fractional share of work, and the stages that ran together. Matching `launch` numbers within an entry identify a fused launch. The optional `unlisted` object gives the portion of the totals that exceeded the detail limits of 64 execution variants per submitting module and 1,024 stages per group.

For a scheduled graph, `timing.work_cycles` counts completed cycles that submitted work and made progress on the main compute thread. Divide the change in `total_ms` by the change in `work_cycles` for measured work per cycle when the latter is positive. `timing.nodes` lists the modules, their domains and runtime segments, settlement, retries, and pending polls. The fields `first_group` and `last_group` reference execution IDs for the latest measured submission. They differ for a partially fused module. Zero means the group has no trace yet or exceeded the detail limit.

The `timing.links` list uses zero-based `from` and `to` indices into `nodes`. The `direct_skips` count is a subset of `empty`. Throttled drops and alignment discards have separate counts. On a `handoff` link, `offered` and `consumed` count transfers since the session started. Compare how fast each one grows, since an input that was already waiting or that a reconfiguration cleared leaves the totals unequal. The `host_waits` object reports GPU synchronization by segment. These waits can overlap device work, so `total_ms` does not add them. An execution marked `estimated` had no device timestamps. Its duration comes from wall time and can include part of a wait.

Use `inspect_block` with `{"name":"receiver","timing_ms":500}` to focus on calls involving one block. Shared calls appear in full for each contributing block. Use `inspect_flowgraph` for totals to avoid counting them twice. Both tools accept 1 to 2000 milliseconds and release their request on completion or cancellation. They share session totals with **Show Timing** and other active requests. Omit `timing_ms` or set it to zero for an immediate read. Outside a session, the response omits `timing`.

## External MCP Servers

The Assistant can use tools from other MCP servers alongside its own. Add them under **Settings** > **Intelligence** > **External MCP Servers**.

### Adding a Server

1. Click **Add** and enter a name and the server's Streamable HTTP URL (such as `https://example.com/mcp`). Local servers started over `stdio` and the older HTTP+SSE transport are not supported.
2. Choose how to authenticate. **Sign In** opens your browser when the server asks for authorization, and connects directly when it does not. **Token** sends a fixed bearer token with every request.
3. Turn on **Trusted** to let the Assistant call the server's tools, then click **Add Server**. An untrusted server still connects, but its tools are not offered.

The status badge shows the number of tools once a server is ready. When a server cannot be reached, CyberEther tries again every 15 seconds.

### Using the Tools

Tool names start with the server name, so `echo` from a server named "My Lab" becomes `my_lab__echo`. New tools are available from your next message or voice session. Turning off **Trusted** or **Enabled**, or removing the server, also blocks its tools in a turn that is already running.

CyberEther detects the protocol version of each server. It supports `2026-07-28`, which works without sessions, and the earlier versions `2025-11-25`, `2025-06-18`, and `2025-03-26`. Tools that stop to ask for input, such as a form, are not supported and return an error to the Assistant.

### Credentials and Safety

- **Storage:** Tokens and sign-ins are stored in your operating system's native secret store and tied to the server URL. Changing the URL discards them.
- **Sign-in requirements:** Browser sign-in needs an `https` URL (or a loopback address) and a server that lets apps register themselves. Use a token for servers that do not.
- **Plain HTTP:** A token sent to a non-loopback `http` address is not encrypted. Use one only on a network you trust.
- **Trust:** Trusted tools run without asking for confirmation and can read whatever the Assistant sends them. Only trust servers you control or know.

## Built-In MCP Server

CyberEther can expose its flowgraph tools to external MCP-compatible clients (such as coding agents or desktop assistants) over local HTTP.

### Setup

1. Under **Settings** > **Intelligence**, turn on both **Enable Intelligence** and **Enable MCP Server**. You do not need a configured model API key just to serve MCP tools.
2. Check the status badge (`Listening`, `Failed`, or `Stopped`) to confirm the server started.
3. Point your HTTP MCP client at `http://127.0.0.1:7373/mcp` (or your configured address and port).

### Protocol Details

- **Transport:** Streamable HTTP JSON-RPC 2.0 using **POST** requests to `/mcp` (other paths return `404`, and non-POST methods return `405`). Standard input/output (`stdio`) and Server-Sent Events (`SSE`) endpoints are not used.
- **Methods and versions:** Implements `initialize`, `ping`, `tools/list`, and `tools/call` across MCP protocol versions `2025-11-25` and `2025-06-18`, with read-only hints attached to inspection tools.
- **Active target:** Unlike the in-app Assistant, every MCP tool call acts on whichever flowgraph is **currently focused** in the CyberEther window when the call runs.

### Security

The MCP server listens on loopback (`127.0.0.1`) by default, though the bind address and port are configurable (for example `0.0.0.0` on a private network). Keep three safeguards in mind:

- **No authentication:** Any client that can reach the socket can call tools and edit your focused flowgraph.
- **Origin filtering only:** The server rejects browser requests whose `Origin` header is not loopback, which does not protect against non-browser clients on a shared network.
- **Keep it private:** Leave the address at `127.0.0.1` for local use, and never expose the MCP server directly to the internet.
