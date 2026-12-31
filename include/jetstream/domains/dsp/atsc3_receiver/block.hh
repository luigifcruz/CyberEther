#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_RECEIVER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_RECEIVER_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Atsc3Receiver : public Block::Config {
    std::string plp = "auto";
    F32 sampleRate = 6.912e6f;

    JST_BLOCK_TYPE(atsc3_receiver);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(L);
    JST_BLOCK_PARAMS(plp, sampleRate);
    JST_BLOCK_DESCRIPTION(
        "ATSC 3.0 Receiver",
        "Decodes a broadcast pipe into IP datagrams.",
        "# ATSC 3.0 Receiver\n"
        "\n"
        "Turns the complex baseband of one ATSC 3.0 channel into the IPv4 datagrams of "
        "one physical layer pipe. It finds each frame from its bootstrap, reads the L1 "
        "signaling to locate the pipe, then decodes the pipe into packets.\n"
        "\n"
        "- **It follows single-subframe 8K, 16K, and 32K layouts.** That covers one "
        "preamble symbol, unsegmented L1 modes 1 to 3, and 64K CTI pipes, LDM included.\n"
        "- **Lock flags any other layout.** When the signaling reports something else, "
        "**Lock** lists what differs.\n"
        "- **The rate comes from the input.** The Sample Rate setting appears only when"
        " the input has no `sampleRate` attribute.\n"
        "- **Feed it from the CPU.** The frame search runs on the CPU on every device.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Signal** (in) | CF32 | Needs a contiguous buffer with a `sampleAxis` and "
        "optional `batchAxis`, implied for one-dimensional input, at 6.144 to 36.864 "
        "MS/s in 768 kHz steps. Frames hold up to 4,194,304 samples. |\n"
        "| **Packets** (out) | U8 | Each datagram after its little-endian four-byte "
        "length, core datagrams included for an LDM enhancement pipe, ending with a "
        "zero length. The `serviceList` attribute holds the latest service list. "
        "Segmented, concatenated and TS link-layer packets are dropped, with the rest "
        "of their baseband packet. |\n"
        "| **Constellation** (out) | CF32 | The first 4,096 cells of the pipe in each "
        "frame. An LDM enhancement pipe shows its first complete block with the core "
        "removed, or zeros while none is complete. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Sample Rate** | 6.912 MHz | 6.144 to 36.864 MHz, in 768 kHz steps | Rate "
        "of an input without a `sampleRate` attribute. Hidden when the input has one. |\n"
        "| **PLP** | Auto | Auto, or 0 to 63 | Pipe to decode. Auto follows the pipe "
        "that carries the service list, or pipe 0. The list shows each pipe's "
        "modulation and code rate once locked. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Lock** | Searching, Locked, or Unsupported with what the station uses that"
        " the block does not decode. |\n"
        "| **PLPs** | Pipes the frame carries, with their modulation, code rate, FEC "
        "type, and whether they carry the service list. |\n"
        "| **Services** | Services in the service list, with channel, name and "
        "protection. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "All rows assume a 6.912 MS/s capture of one US channel.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Receive a station | Defaults | Baseband of the channel | Datagrams of the "
        "pipe that carries the service list |\n"
        "| Receive another pipe | PLP 1 | Same baseband | Datagrams of pipe 1 when "
        "**PLPs** lists it |\n"
        "| Check the signaling | Defaults | Same baseband | The pipes of the frame in "
        "**PLPs** |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block errors on its sample rate, or **Lock** stays at Searching | The "
        "rate does not match the broadcast, or the signal is weak | Capture at 6.912 "
        "MS/s in the United States, and check the antenna. |\n"
        "| **PLPs** stays empty while locked | The L1 signaling fails its check | "
        "Improve the signal, and confirm the station uses L1 modes 1 to 3. |\n"
        "| **Lock** shows Unsupported | The station uses a layout or pipe the block "
        "does not decode. An LDM enhancement pipe must fill a whole core pipe that "
        "shares its time interleaving and uses QPSK 4/15, QPSK 10/15, or 16-QAM 10/15 |"
        " Pick a pipe from **PLPs** that matches. |\n"
        "| **Services** stays empty while locked | Payload codewords fail their check, "
        "or the pipe does not carry the service list | Improve the signal, or set "
        "**PLP** to Auto. |\n"
        "| Frames drop or decode poorly while locked | Echoes past about 90 "
        "microseconds, fast multipath, time-aligned frames, or dispersed pipes. The "
        "block also skips what it has buffered while it adapts to a new layout | Move "
        "the antenna, pick another pipe, or feed shorter buffers. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "The receiver cuts each frame at its bootstrap and corrects detected quadrature"
        " imbalance before carrier rotation. It transforms the symbols, equalizes them "
        "from their pilots and reads the pipe location from the first symbol. The "
        "pipe's cells are then gathered, time deinterleaved, demapped and decoded, and "
        "the decoded packets are unpacked into datagrams.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- Services are played by **ATSC 3.0 Channel**.\n"
        "- The receiver already includes **I/Q Balance**.\n"
        "- Its outer code also works alone in the **BCH Decoder**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_RECEIVER_BLOCK_HH
