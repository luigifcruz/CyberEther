#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_RECEIVER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_RECEIVER_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Atsc3Receiver : public Block::Config {
    F64 sampleRate = 6912000.0;
    U64 plp = 0;

    JST_BLOCK_TYPE(atsc3_receiver);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(L);
    JST_BLOCK_PARAMS(sampleRate, plp);
    JST_BLOCK_DESCRIPTION(
        "ATSC 3.0 Receiver",
        "Decodes a broadcast pipe into IP datagrams.",
        "# ATSC 3.0 Receiver\n"
        "\n"
        "Turns the complex baseband of one ATSC 3.0 channel into the IPv4 datagrams of "
        "one physical layer pipe. It finds each frame from its bootstrap, reads the L1 "
        "signaling to locate the pipe, then decodes the pipe into packets.\n"
        "\n"
        "- **It decodes one common US layout.** That is a 32K FFT, GI 1024, SP12_2, 49 "
        "symbols, and 256-QAM 10/15 pipes with CTI.\n"
        "- **Lock flags any other layout.** When the signaling reports something else, "
        "**Lock** lists what differs.\n"
        "- **Sample Rate is not read from the input.** Set it to the broadcast rate.\n"
        "- **Feed it from the CPU.** The frame search runs on the CPU on every device.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Signal** (in) | CF32 | One-dimensional, contiguous complex baseband at "
        "Sample Rate. |\n"
        "| **Packets** (out) | U8 | Each datagram after its little-endian four-byte "
        "length, ending with a zero length. The `serviceList` attribute holds the "
        "latest service list. Segmented, concatenated and TS link-layer packets are "
        "dropped, with the rest of their baseband packet. |\n"
        "| **Constellation** (out) | CF32 | The first 4,096 cells of the pipe in each "
        "frame. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Sample Rate** | 6.912 MHz | 6.144 to 36.864 MHz in 768 kHz steps | Rate of"
        " **Signal**. Must match the broadcast. |\n"
        "| **PLP** | 0 | 0 to 63 | Pipe to decode. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Lock** | Searching, Locked, or Unsupported with what the station uses that"
        " the block does not decode. |\n"
        "| **PLPs** | Pipes the frame carries, with their modulation, code rate and FEC"
        " type. |\n"
        "| **Services** | Services in the service list, with channel, name and "
        "protection. Signed service lists are not read. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "All rows assume a 6.912 MS/s capture of one US channel.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Receive a station | Defaults | Baseband of the channel | Datagrams of pipe 0"
        " |\n"
        "| Receive another pipe | PLP 1 | Same baseband | Datagrams of pipe 1 when "
        "**PLPs** lists it |\n"
        "| Check the signaling | Defaults | Same baseband | The pipes of the frame in "
        "**PLPs** |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| **Lock** stays at Searching | **Sample Rate** does not match the broadcast, "
        "or the signal is weak | Set **Sample Rate** to the broadcast rate, 6.912 MHz "
        "in the United States. |\n"
        "| **PLPs** stays empty while locked | The L1 signaling fails its check | "
        "Improve the signal, since only the strongest L1 protection is decoded. |\n"
        "| **Lock** shows Unsupported | The station uses a layout or pipe the block "
        "does not decode | Pick a pipe from **PLPs** that matches. |\n"
        "| **Services** stays empty while locked | Payload codewords fail their check, "
        "or the pipe does not carry the service list | Improve the signal, or pick the "
        "pipe that carries the service list. |\n"
        "| Frames drop or decode poorly while locked | Echoes past about 90 "
        "microseconds, fast multipath, time-aligned frames, dispersed pipes, or input "
        "buffers over one frame | Move the antenna, and feed buffers of one frame or "
        "less. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each frame is cut at its bootstrap and split into symbols, which are "
        "transformed and equalized from their pilots. The first symbol carries the "
        "signaling that says where the pipe sits in the frame. The pipe's cells are "
        "then gathered, time deinterleaved, demapped and decoded, and the decoded "
        "packets are unpacked into datagrams.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- Services are played by **ATSC 3.0 Channel**.\n"
        "- Its outer code also works alone in the **BCH Decoder**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_RECEIVER_BLOCK_HH
