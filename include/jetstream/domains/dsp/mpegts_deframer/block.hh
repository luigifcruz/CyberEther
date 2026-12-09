#ifndef JETSTREAM_DOMAINS_DSP_MPEGTS_DEFRAMER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_MPEGTS_DEFRAMER_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct MpegtsDeframer : public Block::Config {
    U64 packetsPerTick = 384;

    JST_BLOCK_TYPE(mpegts_deframer);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(packetsPerTick);
    JST_BLOCK_DESCRIPTION(
        "MPEG-TS Deframer",
        "Turns decoded packets into an MPEG-TS stream.",
        "# MPEG-TS Deframer\n"
        "\n"
        "Turns rows of decoded transport packets into a continuous MPEG-TS byte stream."
        " It sits after an outer decoder such as the Reed-Solomon Decoder.\n"
        "\n"
        "- **Sync bytes are restored.** Rows of 187 bytes get the sync byte back, and "
        "rows of 188 bytes pass through.\n"
        "- **Only valid rows are kept.** Rows whose **Valid** flag is 0 are dropped, "
        "and rows past a `packetCount` attribute are ignored.\n"
        "- **The stream keeps a steady size.** Packets that do not fit wait for the "
        "next buffer, and empty slots hold null packets.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Payload** (in) | U8 | Rows of 187 or 188 bytes. |\n"
        "| **Valid** (in) | U8 | One flag per row. |\n"
        "| **Stream** (out) | U8 | **Packets per Tick** packets of 188 bytes, with "
        "attributes kept. The `programList` attribute holds the latest program list. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Packets per Tick** | 384 | 1 or more | Packets written to **Stream** per "
        "buffer. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Valid Packets** | Share of rows that passed the outer code since the "
        "stream started. |\n"
        "| **Dropped Packets** | Valid packets lost because more than 8,192 were "
        "waiting. |\n"
        "| **Programs** | Programs listed in the stream, with channel numbers and names"
        " when the stream carries them. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Rebuild an ATSC 1 stream | Defaults | Clear 187-byte rows from an outer "
        "decoder | 384 packets per buffer |\n"
        "| Repack a packet source | Packets per Tick 128 | 188-byte rows | 128 packets "
        "per buffer |\n"
        "| Absorb bursts from a slow tick | Packets per Tick 1024 | 187-byte rows | "
        "1,024 packets per buffer |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| **Stream** holds only null packets | Every **Valid** flag is 0 | Check the "
        "outer code upstream. |\n"
        "| **Dropped Packets** keeps rising | More packets arrive than **Packets per "
        "Tick** lets out | Raise **Packets per Tick**. |\n"
        "| **Programs** stays empty | No program table arrived intact | Wait a few "
        "seconds or check **Valid Packets**. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each valid row becomes a packet in a waiting queue. Each buffer takes up to "
        "**Packets per Tick** packets from it and fills the rest with null packets.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- Rows and flags come from the **Reed-Solomon Decoder**.\n"
        "- One listed program is kept by **MPEG-TS Program**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_MPEGTS_DEFRAMER_BLOCK_HH
