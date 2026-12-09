#ifndef JETSTREAM_DOMAINS_DSP_MPEGTS_PROGRAM_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_MPEGTS_PROGRAM_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct MpegtsProgram : public Block::Config {
    std::string service = "auto";

    JST_BLOCK_TYPE(mpegts_program);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_PARAMS(service);
    JST_BLOCK_DESCRIPTION(
        "MPEG-TS Program",
        "Keeps one program of a transport stream.",
        "# MPEG-TS Program\n"
        "\n"
        "Keeps one program of a transport stream and hides the others from the decoder."
        " It usually follows the MPEG-TS Deframer or an ATSC 1.0 Receiver, and feeds a "
        "Video Decoder.\n"
        "\n"
        "- **The program list comes from the input.** It reads the `programList` "
        "attribute that the MPEG-TS Deframer adds.\n"
        "- **Only the kept program passes.** Its map table, clock and elementary streams "
        "stay, and other packets become null packets.\n"
        "- **Nothing leaves before a program is chosen.** Until the list names a "
        "program, only the association table and PSIP pass.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Stream** (in) | U8 | One dimension of whole 188-byte packets, with the "
        "`programList` attribute. An optional `byteCount` marks the new bytes. |\n"
        "| **Stream** (out) | U8 | Same size, with `byteCount` set to the packets "
        "written. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Service** | auto | auto, a channel, or a program number | Picks the "
        "program: `auto`, a channel such as `7.1`, or a program number such as `3`. "
        "With `auto`, it takes the lowest channel among programs whose map table PID is "
        "known, or the lowest program number when none has a channel, and keeps it "
        "while its PID stays known. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Service** | The selected channel and name, the program number, or None. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "All rows take the stream of an ATSC 1.0 Receiver.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Keep the first channel | Defaults | 384 packets of 188 bytes | The same "
        "packets, with every other program nulled |\n"
        "| Keep a channel | Service `10.1` | Same packets | Only channel 10.1 stays "
        "visible |\n"
        "| Keep a program number | Service `3` | Same packets | Only program 3 stays "
        "visible |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| **Service** shows None | No program list arrived yet, or no program matches "
        "**Service** | Wait a second, then compare **Service** with the **Programs** "
        "table upstream. |\n"
        "| The decoder never finds a stream | The stream did not pass through the "
        "MPEG-TS Deframer | Feed it from the MPEG-TS Deframer or an ATSC 1.0 Receiver. "
        "|\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "A transport stream lists its programs in one table, and each program's streams"
        " in a map table of its own. The MPEG-TS Deframer reads those map tables, and "
        "this block keeps only the packets they name for the chosen program.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- The program list comes from the **MPEG-TS Deframer**.\n"
        "- **Video Decoder** plays the kept program."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_MPEGTS_PROGRAM_BLOCK_HH
