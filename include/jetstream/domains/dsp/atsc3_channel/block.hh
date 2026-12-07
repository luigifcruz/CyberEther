#ifndef JETSTREAM_DOMAINS_DSP_ATSC3_CHANNEL_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_ATSC3_CHANNEL_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Atsc3Channel : public Block::Config {
    std::string service = "auto";
    U64 width = 1280;
    U64 height = 720;

    JST_BLOCK_TYPE(atsc3_channel);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(service, width, height);
    JST_BLOCK_DESCRIPTION(
        "ATSC 3.0 Channel",
        "Plays one service of an ATSC pipe.",
        "# ATSC 3.0 Channel\n"
        "\n"
        "Plays the video of one ATSC 3.0 service with the FFmpeg libraries of the "
        "system. It takes the packets of an ATSC 3.0 Receiver, so several channels can "
        "share one receiver.\n"
        "\n"
        "- **The service list comes from the input.** It reads the `serviceList` "
        "attribute that the receiver adds.\n"
        "- **FFmpeg comes from the system.** Install FFmpeg 6 or newer, or set "
        "`CYBERETHER_FFMPEG_DIRECTORY` to the folder of its libraries.\n"
        "- **Pictures keep their shape.** Each one is scaled to fit **Width** by "
        "**Height**, with black bars.\n"
        "- **Playback starts after a short buffer.** It holds 750 ms of media first, "
        "and again after the stream runs dry.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Packets** (in) | U8 | IPv4 datagrams from an ATSC 3.0 Receiver, each after"
        " its length, with the `serviceList` attribute. |\n"
        "| **Frame** (out) | F32 | **Height** by **Width** by 3, red, green and blue "
        "from 0 to 1. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Service** | auto | auto, a channel, or a service ID | Picks the service: "
        "`auto` for the first visible TV service that is not encrypted, a channel such "
        "as `4.1`, or a service ID from the Services table of the receiver. Only "
        "services carried over ROUTE can be picked. |\n"
        "| **Width** | 1,280 px | 1 to 8,192 px | Width of the output frame. |\n"
        "| **Height** | 720 px | 1 to 8,192 px | Height of the output frame. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Service** | The selected channel and name, or None. |\n"
        "| **Status** | Waiting for stream, Buffering or Playing, or why the stream "
        "cannot be opened. |\n"
        "| **Video** | Codec, size and frame rate of the video, or None. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "All rows take the packets of an ATSC 3.0 Receiver.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Watch the first service | Defaults | Packets of one pipe | 1,280 by 720 "
        "pictures |\n"
        "| Watch a channel | Service `4.1` | Same packets | Pictures of channel 4.1 |\n"
        "| Fill a small view | Width 640, Height 360 | Same packets | 640 by 360 "
        "pictures |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block reports that FFmpeg was not found | FFmpeg 6 or newer is not "
        "installed | Install the FFmpeg libraries, or set "
        "`CYBERETHER_FFMPEG_DIRECTORY`. |\n"
        "| **Service** shows None | No service list arrived yet, or no service matches "
        "**Service** | Compare **Service** with the **Services** table of the receiver."
        " |\n"
        "| **Status** stays at Buffering | The receiver delivers too few datagrams | "
        "Check that the receiver is locked, then improve the signal. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "The video segments of the selected service are rebuilt from their sessions "
        "into a fragmented movie stream. FFmpeg decodes them, and each picture leaves "
        "when its timestamp comes due.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- The packets come from the **ATSC 3.0 Receiver**.\n"
        "- **Frame** shows the pictures.\n"
        "- The same decoding works alone in the **Video Decoder**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_ATSC3_CHANNEL_BLOCK_HH
