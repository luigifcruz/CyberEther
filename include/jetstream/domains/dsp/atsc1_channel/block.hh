#ifndef JETSTREAM_DOMAINS_DSP_ATSC1_CHANNEL_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_ATSC1_CHANNEL_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Atsc1Channel : public Block::Config {
    std::string service = "auto";
    U64 width = 1280;
    U64 height = 720;
    U64 bufferMs = 750;

    JST_BLOCK_TYPE(atsc1_channel);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(service, width, height, bufferMs);
    JST_BLOCK_DESCRIPTION(
        "ATSC 1.0 Channel",
        "Plays one program of an ATSC stream.",
        "# ATSC 1.0 Channel\n"
        "\n"
        "Plays one program of an ATSC 1.0 channel with the FFmpeg libraries of the "
        "system. It takes the stream of an ATSC 1.0 Receiver, so several channels can "
        "share one receiver.\n"
        "\n"
        "- **The program list comes from the input.** It reads the `programList` "
        "attribute that the receiver adds.\n"
        "- **FFmpeg comes from the system.** Install FFmpeg 6 or newer, or set "
        "`CYBERETHER_FFMPEG_DIRECTORY` to the folder of its libraries.\n"
        "- **Pictures keep their shape.** Each one is scaled to fit **Width** by "
        "**Height**, with black bars.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Stream** (in) | U8 | Transport stream bytes from an ATSC 1.0 Receiver, "
        "with the `programList` attribute. |\n"
        "| **Frame** (out) | F32 | **Height** by **Width** by 3, red, green and blue "
        "from 0 to 1. |\n"
        "| **Audio** (out) | F32 | Stereo audio of 48,000 rows by 2 channels, with "
        "`sampleCount` set to the rows due this buffer. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Service** | auto | auto, a channel, or a program number | Picks the "
        "program: `auto`, a channel such as `10.1`, or a program number. With `auto`, "
        "it takes the lowest channel among programs whose map table PID is known, or "
        "the lowest program number when none has a channel, and keeps it while its PID "
        "stays known. |\n"
        "| **Width** | 1,280 px | 1 to 8,192 px | Width of the output frame. |\n"
        "| **Height** | 720 px | 1 to 8,192 px | Height of the output frame. |\n"
        "| **Buffer** | 750 ms | 0 to 10,000 ms | Media held before playback starts, "
        "and again after the stream runs dry. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Service** | The selected channel and name, the program number, or None. |\n"
        "| **Status** | Waiting for stream, Buffering or Playing, or why the stream "
        "cannot be opened. |\n"
        "| **Video** | Codec, size and frame rate of the video, or None. |\n"
        "| **Audio** | Codec, sample rate and channels of the audio, or None. |\n"
        "| **Frames** | Pictures shown since the block started. |\n"
        "| **Dropped** | Pictures skipped because they came due before the chain could "
        "show them. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "All rows take the stream of an ATSC 1.0 Receiver.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Watch the first channel | Defaults | 384 packets of 188 bytes per buffer | "
        "1,280 by 720 pictures and 48 kHz stereo audio |\n"
        "| Watch a channel | Service `10.1` | Same stream | Pictures and audio of "
        "channel 10.1 |\n"
        "| Fill a small view | Width 640, Height 360 | Same stream | 640 by 360 "
        "pictures |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block reports that FFmpeg was not found | FFmpeg 6 or newer is not "
        "installed | Install the FFmpeg libraries, or set "
        "`CYBERETHER_FFMPEG_DIRECTORY`. |\n"
        "| **Service** shows None | No program list arrived yet, or no program matches "
        "**Service** | Compare **Service** with the **Programs** table of the receiver."
        " |\n"
        "| **Status** stays at Buffering | The receiver delivers too few valid packets "
        "| Check that the receiver is locked, then improve the signal. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Packets of the other programs become null packets, so the decoder only finds "
        "the selected program's streams. FFmpeg decodes them, and each picture and "
        "stretch of audio leaves when its timestamp comes due.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- The stream comes from the **ATSC 1.0 Receiver**.\n"
        "- **Frame** shows the pictures, and **Audio** plays the sound.\n"
        "- The program filter is also a block, **MPEG-TS Program**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_ATSC1_CHANNEL_BLOCK_HH
