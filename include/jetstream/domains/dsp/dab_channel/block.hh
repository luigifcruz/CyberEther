#ifndef JETSTREAM_DOMAINS_DSP_DAB_CHANNEL_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_DAB_CHANNEL_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct DabChannel : public Block::Config {
    std::string service = "auto";

    JST_BLOCK_TYPE(dab_channel);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(service);
    JST_BLOCK_DESCRIPTION(
        "DAB Channel",
        "Plays one service of a DAB ensemble.",
        "# DAB Channel\n"
        "\n"
        "Follows one service of a DAB ensemble and decodes its audio with the FFmpeg "
        "libraries of the system. It takes the multiplex from DAB Receiver, so several "
        "channels can share one receiver.\n"
        "\n"
        "- **The service list comes from the input.** It reads the `ensemble` attribute"
        " that DAB Receiver adds.\n"
        "- **FFmpeg comes from the system.** Install FFmpeg 6 or newer, or set "
        "`CYBERETHER_FFMPEG_DIRECTORY` to the folder of its libraries.\n"
        "- **Both service types play.** Layer II and AAC services come out as the same "
        "48 kHz stereo audio.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Multiplex** (in) | F32 | Two dimensions, `[72, 3072]`, from DAB Receiver "
        "with the `ensemble` attribute. |\n"
        "| **Audio** (out) | F32 | Stereo audio of 48,000 rows by 2 channels, with "
        "`sampleCount` set to the rows due this buffer. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Service** | auto | auto, a service ID, or a label | Picks the service: "
        "`auto` for the first one listed, an ID of four or eight hexadecimal digits "
        "without `0x` such as `C221`, or a label in any case. An ID match wins over a "
        "label with the same text. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Service** | The selected service ID and label, or None. |\n"
        "| **Audio** | Layer II for a DAB service, or the AAC profile, rate and "
        "channels of a DAB+ service. |\n"
        "| **Audio Frames** | Audio frames found since the block started. |\n"
        "| **Status** | Waiting for stream, Buffering or Playing, or why the stream "
        "cannot be decoded. |\n"
        "| **Failed** | Superframes that lost sync and audio units that failed their "
        "check. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "All rows take the multiplex of DAB Receiver.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Play the first service | Defaults | One frame of multiplex bits | 48 kHz "
        "stereo audio of the first listed service |\n"
        "| Play a station by name | Service `BBC Radio 2` | Same multiplex | 48 kHz "
        "stereo audio of that service |\n"
        "| Play a station by ID | Service `C221` | Same multiplex | 48 kHz stereo audio"
        " of service C221 |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block reports that FFmpeg was not found | FFmpeg 6 or newer is not "
        "installed | Install the FFmpeg libraries, or set "
        "`CYBERETHER_FFMPEG_DIRECTORY`. |\n"
        "| **Service** shows None | No service list has arrived, or none matches "
        "**Service** | Compare **Service** with the Services table of DAB Receiver. |\n"
        "| No audio at first | Time deinterleaving needs fifteen CIFs, FFmpeg probes the "
        "stream, and playback waits for its buffer | Wait a few seconds. |\n"
        "| **Failed** climbs steadily | The signal is weak | Improve the antenna or the"
        " gain. |\n"
        "| A DAB+ service plays in mono with dull treble | FFmpeg 6 drops spectral band "
        "replication and parametric stereo for DAB+ audio | Install a newer FFmpeg. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "The frame's CIFs are time deinterleaved, the service's subchannel is cut out "
        "and decoded with its own puncturing, and energy dispersal is removed. Layer II"
        " frames pass through, and DAB+ superframes are corrected and split into audio "
        "units. FFmpeg decodes those frames, and the audio leaves as its timestamps "
        "come due.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- The multiplex comes from **DAB Receiver**.\n"
        "- **Audio** plays the sound.\n"
        "- The same decoding works alone in the **Video Decoder**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_DAB_CHANNEL_BLOCK_HH
