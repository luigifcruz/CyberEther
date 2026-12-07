#ifndef JETSTREAM_DOMAINS_IO_VIDEO_DECODER_BLOCK_HH
#define JETSTREAM_DOMAINS_IO_VIDEO_DECODER_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct VideoDecoder : public Block::Config {
    U64 width = 640;
    U64 height = 360;
    std::string inputFormat = "auto";
    U64 audioSampleRate = 48000;
    U64 bufferMs = 750;

    JST_BLOCK_TYPE(video_decoder);
    JST_BLOCK_DOMAIN("IO");
    JST_BLOCK_PARAMS(width, height, inputFormat, audioSampleRate, bufferMs);
    JST_BLOCK_DESCRIPTION(
        "Video Decoder",
        "Decodes compressed video and audio.",
        "# Video Decoder\n"
        "\n"
        "Decodes a compressed byte stream into pictures and stereo audio with the "
        "FFmpeg libraries of the system. It usually follows the MPEG-TS Deframer or a "
        "File Reader, and feeds a Frame view and an Audio block.\n"
        "\n"
        "- **FFmpeg comes from the system.** Install FFmpeg 6 or newer, or set "
        "`CYBERETHER_FFMPEG_DIRECTORY` to the folder of its libraries.\n"
        "- **The stream clock paces playback.** Pictures and audio leave when their "
        "timestamps come due, so radios and files play in real time.\n"
        "- **Pictures keep their shape.** Each one is scaled to fit **Width** by "
        "**Height**, with black bars.\n"
        "- **High dynamic range is tone mapped.** FFmpeg zscale and tonemap bring HDR10"
        " and HLG pictures to standard range, if libavfilter has zimg.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Stream** (in) | U8 | One-dimensional bytes. A `byteCount` attribute marks "
        "how many leading bytes are new. |\n"
        "| **Frame** (out) | F32 | **Height** by **Width** by 3, red, green and blue "
        "from 0 to 1. |\n"
        "| **Audio** (out) | F32 | **Audio Rate** rows by 2 channels, with "
        "`sampleCount` set to the rows due this buffer and `sampleRate` set to the "
        "audio rate. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Width** | 640 px | 1 to 8,192 px | Width of the output frame. |\n"
        "| **Height** | 360 px | 1 to 8,192 px | Height of the output frame. |\n"
        "| **Input Format** | Auto | Auto, H.264, HEVC, MP4, MPEG-2 Video, MPEG-TS | "
        "Container of the stream. Auto detects it. |\n"
        "| **Audio Rate** | 48,000 Hz | 8,000 to 192,000 Hz | Sample rate of the audio "
        "output. |\n"
        "| **Buffer** | 750 ms | 0 to 10,000 ms | Media held before playback starts, "
        "and again after the stream runs dry. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Status** | Waiting for stream, Buffering or Playing, or why the stream "
        "cannot be opened. |\n"
        "| **Video** | Codec, size and frame rate of the video, HDR10 or HLG for HDR "
        "video, or None. It adds not tone mapped when HDR could not be tone mapped. |\n"
        "| **Audio** | Codec, sample rate and channels of the audio, or None. |\n"
        "| **Frames** | Pictures shown since the block started. |\n"
        "| **Dropped** | Pictures skipped because they came due before the chain could "
        "show them. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Watch an ATSC 1.0 channel | Input Format MPEG-TS | Bytes from the MPEG-TS "
        "Deframer | 640 by 360 pictures and 48 kHz stereo audio |\n"
        "| Watch an ATSC 3.0 service | Input Format MP4 | Fragmented MP4 of an ATSC 3.0"
        " service | 640 by 360 pictures and no audio |\n"
        "| Play a recorded file | Width 1,280, Height 720 | File Reader with Data Type "
        "U8 and Samples 8,192 | 1,280 by 720 pictures at the file frame rate |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block reports that FFmpeg was not found | FFmpeg 6 or newer is not "
        "installed | Install the FFmpeg libraries, or set "
        "`CYBERETHER_FFMPEG_DIRECTORY`. |\n"
        "| **Status** says the stream cannot be opened | **Input Format** does not "
        "match the bytes | Pick the right format, or Auto. |\n"
        "| A recorded MP4 never plays | Its index comes after the media, and the "
        "input cannot seek back | Remux the file with the index first. |\n"
        "| **Dropped** climbs while a file plays | Each File Reader batch holds more "
        "than one picture of the stream | Lower the File Reader **Samples**, or add a "
        "Throttle after it. |\n"
        "| **Status** stays at Buffering | The stream arrives slower than real time | "
        "Lower **Buffer**, or check the chain upstream. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "A background thread decodes the stream with FFmpeg, tone maps HDR pictures "
        "with its filters, and queues pictures and audio with their timestamps. "
        "Each buffer shows the newest due picture on a clock started once Buffer is "
        "full, with the audio due since the last buffer. When the queue is full, the "
        "block holds its input until the next picture comes due, which paces a source "
        "that runs ahead.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **Frame** shows the pictures.\n"
        "- **Audio** plays the sound.\n"
        "- Broadcast streams come from the **MPEG-TS Deframer**.\n"
        "- The broadcast channel blocks, such as **ATSC 3.0 Channel**, run it inside.\n"
        "- **Throttle** paces a File Reader with large batches."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_IO_VIDEO_DECODER_BLOCK_HH
