#ifndef JETSTREAM_DOMAINS_IO_FILE_READER_BLOCK_HH
#define JETSTREAM_DOMAINS_IO_FILE_READER_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct FileReader : public Block::Config {
    std::string filepath = "";
    std::string fileFormat = "auto";
    std::string dataType = "CF32";
    U64 batchSize = 8192;
    bool loop = true;
    bool playing = true;
    F32 startPosition = 0.0f;
    F32 endPosition = 1.0f;

    JST_BLOCK_TYPE(file_reader);
    JST_BLOCK_DOMAIN("IO");
    JST_BLOCK_PARAMS(filepath, fileFormat, dataType, batchSize, loop, playing,
                     startPosition, endPosition);
    JST_BLOCK_DESCRIPTION(
        "File Reader",
        "Reads signal samples from a file.",
        "# File Reader\n"
        "\n"
        "Reads samples from a Raw I/Q, SigMF, or WAV file, one buffer per cycle, "
        "looping back at the end when asked. It usually starts a chain in place of a "
        "radio, feeding a Throttle and then a Spectrum Analyzer.\n"
        "\n"
        "- **Playback is not paced.** Add a Throttle with Pacing set to Sample Rate to "
        "play in real time.\n"
        "- **Raw I/Q files carry no metadata.** They set neither `sampleRate` nor "
        "`frequency`, so views show no MHz axis.\n"
        "- **Samples come out as stored.** Integer types are not scaled, so convert "
        "them with a Cast block.\n"
        "- **Two WAV channels become complex samples.** The left channel is I and the "
        "right channel is Q.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Output** (out) | Data Type, or the recorded type for SigMF and WAV. | "
        "Samples on a `sampleAxis`, with no other axis. Recordings in SigMF and WAV set"
        " `sampleRate`, and `frequency` from the current capture or the auxi chunk. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Playback** | Playing, Loop on, 0 to 100% | Play, pause, loop, seek, and "
        "start/end bounds | Controls transport, scrubs position, and trims the active "
        "playback window. Streams only support play and pause. |\n"
        "| **File Path** | Empty | An existing file or stream | File to read, or a "
        "stream such as `/dev/stdin` or `/dev/zero`. For SigMF, pick the .sigmf-meta or"
        " .sigmf-data file. A WAV file cannot be a stream. |\n"
        "| **File Format** | Auto | Auto, Raw I/Q, SigMF, WAV | Auto picks SigMF or WAV"
        " by the file extension, and Raw I/Q otherwise. Raw I/Q reads headerless "
        "samples. A SigMF or WAV recording gives its type, sample rate, and frequency. "
        "|\n"
        "| **Data Type** | CF32 | CF64, F64, CF32, F32, CI8, I8, CU8, U8, CI16, I16, "
        "CU16, U16 | Type of each stored sample, and of the output. It must match how "
        "the file was written. Shown only when the file is read as Raw I/Q. |\n"
        "| **Samples** | 8,192 samples | 1 or more | Samples per output buffer, and the"
        " FFT size downstream. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Output |\n"
        "|---|---|---|\n"
        "| Play a radio capture | Defaults | 8,192 complex samples per buffer, 64 KiB "
        "of the file each |\n"
        "| Play an 8-bit capture | Data Type CU8 | 8,192 complex samples per buffer "
        "from 0 to 255, 16 KiB of the file each |\n"
        "| Play a SigMF or WAV recording | Defaults | 8,192 samples per buffer of the "
        "recorded type, with the recorded sample rate and frequency |\n"
        "| Play samples piped in | File Path `/dev/stdin` | 8,192 complex samples per "
        "buffer as the data arrives |\n"
        "| Play once | Loop off | 8,192 complex samples per buffer until the end, then "
        "the last buffer again |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block reports that the file path is empty or the file does not exist | "
        "File Path is not set, or the file was moved or deleted | Pick the file in File"
        " Path. |\n"
        "| The block reports that a SigMF or WAV recording is not supported | The "
        "recording is big-endian, has 24 or 32-bit integers or too many channels, is a "
        ".sigmf archive, or is a WAV stream | Extract the archive, convert the "
        "recording to a supported type, or save the stream to a file. |\n"
        "| The spectrum looks like noise | Data Type does not match how the file was "
        "written | Set Data Type to the type the recorder used, such as the input type "
        "of a File Writer. |\n"
        "| A .wav file starts each pass with a burst of noise | File Format is Raw I/Q,"
        " so the header is read as samples | Set File Format to WAV. |\n"
        "| Views keep showing the same buffer | Playback is paused, the file ended with "
        "loop off in Playback, or a stream ended or has no new data | Resume or enable "
        "loop in Playback, or feed the stream more data. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each cycle reads the next buffer during the compute step, so a slow disk "
        "slows the chain. Untrimmed end-of-file short reads keep older samples, while "
        "trimmed and seek short reads pad with zeros. Streams read without blocking "
        "while a separate thread waits for new data, padding their last buffer with "
        "zeros.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **File Writer** records files that this block plays.\n"
        "- **Throttle** paces playback to the recorded sample rate.\n"
        "- **Cast** scales integer samples to F32 or CF32.\n"
        "- **Signal Attributes** sets the rate and frequency of Raw I/Q files.\n"
        "- **Spectrum Analyzer** shows the recorded band."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_IO_FILE_READER_BLOCK_HH
