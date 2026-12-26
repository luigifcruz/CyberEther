#ifndef JETSTREAM_DOMAINS_DSP_ATSC1_RECEIVER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_ATSC1_RECEIVER_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Atsc1Receiver : public Block::Config {
    F32 sampleRate = 10.0e6f;

    JST_BLOCK_TYPE(atsc1_receiver);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(L);
    JST_BLOCK_PARAMS(sampleRate);
    JST_BLOCK_DESCRIPTION(
        "ATSC 1.0 Receiver",
        "Receives 8-VSB broadcasts as MPEG-TS.",
        "# ATSC 1.0 Receiver\n"
        "\n"
        "Receives an 8-VSB terrestrial television channel and recovers its MPEG "
        "transport stream. It sits after a tuner or file source and before a transport "
        "stream consumer.\n"
        "\n"
        "- **Every stage runs inside.** Filtering, demodulation, trellis decoding, "
        "deinterleaving, Reed-Solomon correction and derandomizing all happen in this "
        "block.\n"
        "- **The stream keeps a steady size.** Each buffer holds as many packets as one"
        " **Signal** buffer can carry, padded with null packets.\n"
        "- **Lock takes a moment.** Packets appear after the pilot, segment sync and "
        "field sync are found.\n"
        "- **The rate comes from the input.** The Sample Rate setting appears only when"
        " the input has no `sampleRate` attribute.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Signal** (in) | CF32 | Complex baseband centered on the channel, at 6 to "
        "40 MS/s. Needs a contiguous buffer with a `sampleAxis`, implied for "
        "one-dimensional input. A `batchAxis` is read in order as one stream, and a "
        "`channelAxis` is rejected. |\n"
        "| **Stream** (out) | U8 | One **Signal** buffer's worth of 188-byte packets. "
        "The `programList` attribute holds the latest program list. |\n"
        "| **Constellation** (out) | CF32 | Symbol level against slicer error, for a "
        "Constellation view. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Sample Rate** | 10 MHz | 6 to 40 MHz | Rate of an input without a "
        "`sampleRate` attribute. Hidden when the input has one. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Lock** | Locked once field sync is found, Searching after it is missed. |\n"
        "| **SNR** | Signal-to-noise ratio from the slicer error, in dB. |\n"
        "| **Programs** | Programs listed in the stream, with channel numbers and names"
        " when the stream carries them. |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block errors on its sample rate | The rate is outside 6 to 40 MS/s | "
        "Capture at 10 MS/s or more, up to 40 MS/s. |\n"
        "| **Lock** stays at Searching | The channel is off center, or the rate is "
        "below 10 MS/s | Center the tuner on the channel and capture at 10 MS/s or "
        "more. |\n"
        "| **SNR** stays low or the picture breaks up | Weak signal, clipping or "
        "multipath | Check the antenna and gain, and watch **Constellation** for eight "
        "clear levels. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "A root-raised-cosine filter feeds the demodulator, and the decoded segments "
        "pass through trellis decoding, byte deinterleaving, Reed-Solomon correction "
        "and derandomizing.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- Programs are played by **ATSC 1.0 Channel**.\n"
        "- Its outer code also works alone in the **Reed-Solomon Decoder**.\n"
        "- Symbols are plotted by **Constellation**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_ATSC1_RECEIVER_BLOCK_HH
