#ifndef JETSTREAM_DOMAINS_DSP_ATSC1_RECEIVER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_ATSC1_RECEIVER_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Atsc1Receiver : public Block::Config {
    F64 sampleRate = 10000000.0;
    U64 packetsPerTick = 384;

    JST_BLOCK_TYPE(atsc1_receiver);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(L);
    JST_BLOCK_PARAMS(sampleRate, packetsPerTick);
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
        "- **The stream keeps a steady size.** Each buffer holds **Packets per Tick** "
        "packets, padded with null packets.\n"
        "- **Lock takes a moment.** Packets appear after the pilot, segment sync and "
        "field sync are found.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Signal** (in) | CF32 | One-dimensional complex baseband centered on the "
        "channel, at **Sample Rate**. |\n"
        "| **Stream** (out) | U8 | **Packets per Tick** packets of 188 bytes. The "
        "`programList` attribute holds the latest program list. |\n"
        "| **Constellation** (out) | CF32 | Symbol level against slicer error, for a "
        "Constellation view. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Sample Rate** | 10 MHz | 6 to 40 MHz | Rate of **Signal**. Lock is unreliable "
        "below 10 MHz. |\n"
        "| **Packets per Tick** | 384 | 1 or more | Packets written to **Stream** per "
        "buffer. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Lock** | Locked once field sync is found, Searching after it is missed. |\n"
        "| **SNR** | Signal-to-noise ratio from the slicer error, in dB. |\n"
        "| **Valid Packets** | Share of packets that passed Reed-Solomon correction "
        "since the stream started. |\n"
        "| **Dropped Packets** | Valid packets lost because the output queue was "
        "full. |\n"
        "| **Programs** | Programs listed in the stream, with channel numbers and names"
        " when the stream carries them. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Receive a 10 MS/s capture | Defaults | 10 MS/s IQ centered on the channel | "
        "384 packets per buffer |\n"
        "| Receive from a faster tuner | Sample Rate 20 MHz | 20 MS/s IQ | 384 packets "
        "per buffer |\n"
        "| Absorb bursty buffers | Packets per Tick 1024 | Large IQ buffers | 1,024 "
        "packets per buffer |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| **Lock** stays at Searching | The channel is off center, or **Sample Rate** "
        "is wrong | Center the tuner on the channel and match **Sample Rate** to it. |\n"
        "| **Valid Packets** stays low | Weak signal, clipping or multipath | Check the"
        " antenna and gain, and watch **Constellation** for eight clear levels. |\n"
        "| **Dropped Packets** keeps rising | More packets arrive than **Packets per "
        "Tick** lets out | Raise **Packets per Tick**. |\n"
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
