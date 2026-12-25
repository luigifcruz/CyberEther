#ifndef JETSTREAM_DOMAINS_DSP_DVBS2_RECEIVER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_DVBS2_RECEIVER_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Dvbs2Receiver : public Block::Config {
    F32 sampleRate = 1.0e6f;
    F32 symbolRate = 500.0e3f;
    std::string modcod = "QPSK 1/2";
    std::string frameSize = "Normal";
    bool pilots = true;
    std::string rolloff = "0.25";
    U64 goldCode = 0;
    U64 maxIterations = 20;

    JST_BLOCK_TYPE(dvbs2_receiver);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(L);
    JST_BLOCK_PARAMS(sampleRate, symbolRate, modcod, frameSize, pilots, rolloff, goldCode, maxIterations);
    JST_BLOCK_DESCRIPTION(
        "DVB-S2 Receiver",
        "Recovers a DVB-S2 transport stream.",
        "# DVB-S2 Receiver\n"
        "\n"
        "Recovers one constant-coding DVB-S2 transport stream. Connect channel-centered "
        "complex baseband from an SDR or sample file.\n"
        "\n"
        "- **Match the transmitter.** Set its MODCOD, frame size, pilots, roll-off, and Gold code.\n"
        "- **Set the symbol rate.** Input sample-rate metadata takes precedence over the fallback Sample Rate setting.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Signal** (in) | CF32 | Contiguous flat or batched IQ in time order, at 2 to 8 samples per symbol. |\n"
        "| **Stream** (out) | U8 | Complete 188-byte MPEG-TS packets. The `byteCount` attribute gives the valid prefix. |\n"
        "| **Constellation** (out) | CF32 | Corrected symbols scaled by 2/3 for display. The `packetCount` attribute gives the number of valid leading rows. |\n"
        "\n"
        "The demapper uses the original symbols. Reception gaps do not produce filler packets.\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **PL Header MER** | Modulation error ratio of the latest locked header, in dB. |\n"
        "| **BBFRAME FER** | Fraction of observed frames rejected by FEC or header validation since start. Missed frames are not counted. |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| Locked but no playback | Physical lock does not guarantee valid transport | Check rejected frame and packet CRC counts. |"
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_DVBS2_RECEIVER_BLOCK_HH
