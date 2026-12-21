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
        "Recovers a single constant-coding DVB-S2 MPEG transport stream.",
        "# DVB-S2 Receiver\n"
        "\n"
        "Connect channel-centered complex baseband from an SDR or sample file. Select "
        "the transmitter's MODCOD, FEC frame size, pilots, roll-off and Gold code. "
        "This receiver supports single-stream CCM MPEG-TS on the CPU.\n"
        "\n"
        "- **Signal (CF32):** contiguous flat or batched IQ in time order. Set the "
        "symbol rate and provide 2 to 8 samples per symbol. Input sample-rate metadata "
        "takes precedence over the fallback Sample Rate setting.\n"
        "- **Stream (U8):** complete 188-byte MPEG-TS packets. The `byteCount` attribute "
        "gives the valid prefix, with no fabricated packets on a reception gap.\n"
        "- **Constellation (CF32):** corrected XFECFRAME cells scaled by 2/3 for display. "
        "Soft demapping uses the original cells. The `packetCount` attribute gives "
        "the number of new rows.\n"
        "\n"
        "Lock indicates physical frame alignment, not valid transport. Check the rejected "
        "BBFRAME and packet CRC readouts if lock is present but playback fails.\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Meaning |\n"
        "|---|---|\n"
        "| **PL Header MER** | Modulation error ratio of the latest locked header, in dB. |\n"
        "| **BBFRAME FER** | Fraction of observed frames rejected by FEC or header validation since start. Missed frames are not counted. |\n");
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_DVBS2_RECEIVER_BLOCK_HH
