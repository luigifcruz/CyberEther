#ifndef JETSTREAM_DOMAINS_DSP_AIS_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_AIS_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Ais : public Block::Config {
    std::string slot = "A";

    JST_BLOCK_TYPE(ais);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(XL);
    JST_BLOCK_PARAMS(slot);
    JST_BLOCK_DESCRIPTION(
        "AIS Decoder",
        "Decodes AIS ship reports for a map.",
        "# AIS Decoder\n"
        "\n"
        "Decodes the reports that ships broadcast on the two AIS channels and sends each "
        "located ship to a Map block. It usually follows a Filter block that splits a "
        "capture tuned to 162 MHz into the two channels.\n"
        "\n"
        "- **The input is one or two baseband channels.** A Filter with Center "
        "-0.025 and 0.025 MHz and Bandwidth 0.048 MHz makes both.\n"
        "- **A Map block draws the ships.** Set its **Slot** to this block's **Map "
        "Slot**.\n"
        "- **The map updates at most every 250 ms.** Positions and tracks are "
        "sent only after a report arrives.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Input** (in) | CF32 | Needs a contiguous buffer with a `sampleAxis`, "
        "implied for one-dimensional input. A `batchAxis` is read in order as one "
        "stream, and every other index, such as each Filter head, is decoded as its own"
        " channel. The `sampleRate` sets the bit timing and must be 38.4 kHz to 20 MHz,"
        " and input without one is read as 48 kHz. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Map Slot** | Slot A | Slot A, Slot B, Slot C, Slot D | Map that shows the "
        "ships. Every Map set to this slot draws them. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Ships** | One row per ship that sent a position or static report since the "
        "block started, with MMSI, Name, "
        "Speed (kt), Hdg, Lat, and Lon. Hdg is the true heading, or the course when no "
        "heading is sent. Missing values show a dash. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "Unless a row's Settings say otherwise, rows assume an SDR block at Frequency "
        "162 MHz, Sample Rate 0.288 MHz, and "
        "Samples 28,800, followed by a Filter with Sample Rate 0.288 MHz, Center -0.025 "
        "and 0.025 MHz, Heads 2, Bandwidth 0.048 MHz, and Taps 121.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Track ships | Defaults | 8 batches x 2 heads x 4,800 samples at 48 kS/s | "
        "Ships from both channels in one table and on one map |\n"
        "| Show ships with aircraft | Map Slot of the ADS-B Decoder | 8 batches x 2 "
        "heads x 4,800 samples at 48 kS/s | Ships and aircraft on the same map |\n"
        "| One channel only | Filter Heads 1 at Center -0.025 MHz | 8 batches x 1 head "
        "x 4,800 samples at 48 kS/s | Ships heard on channel A |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block reports that the input sample rate must be at least 38.4 kHz | "
        "The Filter Bandwidth, or the rate of a capture, is too low | Set the Filter "
        "as in the Recipes. |\n"
        "| The Ships table stays empty | The SDR is not tuned to 162 MHz, or the "
        "Filter Center is not -0.025 and 0.025 MHz | Set them as in the Recipes, and "
        "place the antenna in view of the water. |\n"
        "| A ship is in the table but not on the map | Only its name has arrived, "
        "which carries no position | Wait for its next position report. |\n"
        "| The table fills but the map stays empty | No Map block uses this block's Map"
        " Slot | Add a Map, or set its Slot to match. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each channel is FM-demodulated, and a bit clock that locks onto the symbol "
        "transitions samples it once per bit. The bits are decoded and cut into HDLC "
        "frames, and frames with a bad CRC are dropped. The libais library reads each ship's "
        "position, speed, heading, and name from the rest.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **Map** draws the ships this block sends.\n"
        "- **Filter** splits the capture into the two AIS channels.\n"
        "- The band it decodes comes from **SDR**.\n"
        "- **File Reader** replays a recorded capture."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_AIS_BLOCK_HH
