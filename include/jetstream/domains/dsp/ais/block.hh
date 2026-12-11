#ifndef JETSTREAM_DOMAINS_DSP_AIS_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_AIS_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Ais : public Block::Config {
    std::string slot = "A";
    F32 sampleRate = 2.0e6f;

    JST_BLOCK_TYPE(ais);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(XL);
    JST_BLOCK_PARAMS(slot, sampleRate);
    JST_BLOCK_DESCRIPTION(
        "AIS Decoder",
        "Decodes AIS ship reports for a map.",
        "# AIS Decoder\n"
        "\n"
        "Decodes the reports that ships broadcast on the two AIS channels and sends "
        "each located ship to a Map block. It usually follows an SDR block tuned to 162"
        " MHz, which carries both channels in one capture.\n"
        "\n"
        "- **Both channels come from one capture.** Channels A and B sit 25 kHz below "
        "and above 162 MHz.\n"
        "- **The rate comes from the input.** The Sample Rate setting appears only when"
        " the input has no `sampleRate` attribute.\n"
        "- **A Map block draws the ships.** Set its **Slot** to this block's **Map "
        "Slot**.\n"
        "- **The map updates at most every 250 ms.** Positions and tracks are sent only"
        " after a report arrives.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Input** (in) | F32 or CF32 | Needs a `sampleAxis`, implied for "
        "one-dimensional input. A `batchAxis` is read in order as one stream, and a "
        "`channelAxis` is rejected. Only complex input keeps channels A and B apart. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Map Slot** | Slot A | Slot A, Slot B, Slot C, Slot D | Map that shows the "
        "ships. Every Map set to this slot draws them. |\n"
        "| **Sample Rate** | 2 MHz | At least 0.05 MHz | Rate of an input without a "
        "`sampleRate` attribute. Hidden when the input has one. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Ships** | One row per ship that sent a position or static report since the"
        " block started, with MMSI, Name, Speed (kt), Hdg, Lat, and Lon. Hdg is the "
        "true heading, or the course when no heading is sent. Missing values show a "
        "dash. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "Unless a row's Settings say otherwise, rows assume an SDR block at Frequency "
        "162 MHz.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Track ships | Defaults | 8 batches x 8,192 complex samples at 2 MS/s | Ships"
        " from both channels in one table and on one map |\n"
        "| Lighter capture | SDR Sample Rate 0.288 MHz | 8 batches x 8,192 complex "
        "samples at 288 kS/s | The same ships at a lower cost |\n"
        "| Show ships with aircraft | Map Slot of the ADS-B Decoder | 8 batches x 8,192"
        " complex samples at 2 MS/s | Ships and aircraft on the same map |\n"
        "| Replay a raw recording | File Reader instead of the SDR, Sample Rate 0.288 "
        "MHz | 8,192 complex samples at 288 kS/s, without a `sampleRate` | Ships from "
        "the recording |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block reports a bandwidth or center frequency out of range | The input "
        "rate is below 0.05 MHz | Capture at 0.288 MHz or more. |\n"
        "| The block reports that the signal already has a channel axis | A Filter "
        "split the capture, or the SDR has Channels above 1 | Connect the SDR directly,"
        " with Channels 1. |\n"
        "| The Ships table stays empty | The SDR is not tuned to 162 MHz, or an "
        "untagged input has the wrong Sample Rate | Tune to 162 MHz, set the rate, and "
        "place the antenna in view of the water. |\n"
        "| A ship is in the table but not on the map | Only its name has arrived, which"
        " carries no position | Wait for its next position report. |\n"
        "| The table fills but the map stays empty | No Map block uses this block's Map"
        " Slot | Add a Map, or set its Slot to match. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "A polyphase filter shifts each channel to baseband and resamples it, and each "
        "channel is then FM-demodulated. A bit clock locked onto the symbol transitions"
        " samples it once per bit, and HDLC frames with a bad CRC are dropped. The "
        "libais library reads each ship's position, speed, heading, and name from the "
        "rest.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **Map** draws the ships this block sends.\n"
        "- The band it decodes comes from **SDR**.\n"
        "- **File Reader** replays a recorded capture.\n"
        "- **Filter** shows the same channel split for other signals."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_AIS_BLOCK_HH
