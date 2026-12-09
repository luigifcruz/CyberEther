#ifndef JETSTREAM_DOMAINS_DSP_ADSB_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_ADSB_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Adsb : public Block::Config {
    std::string slot = "A";

    JST_BLOCK_TYPE(adsb);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(XL);
    JST_BLOCK_PARAMS(slot);
    JST_BLOCK_DESCRIPTION(
        "ADS-B Decoder",
        "Decodes ADS-B Mode S frames and sends aircraft positions to a map.",
        "# ADS-B Decoder\n"
        "\n"
        "Decodes aircraft transponder messages from raw radio samples and sends each "
        "located aircraft to a Map block. It usually follows an SDR block tuned to "
        "1,090 MHz at a 2 MHz sample rate.\n"
        "\n"
        "- **The input must be 2 MS/s.** Set the source to 1,090 MHz with a Sample Rate"
        " of 2 MHz.\n"
        "- **A Map block draws the aircraft.** Add a Map with Slot set to this block's "
        "Map Slot.\n"
        "- **The map updates four times a second.** Positions and tracks are sent at "
        "most every 250 ms.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Input** (in) | CF32 | Needs a contiguous buffer with a `sampleAxis`, "
        "implied for one-dimensional input, and at least 240 samples. A `batchAxis` is "
        "read in order as one stream, and no other axis is allowed. A `sampleRate`, "
        "when set, must be 2 MHz. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Map Slot** | Slot A | Slot A, Slot B, Slot C, Slot D | Map that shows the "
        "aircraft. Every Map set to this slot draws them. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Aircraft** | One row per aircraft heard since the block started, with "
        "ICAO, Callsign, Alt (ft), Speed (kt), Hdg, Lat, and Lon. Missing values show a"
        " dash. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "All rows assume an SDR block at Frequency 1,090 MHz and Sample Rate 2 MHz, "
        "except the last.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Track aircraft | SDR defaults | 8 batches x 8,192 complex samples at 2 MS/s "
        "| 32.8 ms of air per buffer, with 0.4% of frames missed at buffer edges |\n"
        "| Fewer missed frames | SDR with Samples 32,768 | 8 batches x 32,768 complex "
        "samples at 2 MS/s | 131 ms of air per buffer, with 0.1% of frames missed |\n"
        "| Low latency | SDR with Batches 1, Samples 2,048 | 2,048 complex samples at 2"
        " MS/s | 1 ms of air per buffer, with about 12% of frames missed |\n"
        "| Recorded capture | File Reader with Samples 262,144 | 262,144 complex "
        "samples with no `sampleRate` | Decoded as 2 MS/s, since a missing rate is not "
        "checked |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block reports that the input sample rate must be 2 MHz | The source runs"
        " at another rate, such as 2.4 MHz | Set Sample Rate in the source to 2 MHz. |\n"
        "| The Aircraft table stays empty | The source is not tuned to 1,090 MHz, which"
        " the block does not check, or the antenna hears no aircraft | Set Frequency to"
        " 1,090 MHz and place the antenna with a clear view of the sky. |\n"
        "| An aircraft is in the table but not on the map | No even and odd position "
        "frames arrived within 10 seconds of each other | Wait for more frames, or "
        "improve reception. |\n"
        "| The block reports an unsupported input data type | The input is not CF32 | "
        "Feed it the radio samples directly, or convert them with a Cast block. |\n"
        "| The table fills but the map stays empty | No Map block uses this block's Map"
        " Slot | Add a Map, or set its Slot to match. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each buffer becomes a magnitude stream that libmodes scans for transponder "
        "frames, checking each CRC and repairing single-bit errors. Callsign, altitude,"
        " velocity, and position come from extended squitters, and a position needs an "
        "even and an odd frame close together in time. Frames that straddle two buffers"
        " are missed.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **Map** draws the aircraft this block sends.\n"
        "- The band it decodes comes from **SDR**.\n"
        "- **Spectrum Analyzer** shows the transponder bursts on the band.\n"
        "- **File Reader** replays a recorded capture."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_ADSB_BLOCK_HH
