#ifndef JETSTREAM_DOMAINS_DSP_PILOT_EQUALIZER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_PILOT_EQUALIZER_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct PilotEqualizer : public Block::Config {
    U64 activeStart = 0;
    U64 carrierCount = 0;
    bool phaseTracking = false;

    JST_BLOCK_TYPE(pilot_equalizer);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(activeStart, carrierCount, phaseTracking);
    JST_BLOCK_DESCRIPTION(
        "Pilot Equalizer",
        "Equalizes OFDM carriers and gathers cells.",
        "# Pilot Equalizer\n"
        "\n"
        "Divides OFDM carriers by a channel estimate and gathers the payload cells a "
        "cell map lists. It sits between a channel estimator and a Soft Demapper.\n"
        "\n"
        "- **Cell map entries pick cells.** Each entry holds the symbol in its upper 16"
        " bits and the carrier in its lower 16 bits.\n"
        "- **Entries outside the grid give zeros.** Their cell and reliability are 0.\n"
        "- **Reliability follows channel power.** A Soft Demapper uses it to weight "
        "each cell.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Spectra** (in) | CF32 | Contiguous symbols by FFT bins. |\n"
        "| **Channel** (in) | CF32 | One-dimensional response, one value per active "
        "carrier. |\n"
        "| **Cell Map** (in) | U32 | One-dimensional list of cells to gather. |\n"
        "| **Symbol Correction** (in) | F32 | Shown with **Phase Tracking**. Symbols by"
        " amplitude, phase intercept, phase slope in radians across the active band, "
        "and reliability gain. |\n"
        "| **Cells** (out) | CF32 | One equalized cell per map entry, with attributes "
        "kept. |\n"
        "| **Reliability** (out) | F32 | One weight per map entry. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Active Start** | 0 | 0 or more | Spectra bin of the first active carrier. "
        "|\n"
        "| **Carriers** | 0 | 0 to 65,536 | Active carriers, or 0 for the **Channel** "
        "length. |\n"
        "| **Phase Tracking** | Disabled | Enabled or Disabled | Adds the **Symbol "
        "Correction** input. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Equalize an ATSC 3 32K frame | Active Start 2560, Carriers 27649 | 49 by "
        "32,768 spectra | One cell per map entry |\n"
        "| Equalize every bin | Defaults | Spectra as wide as **Channel** | One cell "
        "per map entry |\n"
        "| Remove phase drift between symbols | Phase Tracking Enabled | Spectra and "
        "four corrections per symbol | Phase-corrected cells |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| Block rejects the inputs | Carriers run past the **Spectra** width | Lower "
        "**Active Start** or **Carriers**. |\n"
        "| Many cells are 0 | Map entries point past the symbols or carriers | Match "
        "**Carriers** and the map to the frame. |\n"
        "| Constellation spins from symbol to symbol | Phase drift between symbols is "
        "not removed | Enable **Phase Tracking** and connect **Symbol Correction**. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each cell is its bin divided by the channel response, and by the symbol "
        "correction when one is connected. The correction phase grows linearly across "
        "the carriers, with the intercept at the band center.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- Spectra come from **FFT**.\n"
        "- **Soft Demapper** turns the cells into soft bits."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_PILOT_EQUALIZER_BLOCK_HH
