#ifndef JETSTREAM_DOMAINS_DSP_OFDM_SYNC_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_OFDM_SYNC_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct OfdmSync : public Block::Config {
    U64 fftSize = 2048;
    U64 guardInterval = 504;
    U64 symbolCount = 76;
    U64 startOffset = 0;
    F64 phaseIncrement = 0.0;
    F64 initialPhase = 0.0;
    bool fftShift = true;

    JST_BLOCK_TYPE(ofdm_sync);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(fftSize, guardInterval, symbolCount, startOffset,
                     phaseIncrement, initialPhase, fftShift);
    JST_BLOCK_DESCRIPTION(
        "OFDM Sync",
        "Removes guard intervals from OFDM symbols.",
        "# OFDM Sync\n"
        "\n"
        "Cuts OFDM symbol bodies out of a time-domain frame, drops their guard "
        "intervals, and removes a carrier offset. It sits between a frame synchronizer "
        "and an FFT.\n"
        "\n"
        "- **Attributes override the phase settings.** When **Signal** carries "
        "`phaseIncrement` or `initialPhase`, those values replace the settings, and the"
        " output drops them.\n"
        "- **Phase runs across the frame.** The rotation continues through the guard "
        "intervals, so symbols stay phase coherent.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Signal** (in) | CF32 | Contiguous one-dimensional samples covering every guard "
        "interval and symbol after **Start Offset**. |\n"
        "| **Symbols** (out) | CF32 | **Symbols** by **FFT Size**, with `batchAxis` 0, "
        "`sampleAxis` 1 and attributes kept. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **FFT Size** | 2,048 | 1 or more | Symbol body length in samples. Must be "
        "even with **FFT Shift**. |\n"
        "| **Guard Interval** | 504 | 0 or more | Samples skipped before each body. |\n"
        "| **Symbols** | 76 | 1 or more | Symbols cut from each frame. |\n"
        "| **Start Offset** | 0 | 0 or more | Samples skipped before the first guard "
        "interval. |\n"
        "| **Phase Increment** | 0 rad | Any | Rotation added for each sample. |\n"
        "| **Initial Phase** | 0 rad | Any | Rotation at **Start Offset**. |\n"
        "| **FFT Shift** | Enabled | Enabled or Disabled | Negates every odd sample so "
        "the FFT puts DC in the center bin. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Cut a DAB Mode I frame | Defaults | 193,952 samples | 76 by 2,048 symbols |\n"
        "| Cut an ATSC 3 32K frame | FFT Size 32768, Guard Interval 1024, Symbols 49 | "
        "1,655,808 samples | 49 by 32,768 symbols |\n"
        "| Remove a known carrier offset | Phase Increment -0.001 rad | 193,952 samples"
        " | Derotated 76 by 2,048 symbols |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| Block rejects the input | **Signal** is shorter than the symbols need | "
        "Lower **Symbols** or feed a longer frame. |\n"
        "| Spectrum is split at the edges after the FFT | The **FFT Shift** setting "
        "does not match the next block | Toggle **FFT Shift**. |\n"
        "| Constellation spins from symbol to symbol | The carrier offset is wrong | "
        "Feed `phaseIncrement` from the frame synchronizer or adjust **Phase "
        "Increment**. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each output sample is the body sample times a rotation of **Initial Phase** "
        "plus **Phase Increment** for every sample since **Start Offset**.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- Symbols become carriers in **FFT**.\n"
        "- **Phase Correction** rotates whole batches instead of single samples."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_OFDM_SYNC_BLOCK_HH
