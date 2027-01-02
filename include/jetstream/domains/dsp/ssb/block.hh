#ifndef JETSTREAM_DOMAINS_DSP_SSB_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_SSB_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct SSB : public Block::Config {
    std::string mode = "usb";
    F32 lowCut = 300.0f;
    F32 highCut = 2700.0f;
    F32 frequencyOffset = 0.0f;
    F32 sampleRate = 48e3f;

    JST_BLOCK_TYPE(ssb);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(mode, lowCut, highCut, frequencyOffset, sampleRate);
    JST_BLOCK_DESCRIPTION(
        "SSB Demodulator",
        "Demodulates a single-sideband signal.",
        "# SSB Demodulator\n"
        "\n"
        "Recovers mono audio from an upper or lower single-sideband signal with sharp "
        "sideband rejection. It usually follows a Filter that isolates one band, and "
        "feeds an Audio block.\n"
        "\n"
        "- **Opposite sideband is rejected.** Only frequencies inside the chosen "
        "passband reach the audio output.\n"
        "- **The rate comes from the input.** The Sample Rate setting appears only when"
        " the input has no `sampleRate` attribute.\n"
        "- **Batches form one stream.** Each channel keeps its oscillator phase and "
        "filter state across batches and buffers.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Input** (in) | CF32 | Needs a `sampleAxis`, implied for one-dimensional "
        "input. A `batchAxis` and a `channelAxis` are optional. |\n"
        "| **Output** (out) | F32 | Same shape, with every axis and attribute kept and "
        "`frequency` set to 0. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Mode** | USB | USB, LSB | Sideband to keep above or below the suppressed "
        "carrier. |\n"
        "| **Low Cut** | 300 Hz | 0 Hz or more, below High Cut | Lower edge of the "
        "audio passband. |\n"
        "| **High Cut** | 2,700 Hz | Low Cut + 2e-6 x Sample Rate to below half the "
        "rate | Upper edge of the audio passband. |\n"
        "| **Frequency Offset** | 0 Hz | Within half the rate | Carrier offset in the "
        "input signal, shifted to baseband. |\n"
        "| **Sample Rate** | 48 kHz | Above 0 | Rate of an input without a `sampleRate`"
        " attribute. Hidden when the input has one. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "All rows assume a 48 kS/s input.\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Voice on upper sideband | Defaults | 4,096 complex samples | 4,096 real "
        "samples, 300 to 2,700 Hz passband |\n"
        "| Voice on lower sideband | Mode LSB | 4,096 complex samples | 4,096 real "
        "samples, lower band recovered |\n"
        "| Narrow Morse tone | Low Cut 500 Hz, High Cut 900 Hz | 4,096 complex samples "
        "| 4,096 real samples, 400 Hz band around 700 Hz |\n"
        "| Shifted carrier | Frequency Offset 350 Hz | 4,096 complex samples | 4,096 "
        "real samples, carrier at 350 Hz aligned to 0 Hz |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| Voices sound too high or too low | The carrier does not sit at 0 Hz | Adjust"
        " Frequency Offset until speech sounds natural. |\n"
        "| Speech sounds garbled and inverted | Mode is set to the wrong sideband | "
        "Switch Mode between USB and LSB. |\n"
        "| The block reports that the passband is invalid or too narrow | High Cut "
        "reaches half the rate, or the passband is too narrow for the rate | Keep High "
        "Cut below half the rate, or widen the passband. |\n"
        "| The block reports that the input needs valid signal axis metadata | A "
        "multi-dimensional input has no `sampleAxis` | Mark the axes with a Signal Axes"
        " block. |\n"
        "| The block reports that the input must be complex | The input is not CF32 | "
        "Feed it complex samples from a radio or a Filter. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "The demodulator shifts the chosen sideband center to baseband with a complex "
        "oscillator and filters both components through a sharp Chebyshev low-pass "
        "cascade. A second complex oscillator shifts the filtered signal back to its "
        "audio range and takes the real part. The model below covers one buffer of "
        "finite samples from rest, without non-finite sample recovery.\n"
        "\n"
        "```python\n"
        "import numpy as np\n"
        "from scipy.signal import cheby1, sosfilt\n"
        "\n"
        "def ssb_demodulate(x, mode=\"usb\", low_cut=300.0, high_cut=2700.0,\n"
        "                   frequency_offset=0.0, sample_rate=48e3):\n"
        "    sign = 1.0 if mode == \"usb\" else -1.0\n"
        "    mid = 0.5 * (low_cut + high_cut)\n"
        "    half = 0.5 * (high_cut - low_cut)\n"
        "    n = np.arange(len(x))\n"
        "    lo_in = np.exp(-2j * np.pi * (frequency_offset + sign * mid) / sample_rate * n)\n"
        "    lo_out = np.exp(2j * np.pi * (sign * mid) / sample_rate * n)\n"
        "    sos = cheby1(8, 0.1, half / (sample_rate / 2), output=\"sos\")\n"
        "    return np.real(sosfilt(sos, x * lo_in) * lo_out)\n"
        "```\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **Filter** isolates a channel before demodulation.\n"
        "- **Audio** plays the result.\n"
        "- Fading signals even out with an **AGC** after it.\n"
        "- Amplitude-modulated signals go to the **AM Demodulator**.\n"
        "- Frequency-modulated signals go to the **FM Demodulator**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_SSB_BLOCK_HH
