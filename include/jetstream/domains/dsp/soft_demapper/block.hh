#ifndef JETSTREAM_DOMAINS_DSP_SOFT_DEMAPPER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_SOFT_DEMAPPER_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct SoftDemapper : public Block::Config {
    std::string constellation = "256nuc";
    F32 noiseFactor = 0.5f;
    F32 noiseVariance = 0.0f;
    bool exactLogMap = false;
    F32 llrClip = 16.0f;

    JST_BLOCK_TYPE(soft_demapper);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(constellation, noiseFactor, noiseVariance, exactLogMap, llrClip);
    JST_BLOCK_DESCRIPTION(
        "Soft Demapper",
        "Turns constellation symbols into soft bits.",
        "# Soft Demapper\n"
        "\n"
        "Maps complex constellation symbols into soft bit log-likelihood ratios for "
        "forward error correction. It sits between an equalizer or deinterleaver and an"
        " LDPC or Viterbi decoder.\n"
        "\n"
        "- **Positive values favor zero bits.** Output log-likelihood ratios follow the"
        " standard soft-decision sign convention.\n"
        "- **Noise estimation can run automatically.** Leave **Noise Variance** at 0 to"
        " estimate variance directly from each symbol block.\n"
        "- **Plain and ATSC 3 QPSK differ by axis.** Plain QPSK puts the first bit on "
        "the real axis, ATSC 3 QPSK on the imaginary axis.\n"
        "- **The DAB mapping groups the bits.** With DAB QPSK, each row holds all first"
        " bits, then all second bits, as DAB carries them.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Cells** (in) | CF32 | One-dimensional or two-dimensional complex symbols. "
        "|\n"
        "| **LLRs** (out) | F32 | Soft bit log-likelihood ratios matching the "
        "constellation bit width, with attributes kept. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Constellation** | 256-NUC | 16-QAM, 64-QAM, 256-NUC, 256-QAM, ATSC 3 QPSK, "
        "DAB QPSK, QPSK | Symbol mapping used to compute bit likelihoods. |\n"
        "| **Noise Factor** | 0.5 | Above 0 | Scaling factor applied to estimated noise"
        " variance. |\n"
        "| **Noise Variance** | 0 | 0 or more | Fixed noise variance override, or 0 for"
        " automatic estimation. |\n"
        "| **Exact Log-MAP** | Disabled | Enabled or Disabled | Uses full log-sum-exp "
        "instead of max-log approximation. |\n"
        "| **LLR Clip** | 16 | Above 0 | Symmetric clipping limit on output soft bits. "
        "|\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Demap ATSC 3 256-NUC at code rate 10/15 | Constellation 256-NUC, Noise Factor "
        "0.5 | Equalized 8,100-cell blocks | Batched 64,800-bit soft LLRs |\n"
        "| Demap ATSC 3 L1 signaling | Constellation ATSC 3 QPSK | Equalized L1 cells of "
        "a QPSK L1 FEC mode | Two soft bits per cell |\n"
        "| Demap DAB symbols | Constellation DAB QPSK | Differentially demodulated, "
        "deinterleaved 1,536-carrier rows | 3,072 soft bits per row, first bits "
        "leading |\n"
        "| High-accuracy low-SNR demapping | Exact Log-MAP Enabled, Constellation QPSK or "
        "16-QAM | Equalized cells of that constellation | Exact log-sum-exp LLRs |\n"
        "| Fixed-SNR demapping | Noise Variance set to known channel noise | Equalized "
        "QAM cells | Consistently scaled soft LLRs |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| Downstream LDPC fails to converge | Wrong **Constellation** or unnormalized "
        "symbol scale | Match **Constellation** to the transmitter and ensure symbols "
        "are unit-power equalized. |\n"
        "| Output soft bits saturate at the clip limit | **Noise Variance** is too "
        "small for the channel SNR | Set **Noise Variance** to 0 for automatic "
        "estimation, or raise it to the channel noise. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "For each symbol and bit position, the demapper compares squared distances to "
        "the nearest zero-bit and one-bit constellation points, scaled by noise "
        "variance.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- Modern parity-check codes decode in **LDPC Decoder**.\n"
        "- **Viterbi Decoder** decodes convolutional soft bits."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_SOFT_DEMAPPER_BLOCK_HH
