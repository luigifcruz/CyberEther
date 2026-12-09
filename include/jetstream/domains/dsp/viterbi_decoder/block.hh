#ifndef JETSTREAM_DOMAINS_DSP_VITERBI_DECODER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_VITERBI_DECODER_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct ViterbiDecoder : public Block::Config {
    std::string mode = "dab_r1_4";
    std::string puncturing = "none";
    bool tailBiting = false;
    bool packBits = true;

    JST_BLOCK_TYPE(viterbi_decoder);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(mode, puncturing, tailBiting, packBits);
    JST_BLOCK_DESCRIPTION(
        "Viterbi Decoder",
        "Decodes convolutional codes from soft bits.",
        "# Viterbi Decoder\n"
        "\n"
        "Performs soft-decision maximum-likelihood decoding of constraint-length-7 "
        "convolutional codes with support for punctured erasures and tail-biting "
        "frames. It sits between a soft demapper or depuncturer and an outer decoder or"
        " framing block.\n"
        "\n"
        "- **Punctured bits enter as zero.** Pass 0 for punctured positions, or let "
        "**Puncturing** insert them.\n"
        "- **Rows decode on their own.** A two-dimensional input decodes each row as a "
        "separate codeword.\n"
        "- **The service profile rides on the input.** With DAB MSC, `puncturingBlocks`"
        " and `puncturingVectors` set the pattern each frame.\n"
        "- **Tail-biting uses wrap-around passes.** Enable **Tail Biting** for cellular"
        " and radio control channels without flush tail bits.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **LLRs** (in) | F32 | One or two contiguous dimensions, each row a codeword. Rows are "
        "2,304 soft bits with DAB FIC puncturing. With DAB MSC, the input needs two "
        "dimensions and each row starts with a service's bits. |\n"
        "| **Bits** (out) | U8 | One row per input row, of decoded bytes with **Pack "
        "Bits**, or one byte per bit, with attributes kept. The service pattern gives "
        "rows of up to 9,216 bits, counted by `bitCount`. Only the first `packetCount` "
        "rows decode, and the rest stay zero. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Mode** | DAB Rate 1/4 | DAB Rate 1/4, Rate 1/2, Rate 1/3 | Selects the "
        "mother code rate and generator polynomials. |\n"
        "| **Puncturing** | None | None, DAB FIC, DAB MSC | Expands sent bits back to "
        "the mother code. The service pattern comes from the input attributes. Both DAB"
        " patterns need DAB Rate 1/4 without **Tail Biting**. |\n"
        "| **Tail Biting** | Disabled | Enabled or Disabled | Switches between "
        "zero-terminated and circular wrap-around trellis decoding. |\n"
        "| **Pack Bits** | Enabled | Enabled or Disabled | Packs decoded bits MSB-first"
        " into bytes. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Decode DAB FIC block | Mode DAB Rate 1/4, Tail Biting Disabled, Pack Bits "
        "Enabled | Depunctured 3,096-element soft bits | Decoded 96-byte FIC block |\n"
        "| Decode a frame of DAB FIC blocks | Mode DAB Rate 1/4, Puncturing DAB FIC | "
        "Four rows of 2,304 soft bits | Four rows of 96 bytes |\n"
        "| Decode a DAB service | Mode DAB Rate 1/4, Puncturing DAB MSC | Four CIF rows"
        " of a DAB service | Four logical frames of up to 1,152 bytes |\n"
        "| Decode tail-biting control channel | Mode Rate 1/3, Tail Biting Enabled | "
        "Soft LLRs divisible by 3 | Decoded control bits |\n"
        "| Output unpacked bits for inspection | Pack Bits Disabled | Soft LLRs | One "
        "U8 byte per decoded bit |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| Block rejects input length | Input length is not divisible by the mother "
        "code rate | Depuncture and pad erased positions with 0 before decoding. |\n"
        "| Decoded bytes fail CRC | Inverted LLR sign or mismatched **Mode** / **Tail "
        "Biting** | Verify positive LLRs represent bit 0 and match **Mode** to the "
        "encoder polynomials. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "The decoder advances path metrics across all trellis states with periodic "
        "normalization and traces back the surviving sequence from the terminal or best"
        " wrap-around state.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **Soft Demapper** produces soft log-likelihood ratios from symbols.\n"
        "- The **Reed-Solomon Decoder** corrects bytes after inner decoding."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_VITERBI_DECODER_BLOCK_HH
