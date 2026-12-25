#ifndef JETSTREAM_DOMAINS_DSP_LDPC_DECODER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_LDPC_DECODER_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct LdpcDecoder : public Block::Config {
    std::string profile = "atsc3_64k_10_15";
    U64 maxIterations = 20;
    F32 scaleFactor = 0.8f;
    U64 signalingMode = 1;

    JST_BLOCK_TYPE(ldpc_decoder);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(M);
    JST_BLOCK_PARAMS(profile, maxIterations, scaleFactor, signalingMode);
    JST_BLOCK_DESCRIPTION(
        "LDPC Decoder",
        "Decodes LDPC codewords from soft bits.",
        "# LDPC Decoder\n"
        "\n"
        "Decodes low-density parity-check codewords from soft bit log-likelihood ratios"
        " with normalized min-sum message passing, then packs the information bits into"
        " bytes. It sits between a Soft Demapper or Deinterleaver and a BCH Decoder.\n"
        "\n"
        "- **Code profiles take codeword order.** Undo any bit interleaving upstream "
        "before decoding.\n"
        "- **Signaling profiles undo the framing.** They take soft bits as sent and "
        "return the BCH-coded signaling bits.\n"
        "- **Detail size rides with the frame.** Its LLRs carry a `signalingBits` "
        "attribute with the signaling length.\n"
        "- **Rows decode in parallel.** Two-dimensional input decodes every row "
        "together.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **LLRs** (in) | F32 | Contiguous soft bits. The last axis is the codeword "
        "length, or the sent L1 bits for the L1 profiles. |\n"
        "| **Bits** (out) | U8 | Packed bytes per row, most significant bit first, with"
        " attributes kept. Signaling profiles fill the row from the start. |\n"
        "| **Failed Checks** (out) | U32 | Unsatisfied parity checks per row, zero for "
        "a valid codeword. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Profile** | ATSC 3 64K 10/15 | ATSC 3 16K 3/15, 64K 2/15 to 11/15, "
        "L1-Basic and L1-Detail | Selects the code and how the input is framed. |\n"
        "| **Max Iterations** | 20 | 1 to 500 | Upper bound on message-passing "
        "iterations. |\n"
        "| **Scale Factor** | 0.8 | Above 0 to 1 | Normalization weight applied to "
        "check messages. |\n"
        "| **Signaling Mode** | 1 | 1 to 7 | Shown with the L1 profiles. Protection "
        "mode the station signals. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Decode an ATSC 3 64K 10/15 PLP | Profile ATSC 3 64K 10/15 | Deinterleaved "
        "64,800-bit LLRs | 5,400-byte codewords |\n"
        "| Decode US L1-Basic | Profile ATSC 3 L1-Basic | 7,640 soft bits from 3,820 "
        "QPSK cells | 46-byte BCH codeword |\n"
        "| Decode US L1-Detail | Profile ATSC 3 L1-Detail | Soft bits with a "
        "`signalingBits` attribute | 315-byte rows |\n"
        "| Lower latency on strong signals | Max Iterations 8 | Soft LLRs | Faster "
        "decode with fewer corrections |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| Block rejects the input | Last axis of **LLRs** does not match the profile |"
        " Match **Profile** and **Signaling Mode** to the upstream length. |\n"
        "| **Failed Checks** stays above zero | Inverted LLR signs, interleaved input, "
        "or too few iterations | Make positive LLRs mean bit 0, deinterleave upstream, "
        "or raise **Max Iterations**. |\n"
        "| Detail profile reports 12,960 or 9,720 failed checks | The `signalingBits` "
        "attribute is missing or out of range | Feed the LLRs from the block that "
        "parses L1-Basic. |\n"
        "| Signaling mode 7 keeps **Failed Checks** above zero | Most parity bits are "
        "not sent, so repair spreads slowly | Raise **Max Iterations** to 400. Short "
        "L1-Detail messages can decode with checks still failing. |\n"
        "| Failed checks stay on CUDA or Vulkan but not on CPU | The GPU decoder keeps "
        "check messages in 8 bits, which cap near 31, so stronger LLRs cannot be "
        "overturned | Clip LLRs to 16 upstream, as **Soft Demapper** does by default. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each iteration updates every check message from the two smallest incoming "
        "magnitudes and their combined sign, then sums the messages into each bit. "
        "Signaling profiles first place each sent bit back in the short codeword, add "
        "repeated copies and mark padded bits as known zeros.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **Soft Demapper** produces the input soft bits.\n"
        "- The decoded codewords go to the **BCH Decoder**.\n"
        "- **Viterbi Decoder** decodes convolutional codes."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_LDPC_DECODER_BLOCK_HH
