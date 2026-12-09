#ifndef JETSTREAM_DOMAINS_DSP_RS_DECODER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_RS_DECODER_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct RsDecoder : public Block::Config {
    U64 parityBytes = 20;
    U64 fieldPolynomial = 285;

    JST_BLOCK_TYPE(rs_decoder);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_PARAMS(parityBytes, fieldPolynomial);
    JST_BLOCK_DESCRIPTION(
        "Reed-Solomon Decoder",
        "Corrects Reed-Solomon codewords.",
        "# Reed-Solomon Decoder\n"
        "\n"
        "Corrects byte errors in Reed-Solomon codewords and strips their parity bytes. "
        "It usually follows a byte deinterleaver and feeds a derandomizer or a "
        "transport deframer.\n"
        "\n"
        "- **Valid flags mark decoded rows.** **Valid** is 1 for a row that decodes, "
        "and usually 0 when it has too many errors.\n"
        "- **The input sets the codeword length.** Shortened codes such as RS(207,187) "
        "need no extra setting.\n"
        "- **Rows past the packet count stay invalid.** The `packetCount` attribute "
        "limits which rows decode.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Codewords** (in) | U8 | Contiguous codeword bytes on the last axis, at most "
        "255, one codeword per row. |\n"
        "| **Payload** (out) | U8 | The same rows without the parity bytes, with "
        "attributes kept. |\n"
        "| **Valid** (out) | U8 | One flag per row. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Parity Bytes** | 20 | Even, from 2 to below the codeword length | Parity "
        "bytes per codeword. Corrects up to half as many byte errors. |\n"
        "| **Field Polynomial** | 285 | A primitive polynomial from 256 to 511 | Byte "
        "field of the code. Both ATSC 1.0 and DAB+ use 285. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Correct ATSC 1.0 packets | Defaults | 312 rows of 207 bytes | 312 rows of "
        "187 bytes |\n"
        "| Correct DAB+ superframe rows | Parity Bytes 10 | 120-byte rows | 110-byte "
        "rows |\n"
        "| Correct a short code | Parity Bytes 4 | 32-byte rows | 28-byte rows |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| **Valid** is 0 for every row | The settings do not match the code, or too "
        "many errors | Match **Parity Bytes** and **Field Polynomial** to the standard,"
        " then check the inner decoder. |\n"
        "| The block reports that the codeword length is above 255 | Rows longer than "
        "one codeword of the byte field | Reshape the input into rows of the codeword "
        "length. |\n"
        "| The block reports that the field polynomial is not primitive | The "
        "polynomial does not generate the field | Use 285 or another primitive "
        "polynomial. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each row is checked through its syndromes. A row with errors is corrected with"
        " the Berlekamp-Massey, Chien and Forney algorithms. The generator roots start "
        "at the field element to the power zero.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **Deinterleaver** gives ATSC 1.0 rows in ATSC 1 Byte mode.\n"
        "- The **ATSC 1.0 Receiver** runs it inside.\n"
        "- The binary ATSC 3.0 outer code goes to the **BCH Decoder**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_RS_DECODER_BLOCK_HH
