#ifndef JETSTREAM_DOMAINS_DSP_BCH_DECODER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_BCH_DECODER_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct BchDecoder : public Block::Config {
    std::string profile = "atsc3_64k";
    bool descramble = true;

    JST_BLOCK_TYPE(bch_decoder);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_PARAMS(profile, descramble);
    JST_BLOCK_DESCRIPTION(
        "BCH Decoder",
        "Corrects BCH codewords.",
        "# BCH Decoder\n"
        "\n"
        "Corrects up to eight, ten, or twelve bit errors per ATSC 3.0 or DVB-S2 codeword and strips its "
        "check bytes. It sits between an LDPC Decoder and the baseband or signaling "
        "parser.\n"
        "\n"
        "- **Valid flags mark decoded rows.** **Valid** is 1 for a row that decodes, "
        "and usually 0 when it exceeds the profile's correction limit.\n"
        "- **Signaling rows are shortened.** A `signalingBits` attribute limits the "
        "codeword to the signaling bits plus the check bytes.\n"
        "- **Rows past the packet count stay invalid.** The `packetCount` attribute "
        "limits which rows decode.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Bits** (in) | U8 | Contiguous packed codeword bytes on the last axis, one "
        "codeword per row. |\n"
        "| **Payload** (out) | U8 | The same rows without the check bytes, with "
        "attributes kept. |\n"
        "| **Valid** (out) | U8 | One flag per row. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Profile** | ATSC 3.0 64K | ATSC 3.0 16K or 64K, DVB-S2 Short or Normal | "
        "DVB-S2 normal codes use 16, 20, or 24 check bytes. The DVB-S2 short code uses 21. |\n"
        "| **Descramble** | Enabled | Enabled or Disabled | Removes the selected profile's "
        "baseband scrambling from the payload. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Decode a 64K 10/15 frame | Defaults | 160 codewords of 5,400 bytes | 160 "
        "payloads of 5,376 bytes |\n"
        "| Decode L1-Detail | Profile ATSC 3.0 16K | 405-byte codewords with "
        "`signalingBits` | 384-byte payloads, zero past the signaling bits |\n"
        "| Decode clear test codewords | Descramble Disabled | 5,400-byte codewords | "
        "5,376-byte payloads as sent |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| **Valid** is 0 for every row | Residual LDPC errors above twelve bits, or "
        "the wrong **Profile** | Check the upstream **Failed Checks** and match "
        "**Profile** to the frame length. |\n"
        "| Payload looks random while **Valid** is 1 | **Descramble** does not match "
        "the transmitter | Toggle **Descramble**. |\n"
        "| The block reports that the codeword is too long | Rows longer than one "
        "codeword of the field | Feed one codeword per row from the LDPC Decoder. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each row is divided by the generator polynomial a byte at a time, and a zero "
        "remainder passes. Other rows get syndromes from the remainder, an error "
        "locator from Berlekamp-Massey, and a Chien search that flips the bits it "
        "finds.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- The codewords come from the **LDPC Decoder**.\n"
        "- Byte-wise outer codes go to the **Reed-Solomon Decoder**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_BCH_DECODER_BLOCK_HH
