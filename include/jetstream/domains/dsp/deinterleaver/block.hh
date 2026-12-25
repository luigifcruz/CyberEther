#ifndef JETSTREAM_DOMAINS_DSP_DEINTERLEAVER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_DEINTERLEAVER_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Deinterleaver : public Block::Config {
    std::string mode = "dab_mode1_freq";
    U64 blockLength = 8100;

    JST_BLOCK_TYPE(deinterleaver);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(S);
    JST_BLOCK_PARAMS(mode, blockLength);
    JST_BLOCK_DESCRIPTION(
        "Deinterleaver",
        "Undoes interleaving on symbols or soft bits.",
        "# Deinterleaver\n"
        "\n"
        "Puts interleaved symbols or bytes back in transmission order, one row at a "
        "time. It sits between a demodulator or decoder and the next decoding stage.\n"
        "\n"
        "- **Table modes reorder each row.** The DAB, ATSC 3 frequency, ATSC 3 bits and"
        " Passthrough modes apply one index map to every row.\n"
        "- **DVB-S2 bit modes** reorder complete normal or short FECFRAME soft bits. "
        "Use the 8PSK 3/5 mode for its reversed column order, and Passthrough for QPSK.\n"
        "\n"
        "- **Three modes keep memory.** The byte mode releases packets 52 rows late, "
        "and both time modes release rows across frames.\n"
        "- **Attributes pass through.** In those modes `packetCount` counts the valid "
        "rows, plus `firstFieldPacket` in the byte mode.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Buffer** (in) | F32, CF32 or U8 | One or two dimensions in table modes, "
        "rows of 207 bytes in ATSC 1 Byte mode, a cell list with `cellCount` in ATSC 3 "
        "Time mode, rows of 55,296 soft bits in DAB Time mode. |\n"
        "| **Buffer** (out) | F32, CF32 or U8 | Same shape and type, with attributes "
        "kept. In ATSC 3 Time mode, rows of **Block Length** cells. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Mode** | DAB Mode I Freq | ATSC 1 Byte, ATSC 3 Bits 64K, ATSC 3 "
        "Frequency 32K, ATSC 3 Time, DAB Mode I Freq, DAB Time, Passthrough | "
        "Selects the interleaver to undo. On CUDA and Vulkan, ATSC 1 Byte and DAB Time "
        "are not available. |\n"
        "| **Block Length** | 8,100 | 1 or more | Shown in ATSC 3 Time mode. Cells per "
        "FEC block. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Deinterleave DAB Mode I carriers | Mode DAB Mode I Freq | Batched "
        "1,536-carrier symbols | Logical-order symbols |\n"
        "| Deinterleave an ATSC 3 preamble | Mode ATSC 3 Frequency 32K | Rows of 23,756"
        " equalized cells | Cells in L1 order |\n"
        "| Collect ATSC 3 FEC blocks | Mode ATSC 3 Time | Pipe cells with their "
        "interleaver attributes | About 161 blocks of 8,100 cells per US frame |\n"
        "| Restore ATSC 3 codeword order | Mode ATSC 3 Bits 64K 10/15 256-QAM | Rows of"
        " 64,800 soft bits from Soft Demapper | Soft bits in LDPC codeword order |\n"
        "| Deinterleave ATSC 1 packets | Mode ATSC 1 Byte | 207-byte rows from an ATSC "
        "1.0 trellis decoder | Reed-Solomon codewords in order |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| Block rejects row length | Rows are not 1,536 for DAB, 55,296 for DAB Time, "
        "207 for ATSC 1 Byte or 64,800 for ATSC 3 bits, or exceed 32,768 for ATSC 3 "
        "frequency | Match **Mode** to the upstream block. |\n"
        "| No ATSC 1 rows come out at first | The first 52 rows fill the byte delay "
        "lines | Wait for 52 rows. |\n"
        "| No ATSC 3 blocks come out at first | The time interleaver delays cells by up"
        " to a million cells | Wait about a frame. |\n"
        "| No DAB rows come out at first | The time interleaver spreads each bit over "
        "sixteen CIFs | Wait four frames. |\n"
        "| Payload cells after the preamble stay scrambled | The frequency map is the one "
        "for a frame's first symbol | Use **ATSC 3 Frequency 32K** on the preamble only. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Table modes gather each element from a precomputed source index, and the byte "
        "mode sends bytes through fifty-two delay lines in turn. The ATSC time mode "
        "moves each cell back by its row delay and releases a block once all its cells "
        "arrived. The DAB time mode takes each bit from one of the last sixteen CIFs.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- Symbols for DAB come from **OFDM Sync**.\n"
        "- The **ATSC 1.0 Receiver** runs ATSC 1 Byte mode inside."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_DEINTERLEAVER_BLOCK_HH
