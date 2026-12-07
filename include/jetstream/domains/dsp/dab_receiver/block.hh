#ifndef JETSTREAM_DOMAINS_DSP_DAB_RECEIVER_BLOCK_HH
#define JETSTREAM_DOMAINS_DSP_DAB_RECEIVER_BLOCK_HH

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct DabReceiver : public Block::Config {
    JST_BLOCK_TYPE(dab_receiver);
    JST_BLOCK_DOMAIN("DSP");
    JST_BLOCK_NODE_SIZE(L);
    JST_BLOCK_PARAMS();
    JST_BLOCK_DESCRIPTION(
        "DAB Receiver",
        "Decodes a DAB ensemble and its services.",
        "# DAB Receiver\n"
        "\n"
        "Turns the complex baseband of one DAB Mode I ensemble into its main service "
        "channel bits and its service list. It finds each frame, demodulates the "
        "carriers and reads the fast information channel.\n"
        "\n"
        "- **The input must be 2.048 MS/s.** Mode I timing is fixed, so resample other "
        "rates first.\n"
        "- **The service list rides on the output.** The `ensemble` attribute names "
        "every unscrambled audio service and how it is protected.\n"
        "- **One receiver feeds many services.** Each service chain can follow its own "
        "service from the same output.\n"
        "- **Feed it from the CPU.** The frame search runs on the CPU on every device.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Signal** (in) | CF32 | One-dimensional, contiguous complex baseband at "
        "2.048 MS/s. |\n"
        "| **Multiplex** (out) | F32 | Two dimensions, `[72, 3072]`, the soft bits of "
        "the four CIFs of a frame, with the `ensemble` attribute. |\n"
        "| **Constellation** (out) | CF32 | Two dimensions, `[3, 1536]`, the carrier "
        "phase changes of the first three main service channel symbols. |\n"
        "\n"
        "## Readouts\n"
        "\n"
        "| Readout | Shows |\n"
        "|---|---|\n"
        "| **Lock** | Locked once a frame is found, Searching after three phase "
        "references in a row are missed. |\n"
        "| **Carrier Offset** | Frequency error of the tuner against the ensemble. |\n"
        "| **Ensemble** | Name of the ensemble, or N/A before it arrives. |\n"
        "| **Services** | Audio services with their label, audio type, rate and "
        "protection. Labels show plain ASCII characters only. |\n"
        "| **Valid FIBs** | Share of information blocks that passed their check. |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block errors on its sample rate, or **Lock** stays at Searching | The "
        "input is not 2.048 MS/s, or the signal is weak | Resample to 2.048 MS/s and "
        "check the tuning. |\n"
        "| **Ensemble** stays at N/A while locked | The ensemble label has not arrived, "
        "or no information block passes its check | Wait a few seconds, then improve "
        "the antenna or the gain. |\n"
        "| **Valid FIBs** is low | The signal is weak or fading | Improve the antenna "
        "or the gain. |\n"
        "| **Lock** holds but frames go missing | Input buffers hold more than 196,608 "
        "samples | Feed smaller buffers. |\n"
        "| **Services** keeps old entries after a lineup change | The receiver does not "
        "follow reconfigurations | Recreate the block. |\n"
        "\n"
        "## Under the Hood\n"
        "\n"
        "Each frame is cut at its null symbol and split into symbols, which are "
        "transformed and compared carrier by carrier with the symbol before. The three "
        "symbols after the phase reference carry the information channel, decoded into "
        "the service list, and the rest carry the services.\n"
        "\n"
        "## See Also\n"
        "\n"
        "- Services are decoded by **DAB Channel**.\n"
        "- Its inner code also works alone in the **Viterbi Decoder**."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_DSP_DAB_RECEIVER_BLOCK_HH
