#ifndef JETSTREAM_DOMAINS_CORE_SELECTOR_BLOCK_HH
#define JETSTREAM_DOMAINS_CORE_SELECTOR_BLOCK_HH

#include <string>

#include "jetstream/block.hh"

namespace Jetstream::Blocks {

struct Selector : public Block::Config {
    std::string mode = "input";
    U64 inputCount = 2;
    U64 axis = 0;
    U64 channel = 0;
    bool contiguous = false;

    JST_BLOCK_TYPE(selector);
    JST_BLOCK_DOMAIN("Core");
    JST_BLOCK_PARAMS(mode, inputCount, axis, channel, contiguous);
    JST_BLOCK_DESCRIPTION(
        "Selector",
        "Selects one input or one channel of an axis.",
        "# Selector\n"
        "\n"
        "Passes one of several inputs, or one slice of a single input, to the output. "
        "It usually sits after parallel chains or a multi-channel radio, to pick which "
        "stream reaches the next block.\n"
        "\n"
        "- **The output is a view.** Nothing is copied unless Contiguous is on.\n"
        "- **Every port must be connected.** Only the selected input feeds the output, "
        "so the others are not kept in step with it.\n"
        "- **Axis mode removes the picked axis.** Later axes shift down by one, and the"
        " role of the picked axis is dropped.\n"
        "- **Attributes follow the selection.** The output carries the attributes of the"
        " selected input or slice.\n"
        "\n"
        "## Ports\n"
        "\n"
        "| Port | Type | Shape |\n"
        "|---|---|---|\n"
        "| **Input 0** (in) | Any type | Any shape. Strided input is accepted. Input "
        "Count adds Input 1 and up. |\n"
        "| **Input 1** (in) | Any type | Any shape. Inputs do not need to match. |\n"
        "| **Input** (in) | Any type | Any shape with at least two axes. Replaces the "
        "numbered ports in Axis mode. |\n"
        "| **Output** (out) | Same as the selection | Input mode keeps the selected "
        "input shape. Axis mode drops Axis. |\n"
        "\n"
        "## Settings\n"
        "\n"
        "| Setting | Default | Range | Effect |\n"
        "|---|---|---|---|\n"
        "| **Mode** | Input | Input, Axis | Input picks one port. Axis picks one slice "
        "of a single input. |\n"
        "| **Input Count** | 2 | 2 to 16 | Number of input ports. Input only. |\n"
        "| **Axis** | 0 | Below the input rank | Axis to pick a slice from. Axis only. "
        "|\n"
        "| **Channel** | 0 | Below Input Count, or below the size of Axis | Port or "
        "slice passed to the output. |\n"
        "| **Contiguous** | Off | On, Off | Copies the selection into a new contiguous "
        "buffer every cycle. |\n"
        "\n"
        "## Recipes\n"
        "\n"
        "| Goal | Settings | Input | Output |\n"
        "|---|---|---|---|\n"
        "| Pick the second of two receivers | Channel 1 | Two buffers of 8,192 complex "
        "samples | 8,192 complex samples from Input 1 |\n"
        "| Pick one radio channel | Axis mode, Channel 2 | 4 channels x 8,192 samples |"
        " 8,192 samples of channel 2 |\n"
        "| Pick one sample index of each batch | Axis mode, Axis 1, Channel 0 | 8 "
        "batches x 1,024 samples | 8 values |\n"
        "\n"
        "## Troubleshooting\n"
        "\n"
        "| Symptom | Cause | Fix |\n"
        "|---|---|---|\n"
        "| The block reports that axis mode needs at least 2 axes | The input is a single"
        " vector | Use Input mode, or feed a tensor with a channel or batch axis. |\n"
        "| A block downstream reports that it expects a contiguous tensor | Axis mode "
        "picks a strided slice | Turn on Contiguous. |\n"
        "| The block reports that Channel must be below a limit | Channel is at or above "
        "Input Count, or the size of Axis | Pick a value from the Channel list. |\n"
        "| The block reports that a port must be disconnected first | A port is still "
        "connected while lowering Input Count or changing Mode | Disconnect it, then "
        "change the setting. |\n"
        "| The block stays incomplete | A numbered port is not connected | Connect "
        "every port, or lower Input Count. |\n"
        "\n"
        "## See Also\n"
        "\n"
        "- **Slice** keeps any range of indices as a view.\n"
        "- **Comparator** checks that several inputs agree."
    );
};

}  // namespace Jetstream::Blocks

#endif  // JETSTREAM_DOMAINS_CORE_SELECTOR_BLOCK_HH
