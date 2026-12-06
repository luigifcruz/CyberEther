#include "module_impl.hh"

#include <algorithm>
#include <any>
#include <optional>

#include <jetstream/memory/attributes.hh>

namespace Jetstream::Modules {

Result Atsc1TrellisDecoderImpl::validate() {
    if (!inputs().contains("segments")) {
        return Result::SUCCESS;
    }

    const Tensor& segmentsTensor = inputs().at("segments").tensor;
    if (!segmentsTensor.validShape() || segmentsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (segmentsTensor.rank() != 2) {
        JST_ERROR("[MODULE_ATSC1_TRELLIS_DECODER] Input 'segments' must have rank 2 ({}).", segmentsTensor.rank());
        return Result::ERROR;
    }

    if (segmentsTensor.shape(1) != kSegmentSymbols) {
        JST_ERROR("[MODULE_ATSC1_TRELLIS_DECODER] Input 'segments' rows must hold {} symbols ({}).",
                  kSegmentSymbols, segmentsTensor.shape(1));
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result Atsc1TrellisDecoderImpl::define() {
    JST_CHECK(defineInterfaceInput("segments"));
    JST_CHECK(defineInterfaceOutput("codewords"));

    return Result::SUCCESS;
}

Result Atsc1TrellisDecoderImpl::create() {
    segments = inputs().at("segments").tensor;
    inputRows = segments.shape(0);

    JST_CHECK(codewords.create(device(), DataType::U8, {inputRows + kGroupSegments, kCodewordBytes}));
    JST_CHECK(codewords.propagateAttributes(segments));
    JST_CHECK(codewords.removeAttribute("segmentCount"));
    JST_CHECK(codewords.removeAttribute("firstFieldSegment"));

    packetState = std::make_shared<Atsc1PacketState>();
    JST_CHECK(codewords.setDerivedAttribute("packetCount", [state = packetState]() -> std::any {
        return state->packetCount.load(std::memory_order_relaxed);
    }));
    JST_CHECK(codewords.setDerivedAttribute("firstFieldPacket", [state = packetState]() -> std::any {
        return state->firstFieldPacket.load(std::memory_order_relaxed);
    }));
    outputs()["codewords"].produced(name(), "codewords", codewords);

    return Result::SUCCESS;
}

Result Atsc1TrellisDecoderImpl::readSegmentAttributes(U64& segmentCount, I64& firstFieldSegment) const {
    std::optional<U64> count;
    JST_CHECK(ReadAttribute(segments, "segmentCount", count));
    segmentCount = std::min(count.value_or(inputRows), inputRows);

    std::any first;
    JST_CHECK(ReadAttribute(segments, "firstFieldSegment", first));
    firstFieldSegment = -1;
    if (first.has_value()) {
        if (first.type() != typeid(I64)) {
            return AttributeTypeError("firstFieldSegment", "I64", first);
        }
        firstFieldSegment = std::any_cast<I64>(first);
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
