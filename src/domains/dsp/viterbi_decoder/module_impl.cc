#include "module_impl.hh"

#include <algorithm>
#include <any>

namespace Jetstream::Modules {

namespace {

constexpr U64 kDabBlockBits = 128;
constexpr U64 kDabVectorBits = 32;
constexpr U64 kDabMotherRate = 4;
constexpr U64 kDabFicPi16Blocks = 21;
constexpr U64 kDabFicPi15Blocks = 3;
constexpr U64 kDabFicPi16 = 16;
constexpr U64 kDabFicPi15 = 15;

constexpr std::array<std::array<U8, kDabVectorBits>, 24> kDabVectors = {{
    {{1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}},
    {{1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}},
    {{1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}},
    {{1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0}},
    {{1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0}},
    {{1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0}},
    {{1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0}},
    {{1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0}},
    {{1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0}},
    {{1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0}},
    {{1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0}},
    {{1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0}},
    {{1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0}},
    {{1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0}},
    {{1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0}},
    {{1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0}},
    {{1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0}},
    {{1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0}},
    {{1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0}},
    {{1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0}},
    {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0}},
    {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0}},
    {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0}},
    {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}},
}};

constexpr std::array<U8, 24> kDabTail = {
    1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0,
};

bool ParseMode(const std::string& mode, U32& rate, std::array<U8, 4>& polynomials) {
    if (mode == "dab_r1_4") {
        rate = 4;
        polynomials = {0133, 0171, 0145, 0133};
        return true;
    }
    if (mode == "r1_2") {
        rate = 2;
        polynomials = {0171, 0133, 0, 0};
        return true;
    }
    if (mode == "r1_3") {
        rate = 3;
        polynomials = {0133, 0171, 0165, 0};
        return true;
    }
    return false;
}

}  // namespace

bool ViterbiDecoderImpl::BuildDabPattern(const std::vector<U64>& blocks,
                                         const std::vector<U64>& vectors,
                                         std::vector<U8>& keptBits) {
    keptBits.clear();
    if (blocks.empty() || blocks.size() != vectors.size()) {
        return false;
    }

    const U64 maximumBlocks = kDabMaximumInfoBits * kDabMotherRate / kDabBlockBits;
    U64 blockCount = 0;
    for (U64 part = 0; part < blocks.size(); ++part) {
        blockCount += std::min(blocks[part], maximumBlocks + 1);
        if (vectors[part] == 0 || vectors[part] > kDabVectors.size() || blockCount > maximumBlocks) {
            keptBits.clear();
            return false;
        }
        const auto& vector = kDabVectors[vectors[part] - 1];
        for (U64 repeat = 0; repeat < blocks[part] * kDabBlockBits / kDabVectorBits; ++repeat) {
            keptBits.insert(keptBits.end(), vector.begin(), vector.end());
        }
    }
    keptBits.insert(keptBits.end(), kDabTail.begin(), kDabTail.end());

    return true;
}

Result ViterbiDecoderImpl::validate() {
    validatedKeptBits.clear();

    const auto& config = *candidate();

    if (!ParseMode(config.mode, validatedRate, validatedPolynomials)) {
        JST_ERROR("[MODULE_VITERBI_DECODER] Invalid mode '{}'. Expected 'dab_r1_4', 'r1_2' or 'r1_3'.",
                  config.mode);
        return Result::ERROR;
    }

    const bool dabPuncturing = config.puncturing == "dab_fic" || config.puncturing == "dab_msc";
    if (!dabPuncturing && config.puncturing != "none") {
        JST_ERROR("[MODULE_VITERBI_DECODER] Invalid puncturing '{}'. Expected 'none', 'dab_fic' or 'dab_msc'.",
                  config.puncturing);
        return Result::ERROR;
    }

    if (dabPuncturing && config.mode != "dab_r1_4") {
        JST_ERROR("[MODULE_VITERBI_DECODER] Puncturing '{}' needs mode 'dab_r1_4' ({}).", config.puncturing, config.mode);
        return Result::ERROR;
    }

    if (dabPuncturing && config.tailBiting) {
        JST_ERROR("[MODULE_VITERBI_DECODER] Puncturing '{}' needs a terminated code.", config.puncturing);
        return Result::ERROR;
    }

    if (config.puncturing == "dab_fic") {
        BuildDabPattern({kDabFicPi16Blocks, kDabFicPi15Blocks}, {kDabFicPi16, kDabFicPi15}, validatedKeptBits);
    }

    if (!inputs().contains("llrs")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("llrs").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.rank() != 1 && inputTensor.rank() != 2) {
        JST_ERROR("[MODULE_VITERBI_DECODER] Input 'llrs' must have rank 1 or 2 ({}).", inputTensor.rank());
        return Result::ERROR;
    }

    if (config.puncturing == "dab_msc") {
        if (inputTensor.rank() != 2) {
            JST_ERROR("[MODULE_VITERBI_DECODER] Puncturing 'dab_msc' needs rows of soft bits ({}).", inputTensor.shape());
            return Result::ERROR;
        }
        return Result::SUCCESS;
    }

    const U64 candidateRowLength = inputTensor.shape(inputTensor.rank() - 1);
    U64 motherLength = candidateRowLength;
    if (!validatedKeptBits.empty()) {
        const U64 keptCount = static_cast<U64>(std::count(validatedKeptBits.begin(), validatedKeptBits.end(), 1));
        if (candidateRowLength != keptCount) {
            JST_ERROR("[MODULE_VITERBI_DECODER] Rows of {} soft bits must hold {} for puncturing '{}'.",
                      candidateRowLength, keptCount, config.puncturing);
            return Result::ERROR;
        }
        motherLength = validatedKeptBits.size();
    }

    if (motherLength % validatedRate != 0) {
        JST_ERROR("[MODULE_VITERBI_DECODER] Input length ({}) must be a multiple of the code rate ({}).",
                  motherLength, validatedRate);
        return Result::ERROR;
    }

    const U64 candidateStepCount = motherLength / validatedRate;
    if (!config.tailBiting && candidateStepCount <= kTailBits) {
        JST_ERROR("[MODULE_VITERBI_DECODER] Input has too few steps ({}) for a terminated code.",
                  candidateStepCount);
        return Result::ERROR;
    }

    if (config.tailBiting && candidateStepCount < kTailBits) {
        JST_ERROR("[MODULE_VITERBI_DECODER] Input has too few steps ({}) for a tail-biting code.",
                  candidateStepCount);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result ViterbiDecoderImpl::define() {
    JST_CHECK(defineInterfaceInput("llrs"));
    JST_CHECK(defineInterfaceOutput("bits"));

    return Result::SUCCESS;
}

Result ViterbiDecoderImpl::create() {
    input = inputs().at("llrs").tensor;
    rate = validatedRate;
    polynomials = validatedPolynomials;
    keptBits = validatedKeptBits;
    mscPuncturing = puncturing == "dab_msc";

    rowLength = input.shape(input.rank() - 1);
    rowCount = input.size() / rowLength;
    stepCount = mscPuncturing ? (kDabMaximumInfoBits + kTailBits)
                              : ((keptBits.empty() ? rowLength : keptBits.size()) / rate);
    outputBitCount = tailBiting ? stepCount : (stepCount - kTailBits);
    outputByteCount = packBits ? ((outputBitCount + 7) / 8) : outputBitCount;

    const Shape outputShape = (input.rank() == 1) ? Shape{outputByteCount} : Shape{rowCount, outputByteCount};
    JST_CHECK(output.create(device(), DataType::U8, outputShape));
    JST_CHECK(output.propagateAttributes(input));
    state = std::make_shared<ViterbiDecoderState>();
    state->bitCount.store(outputBitCount, std::memory_order_relaxed);
    JST_CHECK(output.setDerivedAttribute("bitCount", [state = state]() -> std::any {
        return state->bitCount.load(std::memory_order_relaxed);
    }));
    outputs()["bits"].produced(name(), "bits", output);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
