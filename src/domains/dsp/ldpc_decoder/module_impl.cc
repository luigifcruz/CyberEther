#include "module_impl.hh"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <jetstream/memory/attributes.hh>

namespace Jetstream::Modules {

namespace {

using CheckLists = std::vector<std::vector<U32>>;

constexpr U64 kLiftingSize = 360;
constexpr U64 kMaxIterations = 500;

const std::vector<std::vector<U32>> kAtsc364k10Of15Addresses = {
    {316, 1271, 3692, 9495, 12147, 12849, 14928, 16671, 16938, 17864, 19108, 20502, 21097, 21115},
    {2341, 2559, 2643, 2816, 2865, 5137, 5331, 7000, 7523, 8023, 10439, 10797, 13208, 15041},
    {5556, 6858, 7677, 10162, 10207, 11349, 12321, 12398, 14787, 15743, 15859, 15952, 19313, 20879},
    {349, 573, 910, 2702, 3654, 6214, 9246, 9353, 10638, 11772, 14447, 14953, 16620, 19888},
    {204, 1390, 2887, 3835, 6230, 6533, 7443, 7876, 9299, 10291, 10896, 13960, 18287, 20086},
    {541, 2429, 2838, 7144, 8523, 8637, 10490, 10585, 11074, 12074, 15762, 16812, 17900, 18548},
    {733, 1659, 3838, 5323, 5805, 7882, 9429, 10682, 13697, 16909, 18846, 19587, 19592, 20904},
    {1134, 2136, 4631, 4653, 4718, 5197, 10410, 11666, 14996, 15305, 16048, 17417, 18960, 20303},
    {734, 1001, 1283, 4959, 10016, 10176, 10973, 11578, 12051, 15550, 15915, 19022, 19430, 20121},
    {745, 4057, 5855, 9885, 10594, 10989, 13156, 13219, 13351, 13631, 13685, 14577, 17713, 20386},
    {968, 1446, 2130, 2502, 3092, 3787, 5323, 8104, 8418, 9998, 11681, 13972, 17747, 17929},
    {3020, 3857, 5275, 5786, 6319, 8608, 11943, 14062, 17144, 17752, 18001, 18453, 19311, 21414},
    {709, 747, 1038, 2181, 5320, 8292, 10584, 10859, 13964, 15009, 15277, 16953, 20675, 21509},
    {1663, 3247, 5003, 5760, 7186, 7360, 10346, 14211, 14717, 14792, 15155, 16128, 17355, 17970},
    {516, 578, 1914, 6147, 9419, 11148, 11434, 13289, 13325, 13332, 19106, 19257, 20962, 21556},
    {5009, 5632, 6531, 9430, 9886, 10621, 11765, 13969, 16178, 16413, 18110, 18249, 20616, 20759},
    {457, 2686, 3318, 4608, 5620, 5858, 6480, 7430, 9602, 12691, 14664, 18777, 20152, 20848},
    {33, 2877, 5334, 6851, 7907, 8654, 10688, 15401, 16123, 17942, 17969, 18747, 18931, 20224},
    {87, 897, 7636, 8663, 11425, 12288, 12672, 14199, 16435, 17615, 17950, 18953, 19667, 20281},
    {1042, 1832, 2545, 2719, 2947, 3672, 3700, 6249, 6398, 6833, 11114, 14283, 17694, 20477},
    {326, 488, 2662, 2880, 3009, 5357, 6587, 8882, 11604, 14374, 18781, 19051, 19057, 20508},
    {854, 1294, 2436, 2852, 4903, 6466, 7761, 9072, 9564, 10321, 13638, 15658, 16946, 19119},
    {194, 899, 1711, 2408, 2786, 5391, 7108, 8079, 8716, 11453, 17303, 19484, 20989, 21389},
    {1631, 3121, 3994, 5005, 7810, 8850, 10315, 10589, 13407, 17162, 18624, 18758, 19311, 20301},
    {736, 2424, 4792, 5600, 6370, 10061, 16053, 16775, 18600},
    {1254, 8163, 8876, 9157, 12141, 14587, 16545, 17175, 18191},
    {388, 6641, 8974, 10607, 10716, 14477, 16825, 17191, 18400},
    {5578, 6082, 6824, 7360, 7745, 8655, 11402, 11665, 12428},
    {3603, 8729, 13463, 14698, 15210, 19112, 19550, 20727, 21052},
    {48, 1732, 3805, 5158, 15442, 16909, 19854, 21071, 21579},
    {11707, 14014, 21531}, {1542, 4133, 4925}, {10083, 13505, 21198},
    {14300, 15765, 16752}, {778, 1237, 11215}, {1325, 3199, 14534},
    {2007, 14510, 20599}, {1996, 5881, 16429}, {5111, 15018, 15980},
    {4989, 10681, 12810}, {3763, 10715, 16515}, {2259, 10080, 15642},
    {9032, 11319, 21305}, {3915, 15213, 20884}, {11150, 15022, 20201},
    {1147, 6749, 19625}, {12139, 12939, 18870}, {3840, 4634, 10244},
    {1018, 10231, 17720}, {2708, 13056, 13393}, {5781, 11588, 18888},
    {1345, 2036, 5252}, {5908, 8143, 15141}, {1804, 13693, 18640},
    {10433, 13965, 16950}, {9568, 10122, 15945}, {547, 6722, 14015},
    {321, 12844, 14095}, {2632, 10513, 14936}, {6369, 11995, 20321},
    {9920, 19136, 21529}, {1990, 2726, 10183}, {5763, 12118, 15467},
    {503, 10006, 19564}, {9839, 11942, 19472}, {11205, 13552, 15389},
    {8841, 13797, 19697}, {124, 6053, 18224}, {6477, 14406, 21146},
    {1224, 8027, 16011}, {3046, 4422, 17717}, {739, 12308, 17760},
    {4014, 4130, 7835}, {2266, 5652, 11981}, {2711, 7970, 18317},
    {2196, 15229, 17217}, {8636, 13302, 16764}, {5612, 15010, 16657},
    {615, 1249, 4639}, {3821, 12073, 18506}, {1066, 16522, 21536},
    {11307, 18363, 19740}, {3240, 8560, 10391}, {3124, 11424, 20779},
    {1604, 8861, 17394}, {2083, 7400, 8093}, {3218, 7454, 9155},
    {9855, 15998, 20533}, {316, 2850, 20652}, {5583, 9768, 10333},
    {7147, 7713, 18339}, {12607, 17428, 21418}, {14216, 16954, 18164},
    {8477, 15970, 18488}, {1632, 8032, 9751}, {4573, 9080, 13507},
    {11747, 12441, 13876}, {1183, 15605, 16675}, {4408, 10264, 17109},
    {5495, 7882, 12150}, {1010, 3763, 5065}, {9828, 18054, 21599},
    {6342, 7353, 15358}, {6362, 9462, 19999}, {7184, 13693, 17622},
    {4343, 4654, 10995}, {7099, 8466, 18520}, {11505, 14395, 15138},
    {6779, 16691, 18726}, {7146, 12644, 20196}, {5865, 16728, 19634},
    {4657, 8714, 21246}, {4580, 5279, 18750}, {3767, 6620, 18905},
    {9209, 13093, 17575}, {12486, 15875, 19791}, {8046, 14636, 17491},
    {2120, 4643, 13206}, {6186, 9675, 12601}, {784, 5770, 21585},
};

const std::vector<std::vector<U32>> kAtsc316k3Of15Addresses = {
    {8, 372, 841, 4522, 5253, 7430, 8542, 9822, 10550, 11896, 11988},
    {80, 255, 667, 1511, 3549, 5239, 5422, 5497, 7157, 7854, 11267},
    {257, 406, 792, 2916, 3072, 3214, 3638, 4090, 8175, 8892, 9003},
    {80, 150, 346, 1883, 6838, 7818, 9482, 10366, 10514, 11468, 12341},
    {32, 100, 978, 3493, 6751, 7787, 8496, 10170, 10318, 10451, 12561},
    {504, 803, 856, 2048, 6775, 7631, 8110, 8221, 8371, 9443, 10990},
    {152, 283, 696, 1164, 4514, 4649, 7260, 7370, 11925, 11986, 12092},
    {127, 1034, 1044, 1842, 3184, 3397, 5931, 7577, 11898, 12339, 12689},
    {107, 513, 979, 3934, 4374, 4658, 7286, 7809, 8830, 10804, 10893},
    {2045, 2499, 7197, 8887, 9420, 9922, 10132, 10540, 10816, 11876},
    {2932, 6241, 7136, 7835, 8541, 9403, 9817, 11679, 12377, 12810},
    {2211, 2288, 3937, 4310, 5952, 6597, 9692, 10445, 11064, 11272},
};

constexpr U64 kSignalingParityGroups = 36;
constexpr U64 kBasicModes = 7;
constexpr U64 kDetailModes = 2;

constexpr std::array<U32, 9> kBasicShorteningOrder = {4, 1, 5, 2, 8, 6, 0, 7, 3};
constexpr std::array<std::array<U32, 9>, kDetailModes> kDetailShorteningOrders = {{
    {7, 8, 5, 4, 1, 2, 6, 3, 0},
    {6, 1, 7, 8, 0, 2, 4, 3, 5},
}};

constexpr std::array<U32, kSignalingParityGroups> kBasicParityOrder = {
    20, 23, 25, 32, 38, 41, 18, 9, 10, 11, 31, 24,
    14, 15, 26, 40, 33, 19, 28, 34, 16, 39, 27, 30,
    21, 44, 43, 35, 42, 36, 12, 13, 29, 22, 37, 17,
};
constexpr std::array<std::array<U32, kSignalingParityGroups>, kDetailModes> kDetailParityOrders = {{
    {16, 22, 27, 30, 37, 44, 20, 23, 25, 32, 38, 41,
     9, 10, 17, 18, 21, 33, 35, 14, 28, 12, 15, 19,
     11, 24, 29, 34, 36, 13, 40, 43, 31, 26, 39, 42},
    {9, 31, 23, 10, 11, 25, 43, 29, 36, 16, 27, 34,
     26, 18, 37, 15, 13, 17, 35, 21, 20, 24, 44, 12,
     22, 40, 19, 32, 38, 41, 30, 33, 14, 28, 39, 42},
}};

struct BasicMode {
    U64 modulationBits;
    U64 puncturingOffset;
};

constexpr std::array<BasicMode, kBasicModes> kBasicModeTable = {{
    {2, 9360}, {2, 11460}, {2, 12360}, {4, 12292}, {6, 12350}, {8, 12432}, {8, 12776},
}};

constexpr U64 kBasicSignalingBits = 200;
constexpr U64 kBasicRepetitionOffset = 3672;
constexpr U64 kDetailMinimumSignalingBits = 200;
constexpr std::array<U64, kDetailModes> kDetailMaximumSignalingBits = {2352, 3072};

struct Profile {
    const std::vector<std::vector<U32>>* addresses = nullptr;
    U64 codewordBits = 0;
    U64 infoBits = 0;
    U64 firstParityChecks = 0;
    bool basicSignaling = false;
    bool detailSignaling = false;
};

bool FindProfile(const std::string& name, Profile& profile) {
    if (name == "atsc3_64k_10_15") {
        profile = {&kAtsc364k10Of15Addresses, 64800, 43200, 0, false, false};
        return true;
    }
    if (name == "atsc3_16k_3_15") {
        profile = {&kAtsc316k3Of15Addresses, 16200, 3240, 1080, false, false};
        return true;
    }
    if (name == "atsc3_l1_basic") {
        profile = {&kAtsc316k3Of15Addresses, 16200, 3240, 1080, true, false};
        return true;
    }
    if (name == "atsc3_l1_detail") {
        profile = {&kAtsc316k3Of15Addresses, 16200, 3240, 1080, false, true};
        return true;
    }
    return false;
}

U64 EdgeCountOf(const Profile& profile) {
    const U64 checkCount = profile.codewordBits - profile.infoBits;
    const U64 parityChainChecks = (profile.firstParityChecks > 0) ? profile.firstParityChecks : checkCount;

    U64 addressCount = 0;
    for (const auto& row : *profile.addresses) {
        addressCount += row.size();
    }

    return addressCount * kLiftingSize + checkCount + parityChainChecks - 1;
}

CheckLists BuildTypeBChecks(const Profile& profile) {
    const U64 checkCount = profile.codewordBits - profile.infoBits;
    const U64 groupStep = checkCount / kLiftingSize;

    CheckLists checks(checkCount);
    for (U64 row = 0; row < profile.addresses->size(); ++row) {
        for (U64 offset = 0; offset < kLiftingSize; ++offset) {
            const U32 variable = static_cast<U32>(row * kLiftingSize + offset);
            for (const U32 address : (*profile.addresses)[row]) {
                checks[(address + groupStep * offset) % checkCount].push_back(variable);
            }
        }
    }

    for (U64 check = 0; check < checkCount; ++check) {
        checks[check].push_back(static_cast<U32>(profile.infoBits + check));
        if (check > 0) {
            checks[check].push_back(static_cast<U32>(profile.infoBits + check - 1));
        }
    }

    return checks;
}

CheckLists BuildTypeAChecks(const Profile& profile) {
    const U64 checkCount = profile.codewordBits - profile.infoBits;
    const U64 firstChecks = profile.firstParityChecks;
    const U64 secondChecks = checkCount - firstChecks;
    const U64 firstStep = firstChecks / kLiftingSize;
    const U64 secondStep = secondChecks / kLiftingSize;

    const auto parityPosition = [&](const U64 check) {
        if (check < firstChecks) {
            return static_cast<U32>(profile.infoBits + kLiftingSize * (check % firstStep) + check / firstStep);
        }
        const U64 relative = check - firstChecks;
        return static_cast<U32>(profile.infoBits + firstChecks +
                                kLiftingSize * (relative % secondStep) + relative / secondStep);
    };

    CheckLists checks(checkCount);
    for (U64 row = 0; row < profile.addresses->size(); ++row) {
        for (U64 offset = 0; offset < kLiftingSize; ++offset) {
            const U32 variable = static_cast<U32>(row * kLiftingSize + offset);
            for (const U64 address : (*profile.addresses)[row]) {
                const U64 check = (address < firstChecks)
                    ? (address + firstStep * offset) % firstChecks
                    : firstChecks + (address - firstChecks + secondStep * offset) % secondChecks;
                checks[check].push_back(variable);
            }
        }
    }

    for (U64 check = 0; check < checkCount; ++check) {
        checks[check].push_back(parityPosition(check));
        if (check > 0 && check < firstChecks) {
            checks[check].push_back(parityPosition(check - 1));
        }
    }

    return checks;
}

}  // namespace

bool LdpcDecoderImpl::LayoutSignaling(const SignalingCode& code,
                                      const U64 signalingBits,
                                      const U64 availableBits,
                                      SignalingFrame& frame) {
    frame = {};
    if (signalingBits < code.minimumSignalingBits || signalingBits > code.maximumSignalingBits) {
        return false;
    }

    const U64 outerBits = signalingBits + kSignalingCheckBits;
    const U64 shortenedBits = kSignalingInfoBits - outerBits;
    const I64 repeatedBits = 2 * static_cast<I64>((code.repetitionNumerator * outerBits) /
                                                  code.repetitionDenominator) +
                             code.repetitionOffset;
    const U64 puncturedTemporary = (code.puncturingNumerator * shortenedBits) / code.puncturingDenominator +
                                   code.puncturingOffset;
    if (repeatedBits < 0 || puncturedTemporary > kSignalingParityBits) {
        return false;
    }

    const U64 encodedTemporary = outerBits + kSignalingParityBits - puncturedTemporary;
    const U64 encodedBits = (encodedTemporary + code.modulationBits - 1) / code.modulationBits *
                            code.modulationBits;
    const U64 puncturedBits = puncturedTemporary - (encodedBits - encodedTemporary);
    const U64 transmittedBits = encodedBits + static_cast<U64>(repeatedBits);
    if (transmittedBits > availableBits) {
        return false;
    }

    frame.valid = true;
    frame.outerBits = outerBits;
    frame.paddedGroups = shortenedBits / kSignalingGroupBits;
    frame.partialBits = shortenedBits % kSignalingGroupBits;
    frame.repeatedBits = static_cast<U64>(repeatedBits);
    frame.keptParityBits = kSignalingParityBits - puncturedBits;
    frame.transmittedBits = transmittedBits;

    return true;
}

Result LdpcDecoderImpl::readSignalingFrame(SignalingFrame& frame) const {
    U64 signalingBits = signaling.fixedSignalingBits;
    if (signaling.variableLength) {
        std::optional<U64> attribute;
        JST_CHECK(ReadAttribute(llrs, "signalingBits", attribute));
        signalingBits = attribute.value_or(0);
    }
    LayoutSignaling(signaling, signalingBits, inputBits, frame);

    return Result::SUCCESS;
}

Result LdpcDecoderImpl::validate() {
    validatedSignaling = {};

    const auto& config = *candidate();

    const auto fillRanks = [this](const std::array<U32, kSignalingInfoGroups>& shorteningOrder,
                                  const std::array<U32, kSignalingParityGroups>& parityOrder) {
        for (U64 position = 0; position < shorteningOrder.size(); ++position) {
            validatedSignaling.shorteningRank[shorteningOrder[position]] = static_cast<U32>(position);
        }
        for (U64 position = 0; position < parityOrder.size(); ++position) {
            validatedSignaling.parityRank[parityOrder[position]] = static_cast<U32>(position);
        }
    };

    Profile candidateProfile;
    if (!FindProfile(config.profile, candidateProfile)) {
        JST_ERROR("[MODULE_LDPC_DECODER] Invalid profile '{}'. Expected 'atsc3_64k_10_15', 'atsc3_16k_3_15', "
                  "'atsc3_l1_basic' or 'atsc3_l1_detail'.", config.profile);
        return Result::ERROR;
    }
    validatedCodewordBits = candidateProfile.codewordBits;
    validatedInfoBits = candidateProfile.infoBits;
    validatedEdgeCount = EdgeCountOf(candidateProfile);

    if (candidateProfile.basicSignaling) {
        if (config.signalingMode == 0 || config.signalingMode > kBasicModes) {
            JST_ERROR("[MODULE_LDPC_DECODER] Signaling mode ({}) must be between 1 and {} for 'atsc3_l1_basic'.",
                      config.signalingMode, kBasicModes);
            return Result::ERROR;
        }

        const BasicMode& mode = kBasicModeTable[config.signalingMode - 1];
        validatedSignaling.enabled = true;
        validatedSignaling.modulationBits = mode.modulationBits;
        validatedSignaling.fixedSignalingBits = kBasicSignalingBits;
        validatedSignaling.minimumSignalingBits = kBasicSignalingBits;
        validatedSignaling.maximumSignalingBits = kBasicSignalingBits;
        validatedSignaling.repetitionOffset = (config.signalingMode == 1) ? static_cast<I64>(kBasicRepetitionOffset)
                                                                           : 0;
        validatedSignaling.puncturingOffset = mode.puncturingOffset;
        fillRanks(kBasicShorteningOrder, kBasicParityOrder);
    }

    if (candidateProfile.detailSignaling) {
        if (config.signalingMode == 0 || config.signalingMode > kDetailModes) {
            JST_ERROR("[MODULE_LDPC_DECODER] Signaling mode ({}) must be between 1 and {} for 'atsc3_l1_detail'.",
                      config.signalingMode, kDetailModes);
            return Result::ERROR;
        }

        const U64 mode = config.signalingMode - 1;
        validatedSignaling.enabled = true;
        validatedSignaling.variableLength = true;
        validatedSignaling.modulationBits = 2;
        validatedSignaling.minimumSignalingBits = kDetailMinimumSignalingBits;
        validatedSignaling.maximumSignalingBits = kDetailMaximumSignalingBits[mode];
        if (mode == 0) {
            validatedSignaling.repetitionNumerator = 61;
            validatedSignaling.repetitionDenominator = 16;
            validatedSignaling.repetitionOffset = -508;
            validatedSignaling.puncturingNumerator = 7;
            validatedSignaling.puncturingDenominator = 2;
        } else {
            validatedSignaling.puncturingNumerator = 2;
            validatedSignaling.puncturingOffset = 6036;
        }
        fillRanks(kDetailShorteningOrders[mode], kDetailParityOrders[mode]);
    }

    if (config.maxIterations == 0 || config.maxIterations > kMaxIterations) {
        JST_ERROR("[MODULE_LDPC_DECODER] Max iterations ({}) must be between 1 and {}.",
                  config.maxIterations, kMaxIterations);
        return Result::ERROR;
    }

    if (!std::isfinite(config.scaleFactor) || config.scaleFactor <= 0.0f || config.scaleFactor > 1.0f) {
        JST_ERROR("[MODULE_LDPC_DECODER] Scale factor ({}) must be above 0 and at most 1.",
                  config.scaleFactor);
        return Result::ERROR;
    }

    if (!inputs().contains("llrs")) {
        return Result::SUCCESS;
    }

    const Tensor& llrsTensor = inputs().at("llrs").tensor;
    if (!llrsTensor.validShape() || llrsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (llrsTensor.rank() == 0) {
        JST_ERROR("[MODULE_LDPC_DECODER] Input 'llrs' must have at least one axis.");
        return Result::ERROR;
    }

    const U64 lastAxis = llrsTensor.shape(llrsTensor.rank() - 1);
    if (!validatedSignaling.enabled && lastAxis != validatedCodewordBits) {
        JST_ERROR("[MODULE_LDPC_DECODER] Input 'llrs' last axis ({}) must be {} for profile '{}'.",
                  lastAxis, validatedCodewordBits, config.profile);
        return Result::ERROR;
    }

    if (validatedSignaling.enabled && !validatedSignaling.variableLength) {
        SignalingFrame frame;
        LayoutSignaling(validatedSignaling, validatedSignaling.fixedSignalingBits, std::numeric_limits<U64>::max(),
                        frame);
        if (lastAxis != frame.transmittedBits) {
            JST_ERROR("[MODULE_LDPC_DECODER] Input 'llrs' last axis ({}) must be {} for signaling mode {}.",
                      lastAxis, frame.transmittedBits, config.signalingMode);
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result LdpcDecoderImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("llrs"));
    JST_CHECK(defineInterfaceOutput("bits"));
    JST_CHECK(defineInterfaceOutput("failedChecks"));

    return Result::SUCCESS;
}

Result LdpcDecoderImpl::create() {
    llrs = inputs().at("llrs").tensor;
    codewordBits = validatedCodewordBits;
    infoBits = validatedInfoBits;
    checkCount = codewordBits - infoBits;
    signaling = validatedSignaling;
    inputBits = llrs.shape(llrs.rank() - 1);
    batchCount = llrs.size() / inputBits;
    outputBytes = signaling.enabled ? (signaling.maximumSignalingBits + kSignalingCheckBits) / 8 : infoBits / 8;

    Profile selected;
    FindProfile(profile, selected);
    const CheckLists checks = (selected.firstParityChecks > 0) ? BuildTypeAChecks(selected)
                                                               : BuildTypeBChecks(selected);

    JST_CHECK(checkOffsetsCpu.create(DeviceType::CPU, DataType::U32, {checkCount + 1}));
    U32* checkOffsets = checkOffsetsCpu.data<U32>();
    checkOffsets[0] = 0;
    for (U64 check = 0; check < checkCount; ++check) {
        checkOffsets[check + 1] = checkOffsets[check] + static_cast<U32>(checks[check].size());
    }
    edgeCount = checkOffsets[checkCount];

    std::vector<U32> variableDegrees(codewordBits, 0);
    JST_CHECK(checkVariablesCpu.create(DeviceType::CPU, DataType::U32, {edgeCount}));
    U32* checkVariables = checkVariablesCpu.data<U32>();
    for (U64 check = 0; check < checkCount; ++check) {
        U32 edge = checkOffsets[check];
        for (const U32 variable : checks[check]) {
            checkVariables[edge++] = variable;
            ++variableDegrees[variable];
        }
    }

    JST_CHECK(variableOffsetsCpu.create(DeviceType::CPU, DataType::U32, {codewordBits + 1}));
    U32* variableOffsets = variableOffsetsCpu.data<U32>();
    variableOffsets[0] = 0;
    for (U64 variable = 0; variable < codewordBits; ++variable) {
        variableOffsets[variable + 1] = variableOffsets[variable] + variableDegrees[variable];
    }

    JST_CHECK(variableEdgesCpu.create(DeviceType::CPU, DataType::U32, {edgeCount}));
    U32* variableEdges = variableEdgesCpu.data<U32>();
    std::vector<U32> cursor(variableOffsets, variableOffsets + codewordBits);
    for (U64 edge = 0; edge < edgeCount; ++edge) {
        variableEdges[cursor[checkVariables[edge]]++] = static_cast<U32>(edge);
    }

    Shape bitsShape = llrs.shape();
    bitsShape.back() = outputBytes;
    JST_CHECK(bits.create(device(), DataType::U8, bitsShape));
    JST_CHECK(bits.propagateAttributes(llrs));
    outputs()["bits"].produced(name(), "bits", bits);

    JST_CHECK(failedChecks.create(device(), DataType::U32, {batchCount}));
    outputs()["failedChecks"].produced(name(), "failedChecks", failedChecks);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
