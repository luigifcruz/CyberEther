#include "module_impl.hh"

#include <algorithm>
#include <any>
#include <array>
#include <bit>
#include <limits>
#include <optional>
#include <vector>

#include <jetstream/memory/attributes.hh>
#include <jetstream/memory/axis.hh>
#include <jetstream/tools/numeric.hh>

namespace Jetstream::Modules {

namespace {

constexpr U64 kDabModeOneCarriers = 1536;
constexpr U32 kDabModeOneFftSize = 2048;
constexpr U32 kDabModeOneLowestCarrier = 256;
constexpr U32 kDabModeOneHighestCarrier = 1792;
constexpr U32 kDabModeOneCenter = 1024;
constexpr U32 kDabModeOneMultiplier = 13;
constexpr U32 kDabModeOneIncrement = 511;
constexpr U64 kAtsc3FrequencyMaximumDegree = 14;
constexpr U64 kAtsc3FrequencyMaximumTaps = 6;

struct Atsc3FrequencyProfile {
    const char* mode;
    U32 fftSize;
    U32 degree;
    std::array<U32, kAtsc3FrequencyMaximumDegree> evenBitOrder;
    std::array<U32, kAtsc3FrequencyMaximumDegree> oddBitOrder;
    U32 tapCount;
    std::array<U32, kAtsc3FrequencyMaximumTaps> taps;
    U32 offsetTapCount;
    std::array<U32, kAtsc3FrequencyMaximumTaps> offsetTaps;
    bool evenGathers;
};

constexpr std::array<Atsc3FrequencyProfile, 3> kAtsc3FrequencyProfiles = {{
    {"atsc3_frequency_8k", 8192, 12,
     {7, 1, 4, 2, 9, 6, 8, 10, 0, 3, 11, 5},
     {11, 4, 9, 3, 1, 2, 5, 0, 6, 7, 10, 8},
     4, {0, 1, 4, 6}, 6, {0, 1, 4, 5, 9, 11}, false},
    {"atsc3_frequency_16k", 16384, 13,
     {9, 7, 6, 10, 12, 5, 1, 11, 0, 2, 3, 4, 8},
     {6, 8, 10, 12, 2, 0, 4, 1, 11, 3, 5, 9, 7},
     6, {0, 1, 4, 5, 9, 11}, 4, {0, 1, 2, 12}, false},
    {"atsc3_frequency_32k", 32768, 14,
     {7, 13, 3, 4, 9, 2, 12, 11, 1, 8, 10, 0, 5, 6},
     {7, 13, 3, 4, 9, 2, 12, 11, 1, 8, 10, 0, 5, 6},
     4, {0, 1, 2, 12}, 2, {0, 1}, true},
}};

constexpr std::array<U64, 4> kTimeInterleaverRows = {512, 724, 887, 1024};
constexpr U64 kMaximumTimeInterleaverRows = 1024;
constexpr U64 kNoTimeInterleaving = 0;
constexpr U64 kConvolutionalTimeInterleaving = 1;
constexpr U64 kNoBlockStart = 0x7FFF;
constexpr U64 kMaximumConvolutionalBlockStart = 0x3FFFFF;

constexpr U64 kMaximumPermutationLength = std::numeric_limits<U32>::max();
constexpr U64 kAtsc3BitCodewordBits = 64800;
constexpr U64 kAtsc3BitGroupBits = 360;
constexpr U64 kAtsc3BitGroupCount = kAtsc3BitCodewordBits / kAtsc3BitGroupBits;

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k4Of15QpskGroups = {
    141, 86, 22, 20, 176, 21, 37, 82, 6, 122, 130, 40, 62, 44, 24, 117, 8, 145, 36, 79,
    172, 149, 127, 163, 9, 160, 73, 100, 16, 153, 124, 110, 49, 154, 152, 4, 168, 54, 177, 158,
    113, 57, 2, 102, 161, 147, 18, 103, 1, 41, 104, 144, 39, 105, 131, 77, 69, 108, 159, 61,
    45, 156, 0, 83, 157, 119, 112, 118, 92, 109, 75, 67, 142, 96, 51, 139, 31, 166, 179, 89,
    167, 23, 34, 60, 93, 165, 128, 90, 19, 33, 70, 173, 174, 129, 55, 98, 88, 97, 146, 123,
    84, 111, 132, 71, 140, 136, 10, 115, 63, 46, 42, 50, 138, 81, 59, 53, 15, 52, 72, 164,
    150, 29, 17, 91, 101, 14, 38, 35, 66, 64, 7, 125, 151, 56, 126, 171, 68, 121, 28, 65,
    106, 78, 47, 143, 12, 169, 120, 27, 74, 48, 133, 43, 116, 137, 94, 3, 25, 134, 13, 107,
    162, 32, 99, 85, 175, 80, 170, 5, 135, 178, 11, 26, 76, 95, 87, 155, 58, 30, 148, 114,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k10Of15QpskGroups = {
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38,
    40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78,
    80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118,
    120, 122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154, 156, 158,
    160, 162, 164, 166, 168, 170, 172, 174, 176, 178, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
    21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59,
    61, 63, 65, 67, 69, 71, 73, 75, 77, 79, 81, 83, 85, 87, 89, 91, 93, 95, 97, 99,
    101, 103, 105, 107, 109, 111, 113, 115, 117, 119, 121, 123, 125, 127, 129, 131, 133, 135, 137, 139,
    141, 143, 145, 147, 149, 151, 153, 155, 157, 159, 161, 163, 165, 167, 169, 171, 173, 175, 177, 179,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k10Of1516QamGroups = {
    68, 71, 54, 19, 25, 21, 102, 32, 105, 29, 16, 79, 53, 82, 107, 91, 67, 94, 85, 48,
    83, 58, 42, 57, 28, 76, 31, 26, 96, 65, 119, 114, 109, 9, 125, 81, 43, 103, 93, 70,
    46, 89, 112, 61, 45, 66, 38, 77, 115, 56, 87, 113, 100, 75, 72, 60, 47, 92, 36, 98,
    4, 59, 6, 44, 20, 86, 3, 73, 95, 104, 8, 34, 0, 84, 111, 35, 30, 64, 55, 80,
    40, 97, 101, 2, 69, 63, 74, 62, 118, 110, 159, 18, 50, 33, 7, 175, 51, 131, 106, 134,
    88, 140, 117, 132, 147, 153, 116, 161, 10, 39, 126, 136, 90, 37, 174, 41, 158, 5, 120, 12,
    52, 99, 146, 144, 78, 155, 128, 165, 141, 179, 150, 157, 171, 143, 108, 170, 22, 49, 11, 27,
    160, 178, 133, 142, 121, 168, 173, 123, 13, 15, 154, 127, 139, 151, 163, 172, 138, 176, 145, 129,
    162, 152, 177, 137, 149, 167, 1, 14, 169, 124, 148, 164, 130, 17, 156, 122, 23, 166, 135, 24,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k6Of1564QamGroups = {
    29, 17, 38, 37, 27, 43, 31, 35, 16, 46, 44, 9, 23, 1, 34, 45, 14, 18, 156, 19,
    22, 40, 50, 24, 56, 49, 26, 42, 69, 47, 59, 61, 66, 52, 64, 65, 67, 54, 170, 68,
    132, 51, 70, 41, 21, 5, 160, 7, 13, 55, 62, 53, 63, 58, 3, 167, 71, 57, 151, 60,
    36, 25, 74, 39, 32, 72, 85, 86, 107, 113, 48, 88, 2, 129, 137, 20, 73, 166, 75, 77,
    142, 174, 15, 149, 28, 145, 92, 169, 30, 133, 163, 119, 82, 176, 152, 134, 139, 148, 164, 99,
    173, 104, 83, 106, 112, 135, 153, 0, 128, 144, 98, 171, 94, 97, 143, 110, 118, 127, 84, 79,
    108, 126, 131, 93, 111, 91, 4, 125, 162, 157, 158, 109, 140, 123, 154, 150, 80, 11, 12, 146,
    96, 81, 165, 8, 89, 138, 105, 141, 103, 6, 100, 161, 172, 78, 101, 115, 179, 147, 116, 136,
    122, 87, 33, 130, 124, 175, 120, 90, 102, 10, 114, 159, 76, 177, 178, 121, 168, 95, 117, 155,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k10Of1564QamGroups = {
    16, 163, 92, 56, 111, 141, 65, 118, 78, 55, 5, 148, 19, 153, 75, 128, 32, 178, 22, 156,
    99, 124, 4, 168, 20, 115, 87, 122, 9, 166, 27, 155, 94, 134, 38, 137, 67, 161, 90, 127,
    43, 171, 64, 162, 98, 133, 34, 138, 73, 154, 100, 58, 103, 169, 23, 117, 88, 50, 13, 175,
    68, 39, 102, 54, 37, 149, 29, 150, 104, 59, 3, 139, 69, 110, 77, 131, 42, 142, 25, 158,
    80, 47, 35, 143, 72, 151, 84, 57, 8, 176, 61, 46, 41, 51, 10, 173, 63, 107, 125, 48,
    11, 177, 24, 30, 91, 76, 109, 140, 74, 114, 82, 120, 1, 79, 66, 119, 93, 159, 36, 174,
    26, 112, 101, 123, 44, 145, 60, 157, 97, 45, 33, 167, 70, 152, 85, 126, 40, 135, 62, 108,
    95, 49, 31, 147, 71, 113, 89, 132, 6, 144, 18, 105, 83, 130, 2, 172, 17, 164, 81, 52,
    7, 179, 28, 160, 136, 121, 14, 146, 15, 106, 86, 129, 12, 170, 21, 116, 96, 53, 0, 165,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k2Of15256QamGroups = {
    112, 78, 104, 6, 59, 80, 49, 120, 114, 27, 113, 3, 109, 44, 69, 164, 91, 137, 39, 31,
    21, 127, 151, 8, 47, 176, 117, 68, 122, 148, 79, 73, 7, 166, 51, 50, 116, 66, 152, 61,
    29, 107, 22, 154, 118, 94, 24, 35, 55, 38, 88, 54, 2, 15, 19, 67, 101, 74, 169, 138,
    41, 162, 175, 136, 62, 161, 121, 163, 115, 135, 123, 25, 140, 156, 58, 33, 119, 111, 146, 129,
    150, 147, 97, 18, 60, 4, 81, 168, 43, 105, 36, 65, 13, 5, 108, 145, 23, 70, 20, 173,
    159, 100, 128, 172, 170, 1, 37, 83, 102, 103, 157, 139, 179, 32, 144, 92, 131, 75, 155, 14,
    9, 149, 63, 11, 134, 53, 99, 17, 57, 90, 30, 98, 64, 40, 87, 158, 77, 93, 124, 46,
    171, 141, 133, 85, 177, 132, 26, 160, 42, 34, 82, 96, 48, 10, 142, 125, 178, 153, 72, 45,
    89, 52, 28, 126, 143, 167, 76, 86, 130, 110, 174, 16, 165, 56, 84, 95, 0, 106, 12, 71,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k3Of15256QamGroups = {
    136, 28, 85, 38, 40, 89, 133, 117, 3, 58, 154, 77, 14, 179, 96, 101, 26, 169, 37, 83,
    162, 165, 24, 66, 109, 126, 10, 155, 70, 157, 105, 175, 67, 158, 32, 42, 147, 140, 30, 7,
    92, 59, 119, 56, 0, 5, 90, 174, 13, 47, 76, 88, 86, 108, 27, 18, 12, 8, 61, 145,
    75, 125, 112, 69, 120, 137, 116, 20, 178, 98, 176, 29, 68, 168, 124, 21, 35, 150, 131, 159,
    163, 84, 23, 123, 65, 103, 93, 99, 102, 31, 64, 74, 46, 94, 80, 129, 142, 128, 148, 111,
    134, 173, 60, 118, 2, 170, 135, 1, 115, 143, 95, 177, 73, 43, 11, 114, 91, 78, 107, 172,
    25, 36, 164, 149, 153, 110, 44, 146, 82, 127, 45, 33, 50, 41, 52, 156, 34, 4, 79, 141,
    138, 122, 53, 160, 81, 16, 100, 130, 71, 121, 132, 9, 22, 113, 6, 152, 15, 171, 17, 57,
    49, 151, 161, 63, 55, 139, 166, 97, 19, 51, 72, 167, 106, 48, 144, 87, 104, 62, 54, 39,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k4Of15256QamGroups = {
    13, 121, 137, 29, 27, 1, 70, 116, 35, 132, 109, 51, 55, 58, 11, 67, 136, 25, 145, 7,
    75, 107, 45, 21, 127, 52, 90, 22, 100, 123, 69, 112, 155, 92, 151, 59, 5, 179, 44, 87,
    56, 139, 65, 170, 46, 0, 124, 78, 166, 8, 61, 97, 120, 103, 4, 19, 64, 79, 28, 134,
    93, 86, 60, 135, 126, 53, 63, 14, 122, 17, 150, 76, 42, 39, 23, 153, 95, 66, 50, 141,
    176, 34, 161, 26, 106, 10, 43, 85, 131, 2, 147, 148, 144, 54, 115, 146, 101, 172, 114, 119,
    3, 96, 133, 99, 167, 164, 9, 142, 68, 149, 94, 83, 16, 175, 73, 38, 143, 159, 130, 84,
    169, 18, 138, 102, 72, 47, 32, 160, 82, 81, 168, 30, 12, 173, 156, 158, 125, 98, 62, 178,
    48, 163, 117, 110, 91, 37, 80, 105, 31, 174, 111, 49, 113, 108, 74, 157, 128, 24, 118, 40,
    88, 177, 154, 6, 162, 129, 77, 36, 165, 20, 89, 140, 15, 33, 104, 152, 71, 171, 57, 41,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k5Of15256QamGroups = {
    39, 45, 128, 84, 143, 148, 2, 75, 43, 50, 130, 87, 137, 151, 7, 71, 55, 51, 133, 90,
    140, 149, 6, 177, 37, 124, 99, 83, 23, 159, 0, 176, 41, 121, 96, 89, 30, 161, 18, 172,
    60, 49, 134, 104, 139, 166, 14, 179, 62, 48, 129, 105, 146, 160, 16, 174, 33, 54, 132, 112,
    145, 150, 9, 77, 34, 117, 92, 82, 136, 165, 4, 67, 36, 44, 101, 81, 141, 156, 3, 175,
    58, 47, 91, 102, 32, 158, 13, 178, 63, 118, 100, 85, 26, 167, 1, 173, 38, 116, 131, 107,
    138, 162, 8, 72, 42, 115, 98, 108, 24, 152, 17, 171, 64, 123, 94, 110, 28, 147, 19, 169,
    61, 46, 97, 106, 144, 164, 5, 70, 59, 53, 127, 88, 31, 153, 10, 73, 66, 119, 126, 111,
    29, 155, 15, 170, 57, 120, 125, 80, 142, 168, 11, 68, 56, 52, 95, 103, 27, 154, 21, 78,
    40, 122, 93, 86, 25, 163, 20, 79, 35, 114, 135, 109, 22, 157, 12, 69, 65, 74, 76, 113,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k6Of15256QamGroups = {
    99, 100, 15, 107, 54, 76, 153, 174, 61, 0, 36, 71, 62, 137, 108, 114, 65, 98, 151, 19,
    112, 109, 152, 117, 35, 93, 43, 90, 154, 73, 150, 165, 23, 16, 91, 5, 169, 175, 120, 149,
    26, 59, 49, 56, 156, 136, 110, 80, 58, 55, 40, 103, 159, 83, 127, 111, 155, 167, 11, 52,
    116, 142, 133, 1, 2, 96, 77, 86, 122, 6, 131, 29, 51, 21, 17, 45, 126, 12, 3, 168,
    41, 30, 37, 64, 164, 78, 8, 118, 113, 39, 48, 140, 14, 60, 82, 134, 25, 33, 50, 84,
    28, 105, 123, 145, 7, 27, 34, 92, 115, 147, 74, 10, 68, 102, 67, 63, 101, 18, 66, 129,
    24, 4, 119, 87, 42, 170, 143, 121, 38, 57, 95, 148, 89, 81, 158, 171, 32, 22, 69, 53,
    130, 104, 161, 75, 141, 9, 47, 79, 162, 146, 124, 157, 70, 106, 31, 132, 166, 128, 138, 125,
    44, 13, 85, 88, 135, 144, 173, 163, 20, 46, 97, 94, 139, 172, 72, 160, 176, 177, 178, 179,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k7Of15256QamGroups = {
    24, 157, 0, 43, 126, 172, 135, 65, 32, 18, 114, 42, 162, 67, 104, 61, 23, 11, 4, 96,
    163, 75, 109, 58, 79, 154, 3, 95, 168, 73, 103, 60, 84, 148, 113, 40, 164, 173, 143, 49,
    29, 156, 7, 89, 132, 179, 138, 53, 85, 12, 117, 36, 122, 66, 107, 64, 28, 147, 2, 90,
    131, 70, 144, 55, 26, 15, 112, 35, 128, 176, 106, 59, 80, 19, 6, 92, 129, 174, 99, 62,
    82, 13, 121, 41, 127, 71, 139, 63, 25, 151, 9, 39, 159, 69, 142, 52, 77, 21, 119, 38,
    167, 178, 101, 56, 87, 155, 5, 91, 166, 169, 146, 50, 81, 20, 111, 88, 165, 177, 108, 47,
    27, 149, 115, 33, 161, 72, 102, 57, 86, 16, 110, 97, 123, 68, 100, 48, 31, 14, 8, 93,
    130, 170, 133, 44, 78, 150, 118, 94, 158, 76, 134, 46, 83, 152, 1, 37, 160, 171, 136, 54,
    22, 17, 116, 34, 125, 175, 105, 45, 30, 153, 10, 98, 124, 74, 137, 51, 120, 141, 140, 145,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k8Of15256QamGroups = {
    85, 3, 148, 161, 96, 99, 154, 13, 78, 160, 61, 36, 21, 141, 121, 115, 82, 1, 59, 72,
    43, 135, 168, 139, 46, 10, 56, 67, 108, 134, 111, 105, 66, 89, 137, 130, 104, 143, 113, 11,
    84, 157, 32, 73, 90, 38, 117, 146, 53, 2, 60, 93, 91, 71, 114, 19, 47, 4, 26, 75,
    109, 41, 50, 153, 54, 163, 31, 24, 106, 42, 170, 62, 80, 164, 65, 128, 12, 142, 167, 155,
    88, 8, 22, 131, 158, 33, 178, 145, 70, 9, 51, 69, 102, 140, 173, 147, 83, 165, 30, 126,
    100, 138, 171, 103, 45, 159, 27, 74, 97, 122, 120, 16, 52, 162, 132, 124, 94, 133, 172, 149,
    86, 77, 25, 68, 177, 64, 174, 15, 0, 125, 63, 35, 34, 40, 179, 20, 44, 7, 55, 28,
    101, 150, 110, 18, 119, 5, 29, 76, 107, 136, 112, 144, 48, 81, 57, 49, 92, 95, 118, 17,
    156, 166, 23, 129, 79, 37, 175, 152, 87, 6, 58, 127, 98, 123, 39, 14, 116, 169, 176, 151,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k9Of15256QamGroups = {
    58, 70, 23, 32, 26, 63, 55, 48, 35, 41, 53, 20, 38, 51, 61, 65, 44, 29, 7, 2,
    113, 68, 96, 104, 106, 89, 27, 0, 119, 21, 4, 49, 46, 100, 13, 36, 57, 98, 102, 9,
    42, 39, 33, 62, 22, 95, 101, 15, 91, 25, 93, 132, 69, 87, 47, 59, 67, 124, 17, 11,
    31, 43, 40, 37, 85, 50, 97, 140, 45, 92, 56, 30, 34, 60, 107, 24, 52, 94, 64, 5,
    71, 90, 66, 103, 88, 86, 84, 19, 169, 159, 147, 126, 28, 130, 14, 162, 144, 166, 108, 153,
    115, 135, 120, 122, 112, 139, 151, 156, 16, 172, 164, 123, 99, 54, 136, 81, 105, 128, 116, 150,
    155, 76, 18, 142, 170, 175, 83, 146, 78, 109, 73, 131, 127, 82, 167, 77, 110, 79, 137, 152,
    3, 173, 148, 72, 158, 117, 1, 6, 12, 8, 161, 74, 143, 133, 168, 171, 134, 163, 138, 121,
    141, 160, 111, 10, 149, 80, 75, 165, 157, 174, 129, 145, 114, 125, 154, 118, 176, 177, 178, 179,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k10Of15Groups = {
    45, 31, 67, 35, 159, 157, 177, 2, 44, 23, 73, 148, 163, 118, 176, 4, 14, 97, 142, 37,
    143, 149, 179, 3, 12, 32, 140, 42, 167, 166, 41, 126, 13, 30, 144, 57, 113, 147, 173, 6,
    52, 24, 39, 64, 80, 112, 104, 174, 11, 151, 71, 109, 162, 79, 171, 127, 46, 92, 38, 132,
    81, 120, 100, 1, 53, 88, 76, 60, 103, 139, 99, 125, 48, 93, 135, 161, 77, 110, 107, 121,
    18, 95, 69, 63, 83, 111, 170, 7, 16, 98, 141, 61, 86, 116, 172, 130, 49, 25, 40, 65,
    87, 108, 101, 5, 21, 89, 75, 43, 82, 146, 105, 128, 17, 29, 106, 34, 160, 155, 175, 124,
    15, 28, 134, 62, 119, 145, 72, 10, 58, 91, 74, 36, 68, 150, 8, 9, 54, 26, 137, 56,
    165, 115, 114, 0, 47, 27, 22, 20, 168, 154, 102, 123, 50, 94, 66, 33, 85, 59, 164, 131,
    51, 90, 70, 138, 84, 117, 178, 122, 19, 96, 156, 55, 78, 158, 169, 129, 133, 152, 136, 153,
};

constexpr std::array<U32, kAtsc3BitGroupCount> kAtsc3Bit64k11Of15256QamGroups = {
    27, 68, 35, 117, 138, 83, 127, 10, 60, 73, 47, 115, 155, 81, 170, 9, 65, 66, 52, 112,
    150, 77, 171, 161, 22, 20, 39, 106, 147, 90, 126, 165, 23, 16, 45, 113, 154, 86, 173, 158,
    24, 71, 40, 107, 136, 94, 128, 163, 31, 72, 33, 101, 134, 80, 175, 7, 61, 19, 49, 111,
    135, 92, 130, 6, 62, 74, 43, 116, 133, 89, 129, 8, 28, 15, 34, 105, 146, 84, 174, 4,
    32, 75, 44, 118, 132, 96, 169, 159, 58, 18, 42, 100, 141, 87, 131, 157, 63, 11, 48, 108,
    151, 79, 177, 168, 26, 17, 36, 102, 137, 95, 122, 1, 25, 21, 50, 120, 153, 97, 121, 0,
    55, 14, 46, 114, 152, 91, 178, 3, 30, 13, 37, 103, 145, 82, 125, 166, 57, 76, 51, 99,
    144, 85, 123, 162, 56, 12, 53, 119, 139, 78, 179, 5, 64, 70, 54, 110, 148, 93, 172, 164,
    29, 69, 38, 109, 143, 88, 124, 160, 59, 67, 41, 104, 149, 98, 176, 2, 167, 156, 140, 142,
};

struct Atsc3BitProfile {
    const char* mode;
    const std::array<U32, kAtsc3BitGroupCount>* groups;
    U64 infoBits;
    U64 symbolBits;
    bool parityInterleaved;
    bool blockTypeB;
};

constexpr std::array<Atsc3BitProfile, 15> kAtsc3BitProfiles = {{
    {"atsc3_bit_64k_4_15_qpsk", &kAtsc3Bit64k4Of15QpskGroups, 17280, 2, false, false},
    {"atsc3_bit_64k_6_15_64qam", &kAtsc3Bit64k6Of1564QamGroups, 25920, 6, true, false},
    {"atsc3_bit_64k_10_15_qpsk", &kAtsc3Bit64k10Of15QpskGroups, 43200, 2, true, false},
    {"atsc3_bit_64k_10_15_16qam", &kAtsc3Bit64k10Of1516QamGroups, 43200, 4, true, false},
    {"atsc3_bit_64k_10_15_64qam", &kAtsc3Bit64k10Of1564QamGroups, 43200, 6, true, true},
    {"atsc3_bit_64k_2_15_256qam", &kAtsc3Bit64k2Of15256QamGroups, 8640, 8, false, false},
    {"atsc3_bit_64k_3_15_256qam", &kAtsc3Bit64k3Of15256QamGroups, 12960, 8, false, false},
    {"atsc3_bit_64k_4_15_256qam", &kAtsc3Bit64k4Of15256QamGroups, 17280, 8, false, false},
    {"atsc3_bit_64k_5_15_256qam", &kAtsc3Bit64k5Of15256QamGroups, 21600, 8, false, true},
    {"atsc3_bit_64k_6_15_256qam", &kAtsc3Bit64k6Of15256QamGroups, 25920, 8, true, true},
    {"atsc3_bit_64k_7_15_256qam", &kAtsc3Bit64k7Of15256QamGroups, 30240, 8, false, true},
    {"atsc3_bit_64k_8_15_256qam", &kAtsc3Bit64k8Of15256QamGroups, 34560, 8, true, true},
    {"atsc3_bit_64k_9_15_256qam", &kAtsc3Bit64k9Of15256QamGroups, 38880, 8, true, false},
    {"atsc3_bit_64k_10_15_256qam", &kAtsc3Bit64k10Of15Groups, 43200, 8, true, true},
    {"atsc3_bit_64k_11_15_256qam", &kAtsc3Bit64k11Of15256QamGroups, 47520, 8, true, true},
}};

U64 RowLengthOf(const Tensor& tensor) {
    return tensor.shape(tensor.rank() - 1);
}

const Atsc3FrequencyProfile* FindAtsc3FrequencyProfile(const std::string& mode) {
    for (const auto& entry : kAtsc3FrequencyProfiles) {
        if (mode == entry.mode) {
            return &entry;
        }
    }

    return nullptr;
}

U32 ShiftRegister(const U32 state,
                  const U32 width,
                  const std::array<U32, kAtsc3FrequencyMaximumTaps>& taps,
                  const U32 tapCount) {
    U32 feedback = 0;
    for (U32 tap = 0; tap < tapCount; ++tap) {
        feedback ^= (state >> taps[tap]) & 1u;
    }

    return (state >> 1) | (feedback << (width - 1));
}

U32 Atsc3SymbolOffset(const Atsc3FrequencyProfile& profile, const U64 symbol) {
    U32 offset = profile.fftSize - 1;
    const U64 period = profile.fftSize - 1;
    for (U64 pair = 0; pair < (symbol / 2) % period; ++pair) {
        offset = ShiftRegister(offset, profile.degree + 1, profile.offsetTaps, profile.offsetTapCount);
    }

    return offset;
}

void BuildAtsc3FrequencyPermutation(const Atsc3FrequencyProfile& profile,
                                    const U64 symbol,
                                    U32* permutation,
                                    const U64 rowLength) {
    const bool even = (symbol % 2) == 0;
    const auto& bitOrder = even ? profile.evenBitOrder : profile.oddBitOrder;
    const U32 symbolOffset = Atsc3SymbolOffset(profile, symbol);

    U32 state = 0;
    U64 cell = 0;
    for (U32 index = 0; index < profile.fftSize && cell < rowLength; ++index) {
        if (index == 2) {
            state = 1;
        } else if (index > 2) {
            state = ShiftRegister(state, profile.degree, profile.taps, profile.tapCount);
        }

        U32 address = 0;
        for (U32 bit = 0; bit < profile.degree; ++bit) {
            address |= ((state >> bit) & 1u) << bitOrder[bit];
        }
        address += (index & 1u) << profile.degree;
        address ^= symbolOffset;
        if (address < rowLength) {
            if (even && profile.evenGathers) {
                permutation[cell] = address;
            } else {
                permutation[address] = static_cast<U32>(cell);
            }
            ++cell;
        }
    }
}

const Atsc3BitProfile* FindAtsc3BitProfile(const std::string& mode) {
    for (const auto& entry : kAtsc3BitProfiles) {
        if (mode == entry.mode) {
            return &entry;
        }
    }

    return nullptr;
}

void BuildAtsc3BitPermutation(const Atsc3BitProfile& profile, U32* permutation) {
    const U64 symbolBits = profile.symbolBits;
    const U64 part1Blocks = kAtsc3BitGroupCount / symbolBits;
    const U64 part1Rows = part1Blocks * kAtsc3BitGroupBits;
    const U64 part1Bits = part1Rows * symbolBits;
    const U64 part2Rows = kAtsc3BitCodewordBits / symbolBits - part1Rows;

    std::vector<U32> blocked(kAtsc3BitCodewordBits);
    for (U64 index = 0; index < kAtsc3BitCodewordBits; ++index) {
        blocked[index] = static_cast<U32>(index);
    }

    if (profile.blockTypeB) {
        const U64 blockBits = symbolBits * kAtsc3BitGroupBits;
        for (U64 block = 0; block < part1Blocks; ++block) {
            for (U64 column = 0; column < kAtsc3BitGroupBits; ++column) {
                for (U64 row = 0; row < symbolBits; ++row) {
                    blocked[block * blockBits + row * kAtsc3BitGroupBits + column] =
                        static_cast<U32>(block * blockBits + column * symbolBits + row);
                }
            }
        }
    } else {
        for (U64 row = 0; row < part1Rows; ++row) {
            for (U64 column = 0; column < symbolBits; ++column) {
                blocked[column * part1Rows + row] = static_cast<U32>(row * symbolBits + column);
            }
        }
        for (U64 row = 0; row < part2Rows; ++row) {
            for (U64 column = 0; column < symbolBits; ++column) {
                blocked[part1Bits + column * part2Rows + row] =
                    static_cast<U32>(part1Bits + row * symbolBits + column);
            }
        }
    }

    const auto& groups = *profile.groups;
    std::vector<U32> grouped(kAtsc3BitCodewordBits);
    for (U64 group = 0; group < groups.size(); ++group) {
        for (U64 bit = 0; bit < kAtsc3BitGroupBits; ++bit) {
            grouped[groups[group] * kAtsc3BitGroupBits + bit] = blocked[group * kAtsc3BitGroupBits + bit];
        }
    }

    if (!profile.parityInterleaved) {
        std::copy(grouped.begin(), grouped.end(), permutation);
        return;
    }

    const U64 paritySteps = (kAtsc3BitCodewordBits - profile.infoBits) / kAtsc3BitGroupBits;
    std::copy(grouped.begin(), grouped.begin() + profile.infoBits, permutation);
    for (U64 step = 0; step < paritySteps; ++step) {
        for (U64 bit = 0; bit < kAtsc3BitGroupBits; ++bit) {
            permutation[profile.infoBits + bit * paritySteps + step] =
                grouped[profile.infoBits + step * kAtsc3BitGroupBits + bit];
        }
    }
}

std::optional<I64> BlockStartCell(const U64 rows, const U64 startRow, const U64 signaledStart) {
    if (rows == 1) {
        return (signaledStart >= kNoBlockStart) ? std::nullopt
                                                : std::optional<I64>(static_cast<I64>(signaledStart));
    }
    if (signaledStart > kMaximumConvolutionalBlockStart) {
        return std::nullopt;
    }

    const U64 anchorRow = (startRow + signaledStart) % rows;
    if (signaledStart < rows * anchorRow) {
        return std::nullopt;
    }

    return static_cast<I64>(signaledStart - rows * anchorRow);
}

void BuildPermutation(const std::string& mode, U32* permutation, const U64 rowLength) {
    if (mode == "passthrough") {
        for (U64 index = 0; index < rowLength; ++index) {
            permutation[index] = static_cast<U32>(index);
        }
        return;
    }

    if (const Atsc3FrequencyProfile* frequencyProfile = FindAtsc3FrequencyProfile(mode)) {
        BuildAtsc3FrequencyPermutation(*frequencyProfile, 0, permutation, rowLength);
        return;
    }

    if (const Atsc3BitProfile* bitProfile = FindAtsc3BitProfile(mode)) {
        BuildAtsc3BitPermutation(*bitProfile, permutation);
        return;
    }

    U32 position = 0;
    U64 carrier = 0;
    for (U32 index = 0; index < kDabModeOneFftSize; ++index) {
        if (index > 0) {
            position = (kDabModeOneMultiplier * position + kDabModeOneIncrement) % kDabModeOneFftSize;
        }
        if (position < kDabModeOneLowestCarrier || position > kDabModeOneHighestCarrier ||
            position == kDabModeOneCenter) {
            continue;
        }
        const I32 offset = static_cast<I32>(position) - static_cast<I32>(kDabModeOneCenter);
        const I32 half = static_cast<I32>(kDabModeOneCarriers / 2);
        permutation[carrier++] = static_cast<U32>(offset < 0 ? offset + half : offset + half - 1);
    }
}

}  // namespace

bool DeinterleaverImpl::AcceptsBytes(const std::string& mode) {
    return mode == "atsc1_byte" || mode == "passthrough" || FindAtsc3BitProfile(mode) != nullptr;
}

Result DeinterleaverImpl::validateSymbols() {
    const auto& config = *candidate();

    const Atsc3FrequencyProfile* frequencyProfile = FindAtsc3FrequencyProfile(config.mode);
    if (frequencyProfile == nullptr && config.mode != "passthrough") {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode '{}' does not take symbol cells.", config.mode);
        return Result::ERROR;
    }

    if (config.inverse) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Inverse permutation is not supported with symbol cells.");
        return Result::ERROR;
    }

    if (!config.symbolNullCells.empty() && config.symbolNullCells.size() != config.symbolCells.size()) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Symbol null cells ({}) must match the symbol count ({}).",
                  config.symbolNullCells.size(), config.symbolCells.size());
        return Result::ERROR;
    }

    U64 lastSymbol = 0;
    if (!detail::CheckedAdd(config.firstSymbol, config.symbolCells.size(), lastSymbol)) {
        JST_ERROR("[MODULE_DEINTERLEAVER] First symbol ({}) overflows the symbol index.", config.firstSymbol);
        return Result::ERROR;
    }

    for (U64 symbol = 0; symbol < config.symbolCells.size(); ++symbol) {
        const U64 cellCount = config.symbolCells[symbol];
        const U64 nullCount = config.symbolNullCells.empty() ? 0 : config.symbolNullCells[symbol];
        if (frequencyProfile != nullptr && cellCount > frequencyProfile->fftSize) {
            JST_ERROR("[MODULE_DEINTERLEAVER] Symbol cells ({}) exceed the FFT size ({}).",
                      cellCount, frequencyProfile->fftSize);
            return Result::ERROR;
        }
        if (nullCount >= cellCount) {
            JST_ERROR("[MODULE_DEINTERLEAVER] Symbol null cells ({}) must be below the symbol cells ({}).",
                      nullCount, cellCount);
            return Result::ERROR;
        }
        if (cellCount > kMaximumPermutationLength - validatedSymbolTotal) {
            JST_ERROR("[MODULE_DEINTERLEAVER] Symbol cells exceed the 32-bit index range.");
            return Result::ERROR;
        }
        validatedSymbolTotal += cellCount;
        validatedKeptTotal += cellCount - nullCount;
    }

    return Result::SUCCESS;
}

Result DeinterleaverImpl::validate() {
    validatedSymbolTotal = 0;
    validatedKeptTotal = 0;

    const auto& config = *candidate();

    const Atsc3BitProfile* bitProfile = FindAtsc3BitProfile(config.mode);
    const Atsc3FrequencyProfile* frequencyProfile = FindAtsc3FrequencyProfile(config.mode);
    if (config.mode != "dab_mode1_freq" && frequencyProfile == nullptr && config.mode != "atsc1_byte" &&
        config.mode != "atsc3_time" && bitProfile == nullptr && config.mode != "dab_time" &&
        config.mode != "passthrough") {
        JST_ERROR("[MODULE_DEINTERLEAVER] Unsupported mode '{}'.", config.mode);
        return Result::ERROR;
    }

    if (config.mode == "atsc3_time" && config.blockLength == 0) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Block length cannot be zero.");
        return Result::ERROR;
    }

    if (config.inverse && (config.mode == "atsc1_byte" || config.mode == "atsc3_time" || config.mode == "dab_time")) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Inverse permutation is not supported for mode '{}'.", config.mode);
        return Result::ERROR;
    }

    if (config.symbolCells.empty() && !config.symbolNullCells.empty()) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Symbol null cells need symbol cells.");
        return Result::ERROR;
    }

    if (!config.symbolCells.empty()) {
        JST_CHECK(validateSymbols());
    }

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("buffer").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (config.mode == "atsc3_time" && inputTensor.rank() != 1) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'atsc3_time' needs rank 1 cells ({}).", inputTensor.rank());
        return Result::ERROR;
    }

    if (inputTensor.rank() < 1 || inputTensor.rank() > 2) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Input 'buffer' must have rank 1 or 2 ({}).", inputTensor.rank());
        return Result::ERROR;
    }

    if (config.mode == "atsc1_byte" && inputTensor.rank() != 2) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'atsc1_byte' needs rank 2 rows ({}).", inputTensor.rank());
        return Result::ERROR;
    }

    if (config.mode == "atsc1_byte" && RowLengthOf(inputTensor) != kAtsc1CodewordBytes) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'atsc1_byte' needs rows of {} bytes ({}).",
                  kAtsc1CodewordBytes, RowLengthOf(inputTensor));
        return Result::ERROR;
    }

    if (!config.symbolCells.empty()) {
        if (inputTensor.rank() != 1 || inputTensor.size() != validatedSymbolTotal) {
            JST_ERROR("[MODULE_DEINTERLEAVER] Symbol cells add up to {}, but input 'buffer' has shape {}.",
                      validatedSymbolTotal, inputTensor.shape());
            return Result::ERROR;
        }
        return Result::SUCCESS;
    }

    if (RowLengthOf(inputTensor) > kMaximumPermutationLength && config.mode != "atsc3_time") {
        JST_ERROR("[MODULE_DEINTERLEAVER] Input 'buffer' rows ({}) exceed the 32-bit index range.",
                  RowLengthOf(inputTensor));
        return Result::ERROR;
    }

    if (frequencyProfile != nullptr && RowLengthOf(inputTensor) > frequencyProfile->fftSize) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode '{}' needs rows of at most {} cells ({}).",
                  config.mode, frequencyProfile->fftSize, RowLengthOf(inputTensor));
        return Result::ERROR;
    }

    if (bitProfile != nullptr && RowLengthOf(inputTensor) != kAtsc3BitCodewordBits) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode '{}' needs rows of {} soft bits ({}).",
                  config.mode, kAtsc3BitCodewordBits, RowLengthOf(inputTensor));
        return Result::ERROR;
    }

    if (config.mode == "dab_time" && (inputTensor.rank() != 2 || RowLengthOf(inputTensor) != kDabCifBits)) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'dab_time' needs rows of {} soft bits ({}).",
                  kDabCifBits, inputTensor.shape());
        return Result::ERROR;
    }

    if (config.mode == "dab_mode1_freq" && RowLengthOf(inputTensor) != kDabModeOneCarriers) {
        JST_ERROR("[MODULE_DEINTERLEAVER] Mode 'dab_mode1_freq' needs rows of {} carriers ({}).",
                  kDabModeOneCarriers, RowLengthOf(inputTensor));
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result DeinterleaverImpl::define() {
    if (mode != "atsc1_byte" && mode != "atsc3_time" && mode != "dab_time") {
        JST_CHECK(defineTaint(Module::Taint::STATELESS));
    }

    JST_CHECK(defineInterfaceInput("buffer"));
    JST_CHECK(defineInterfaceOutput("buffer"));

    return Result::SUCCESS;
}

Result DeinterleaverImpl::create() {
    input = inputs().at("buffer").tensor;
    rowLength = RowLengthOf(input);
    rowCount = input.size() / rowLength;
    convolutional = mode == "atsc1_byte";
    timeInterleaved = mode == "atsc3_time";
    cifInterleaved = mode == "dab_time";

    if (timeInterleaved) {
        rowLength = blockLength;
        rowCount = input.size() / blockLength + 2;
        output = Tensor();
        JST_CHECK(output.create(device(), input.dtype(), {rowCount, rowLength}));
        JST_CHECK(output.propagateAttributes(input));
        JST_CHECK(output.removeAttribute("cellCount"));
        JST_CHECK(SetSignalAxes(output, {.sample = Index{1}, .batch = Index{0}}));
        outputs()["buffer"].produced(name(), "buffer", output);

        packetState = std::make_shared<DeinterleaverPacketState>();
        JST_CHECK(output.setDerivedAttribute("packetCount", [state = packetState]() -> std::any {
            return state->packetCount.load(std::memory_order_relaxed);
        }));
        JST_CHECK(output.setDerivedAttribute("blockOrigin", [state = packetState]() -> std::any {
            return state->blockOrigin.load(std::memory_order_relaxed);
        }));
        JST_CHECK(output.setDerivedAttribute("restartCount", [state = packetState]() -> std::any {
            return state->restartCount.load(std::memory_order_relaxed);
        }));
        JST_CHECK(output.setDerivedAttribute("enhancedBlockStart", [state = packetState]() -> std::any {
            return state->enhancedBlockStart.load(std::memory_order_relaxed);
        }));

        const U64 span = kMaximumTimeInterleaverRows * (kMaximumTimeInterleaverRows - 1) + 2 * input.size();
        ringBlocks = std::bit_ceil(span / rowLength + 2);
        resetTime();
        return Result::SUCCESS;
    }

    if (!symbolCells.empty()) {
        rowLength = validatedKeptTotal;
        rowCount = 1;
    }

    output = Tensor();
    JST_CHECK(output.create(device(), input.dtype(), symbolCells.empty() ? input.shape() : Shape{rowLength}));
    JST_CHECK(output.propagateAttributes(input));
    outputs()["buffer"].produced(name(), "buffer", output);

    if (cifInterleaved) {
        packetState = std::make_shared<DeinterleaverPacketState>();
        JST_CHECK(output.setDerivedAttribute("packetCount", [state = packetState]() -> std::any {
            return state->packetCount.load(std::memory_order_relaxed);
        }));
        return Result::SUCCESS;
    }

    if (convolutional) {
        packetState = std::make_shared<DeinterleaverPacketState>();
        JST_CHECK(output.setDerivedAttribute("packetCount", [state = packetState]() -> std::any {
            return state->packetCount.load(std::memory_order_relaxed);
        }));
        JST_CHECK(output.setDerivedAttribute("firstFieldPacket", [state = packetState]() -> std::any {
            return state->firstFieldPacket.load(std::memory_order_relaxed);
        }));
        return Result::SUCCESS;
    }

    JST_CHECK(permutationCpu.create(DeviceType::CPU, DataType::U32, {rowLength}));
    if (!symbolCells.empty()) {
        fillSymbolPermutation(permutationCpu.data<U32>());
        return Result::SUCCESS;
    }

    BuildPermutation(mode, permutationCpu.data<U32>(), rowLength);
    if (inverse) {
        U32* permutation = permutationCpu.data<U32>();
        std::vector<U32> inverted(rowLength, 0);
        for (U64 index = 0; index < rowLength; ++index) {
            inverted[permutation[index]] = static_cast<U32>(index);
        }
        std::copy(inverted.begin(), inverted.end(), permutation);
    }

    return Result::SUCCESS;
}

void DeinterleaverImpl::fillSymbolPermutation(U32* permutation) const {
    const Atsc3FrequencyProfile* frequencyProfile = FindAtsc3FrequencyProfile(mode);

    U64 symbolStart = 0;
    for (U64 symbol = 0; symbol < symbolCells.size(); ++symbol) {
        const U64 cellCount = symbolCells[symbol];
        const U64 nullCount = symbolNullCells.empty() ? 0 : symbolNullCells[symbol];
        const U64 lowNull = nullCount / 2;

        std::vector<U32> order(cellCount);
        if (frequencyProfile != nullptr) {
            BuildAtsc3FrequencyPermutation(*frequencyProfile, firstSymbol + symbol, order.data(), cellCount);
        } else {
            BuildPermutation(mode, order.data(), cellCount);
        }
        for (U64 cell = lowNull; cell < lowNull + cellCount - nullCount; ++cell) {
            *permutation++ = static_cast<U32>(symbolStart) + order[cell];
        }
        symbolStart += cellCount;
    }
}

Result DeinterleaverImpl::readPacketAttributes(U64& packetCount, I64& firstFieldPacket) const {
    std::optional<U64> count;
    JST_CHECK(ReadAttribute(input, "packetCount", count));
    packetCount = std::min(count.value_or(rowCount), rowCount);

    std::any first;
    JST_CHECK(ReadAttribute(input, "firstFieldPacket", first));
    firstFieldPacket = -1;
    if (first.has_value()) {
        if (first.type() != typeid(I64)) {
            return AttributeTypeError("firstFieldPacket", "I64", first);
        }
        firstFieldPacket = std::any_cast<I64>(first);
    }

    return Result::SUCCESS;
}

void DeinterleaverImpl::resetTime() {
    packetState->restartCount.fetch_add(1, std::memory_order_relaxed);
    baseBlock = 0;
    anchor = 0;
    anchored = false;
    origin = 0;
    previousCells = 0;
    previousRows = 0;
    previousSource = {};
    previousStartRow = -1;
}

Result DeinterleaverImpl::planTime(DeinterleaverTimePlan& plan) {
    std::optional<U64> cellCount;
    std::optional<U64> mode;
    std::optional<U64> depth;
    std::optional<U64> startRowAttribute;
    std::optional<U64> layer;
    std::optional<U64> blockStart;
    std::optional<U64> enhancedStart;
    DeinterleaverSource source;
    JST_CHECK(ReadAttribute(input, "cellCount", cellCount));
    JST_CHECK(ReadAttribute(input, "plpTimeInterleaving", mode));
    JST_CHECK(ReadAttribute(input, "plpInterleaverDepth", depth));
    JST_CHECK(ReadAttribute(input, "plpInterleaverStartRow", startRowAttribute));
    JST_CHECK(ReadAttribute(input, "plpLayer", layer));
    JST_CHECK(ReadAttribute(input, "plpId", source.plpId));
    JST_CHECK(ReadAttribute(input, "restartCount", source.restartCount));
    if (layer.value_or(0) == 1) {
        JST_CHECK(ReadAttribute(input, "corePlpFecBlockStart", blockStart));
        JST_CHECK(ReadAttribute(input, "plpFecBlockStart", enhancedStart));
        JST_CHECK(ReadAttribute(input, "plpLdmInjectionLevel", source.injectionLevel));
        JST_CHECK(ReadAttribute(input, "corePlpId", source.corePlpId));
    } else {
        JST_CHECK(ReadAttribute(input, "plpFecBlockStart", blockStart));
    }

    plan = {};
    packetState->packetCount.store(0, std::memory_order_relaxed);
    packetState->blockOrigin.store(0, std::memory_order_relaxed);
    packetState->enhancedBlockStart.store(-1, std::memory_order_relaxed);

    const U64 cells = std::min(cellCount.value_or(0), input.size());
    const U64 interleaving = mode.value_or(kNoTimeInterleaving);
    const bool supported = interleaving == kNoTimeInterleaving ||
                           (interleaving == kConvolutionalTimeInterleaving && depth.has_value() &&
                            *depth < kTimeInterleaverRows.size());
    if (!supported) {
        resetTime();
        return Result::SUCCESS;
    }
    if (cells == 0) {
        resetTime();
        return Result::SUCCESS;
    }

    const U64 rows = (interleaving == kNoTimeInterleaving) ? 1 : kTimeInterleaverRows[*depth];
    const U64 startRow = (rows == 1) ? 0 : startRowAttribute.value_or(0) % rows;
    const bool continues = previousRows == rows && previousSource == source &&
                           (previousStartRow < 0 ||
                            startRow == (static_cast<U64>(previousStartRow) + previousCells) % rows);
    if (!continues) {
        resetTime();
    }

    std::optional<I64> localAnchor;
    if (blockStart) {
        localAnchor = BlockStartCell(rows, startRow, *blockStart);
    }
    if (localAnchor && rows == 1 && *localAnchor >= static_cast<I64>(rowLength)) {
        localAnchor.reset();
    }

    if (localAnchor) {
        *localAnchor %= static_cast<I64>(rowLength);
        const I64 absolute = static_cast<I64>(origin) + *localAnchor;
        if (anchored && (absolute - anchor) % static_cast<I64>(rowLength) != 0) {
            resetTime();
        }
        if (!anchored) {
            anchor = static_cast<I64>(origin) + *localAnchor;
            anchored = true;
        }
    }
    if (!anchored) {
        resetTime();
        return Result::SUCCESS;
    }

    plan.cells = cells;
    plan.rows = rows;
    plan.startRow = startRow;
    plan.origin = origin;
    plan.base = static_cast<U64>(anchor) + baseBlock * rowLength;
    plan.baseBlock = baseBlock;

    const U64 consumed = origin + cells;
    const U64 phase = (startRow + rows - origin % rows) % rows;
    while (plan.ready < rowCount) {
        const U64 first = plan.base + plan.ready * rowLength;
        const U64 last = first + rowLength - 1;
        const U64 residue = (phase + last) % rows;
        const U64 back = (residue + 1) % rows;
        const U64 latest = (last >= first + back) ? last - back + rows * (rows - 1) : last + rows * residue;
        if (latest >= consumed) {
            break;
        }
        ++plan.ready;
    }
    baseBlock += plan.ready;

    origin += cells;
    previousCells = cells;
    previousRows = rows;
    previousSource = source;
    previousStartRow = (rows > 1) ? static_cast<I64>(startRow) : -1;
    packetState->packetCount.store(plan.ready, std::memory_order_relaxed);
    packetState->blockOrigin.store(plan.base, std::memory_order_relaxed);
    if (enhancedStart) {
        const std::optional<I64> enhancedCell = BlockStartCell(rows, startRow, *enhancedStart);
        if (enhancedCell) {
            packetState->enhancedBlockStart.store(static_cast<I64>(plan.origin) + *enhancedCell,
                                                  std::memory_order_relaxed);
        }
    }

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
