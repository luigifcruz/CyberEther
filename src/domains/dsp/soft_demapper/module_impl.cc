#include "module_impl.hh"

#include <array>
#include <cmath>
#include <numbers>

namespace Jetstream::Modules {

namespace {

constexpr U64 kNuc16QuadrantPoints = 4;
constexpr U64 kNuc64QuadrantPoints = 16;
constexpr U64 kNuc256QuadrantPoints = 64;

constexpr CF32 kNuc16Rate10Of15Quadrant[kNuc16QuadrantPoints] = {
    {0.4487f, 1.1657f}, {1.2080f, 0.5377f}, {0.2213f, 0.4416f}, {0.6186f, 0.2544f},
};

constexpr CF32 kNuc64Rate10Of15Quadrant[kNuc64QuadrantPoints] = {
    {0.1177f, 0.1729f}, {0.1601f, 0.3212f}, {0.1352f, 0.7279f}, {0.3246f, 0.6148f},
    {0.4192f, 0.1179f}, {0.4033f, 0.2421f}, {0.7524f, 0.1581f}, {0.5996f, 0.4330f},
    {0.2902f, 1.4611f}, {0.8180f, 1.2291f}, {0.2036f, 1.0575f}, {0.5641f, 0.8965f},
    {1.4453f, 0.2907f}, {1.2157f, 0.8186f}, {1.0447f, 0.2242f}, {0.8497f, 0.6176f},
};

constexpr CF32 kNuc256Rate2Of15Quadrant[kNuc256QuadrantPoints] = {
    {0.5553f, 1.1262f}, {0.5673f, 1.1336f}, {0.5593f, 1.1204f}, {0.5636f, 1.1321f},
    {0.5525f, 1.1249f}, {0.5637f, 1.1320f}, {0.5598f, 1.1181f}, {0.5659f, 1.1274f},
    {0.5579f, 1.1381f}, {0.5617f, 1.1471f}, {0.5593f, 1.1346f}, {0.5672f, 1.1430f},
    {0.5533f, 1.1355f}, {0.5632f, 1.1421f}, {0.5567f, 1.1325f}, {0.5641f, 1.1363f},
    {1.1309f, 0.5597f}, {1.1405f, 0.5660f}, {1.1348f, 0.5588f}, {1.1491f, 0.5638f},
    {1.1245f, 0.5615f}, {1.1333f, 0.5627f}, {1.1284f, 0.5578f}, {1.1436f, 0.5636f},
    {1.1196f, 0.5620f}, {1.1347f, 0.5665f}, {1.1379f, 0.5611f}, {1.1440f, 0.5638f},
    {1.1221f, 0.5594f}, {1.1318f, 0.5686f}, {1.1302f, 0.5619f}, {1.1386f, 0.5662f},
    {0.3394f, 0.5381f}, {0.3397f, 0.5360f}, {0.3387f, 0.5324f}, {0.3400f, 0.5335f},
    {0.3374f, 0.5306f}, {0.3405f, 0.5343f}, {0.3379f, 0.5324f}, {0.3400f, 0.5317f},
    {0.3397f, 0.5370f}, {0.3400f, 0.5383f}, {0.3381f, 0.5347f}, {0.3382f, 0.5347f},
    {0.3379f, 0.5342f}, {0.3389f, 0.5332f}, {0.3402f, 0.5347f}, {0.3384f, 0.5340f},
    {0.5350f, 0.3394f}, {0.5363f, 0.3397f}, {0.5342f, 0.3389f}, {0.5384f, 0.3380f},
    {0.5329f, 0.3363f}, {0.5330f, 0.3387f}, {0.5311f, 0.3389f}, {0.5332f, 0.3380f},
    {0.5313f, 0.3397f}, {0.5324f, 0.3400f}, {0.5339f, 0.3402f}, {0.5360f, 0.3405f},
    {0.5285f, 0.3397f}, {0.5317f, 0.3379f}, {0.5319f, 0.3381f}, {0.5327f, 0.3395f},
};

constexpr CF32 kNuc256Rate3Of15Quadrant[kNuc256QuadrantPoints] = {
    {0.5229f, 1.1810f}, {0.5384f, 1.1625f}, {0.5148f, 1.1943f}, {0.5288f, 1.1751f},
    {0.4985f, 1.2202f}, {0.5111f, 1.1973f}, {0.4889f, 1.2357f}, {0.5045f, 1.2113f},
    {0.5222f, 1.1817f}, {0.5370f, 1.1640f}, {0.5133f, 1.1950f}, {0.5303f, 1.1751f},
    {0.4971f, 1.2216f}, {0.5126f, 1.1995f}, {0.4882f, 1.2371f}, {0.5045f, 1.2128f},
    {1.1795f, 0.5251f}, {1.1625f, 0.5384f}, {1.1914f, 0.5133f}, {1.1744f, 0.5296f},
    {1.2209f, 0.4993f}, {1.2002f, 0.5148f}, {1.2342f, 0.4882f}, {1.2142f, 0.5052f},
    {1.1803f, 0.5229f}, {1.1640f, 0.5399f}, {1.1921f, 0.5133f}, {1.1758f, 0.5303f},
    {1.2209f, 0.4971f}, {1.2024f, 0.5148f}, {1.2349f, 0.4889f}, {1.2150f, 0.5045f},
    {0.2740f, 0.4771f}, {0.2762f, 0.4801f}, {0.2733f, 0.4757f}, {0.2748f, 0.4779f},
    {0.2703f, 0.4742f}, {0.2725f, 0.4764f}, {0.2696f, 0.4727f}, {0.2718f, 0.4749f},
    {0.2740f, 0.4779f}, {0.2755f, 0.4793f}, {0.2725f, 0.4757f}, {0.2748f, 0.4779f},
    {0.2711f, 0.4734f}, {0.2725f, 0.4764f}, {0.2696f, 0.4720f}, {0.2711f, 0.4742f},
    {0.4771f, 0.2740f}, {0.4786f, 0.2762f}, {0.4764f, 0.2725f}, {0.4771f, 0.2748f},
    {0.4734f, 0.2703f}, {0.4757f, 0.2725f}, {0.4734f, 0.2696f}, {0.4742f, 0.2711f},
    {0.4771f, 0.2740f}, {0.4779f, 0.2762f}, {0.4764f, 0.2725f}, {0.4771f, 0.2748f},
    {0.4742f, 0.2703f}, {0.4749f, 0.2725f}, {0.4734f, 0.2696f}, {0.4749f, 0.2711f},
};

constexpr CF32 kNuc256Rate4Of15Quadrant[kNuc256QuadrantPoints] = {
    {0.2975f, 1.0564f}, {0.5862f, 0.9617f}, {0.2909f, 1.0696f}, {0.5796f, 0.9689f},
    {0.2953f, 1.3357f}, {0.7488f, 1.2365f}, {0.3004f, 1.5114f}, {0.8151f, 1.3816f},
    {0.3004f, 1.0535f}, {0.5847f, 0.9631f}, {0.2931f, 1.0659f}, {0.5825f, 0.9668f},
    {0.2953f, 1.3189f}, {0.7466f, 1.2168f}, {0.2960f, 1.4654f}, {0.8297f, 1.3539f},
    {1.0637f, 0.2960f}, {0.9617f, 0.5811f}, {1.0732f, 0.2931f}, {0.9682f, 0.5818f},
    {1.3619f, 0.2997f}, {1.2249f, 0.7546f}, {1.5427f, 0.3106f}, {1.3969f, 0.8523f},
    {1.0615f, 0.2945f}, {0.9631f, 0.5818f}, {1.0710f, 0.2924f}, {0.9675f, 0.5825f},
    {1.3255f, 0.2975f}, {1.1979f, 0.7495f}, {1.4560f, 0.3040f}, {1.3269f, 0.8414f},
    {0.2493f, 0.5585f}, {0.2960f, 0.5344f}, {0.2450f, 0.5417f}, {0.2873f, 0.5191f},
    {0.2049f, 0.3922f}, {0.2173f, 0.3806f}, {0.1990f, 0.3755f}, {0.2107f, 0.3645f},
    {0.2493f, 0.5599f}, {0.2975f, 0.5351f}, {0.2450f, 0.5439f}, {0.2887f, 0.5213f},
    {0.2056f, 0.3937f}, {0.2187f, 0.3820f}, {0.1998f, 0.3762f}, {0.2122f, 0.3667f},
    {0.5607f, 0.2486f}, {0.5381f, 0.2960f}, {0.5439f, 0.2442f}, {0.5220f, 0.2865f},
    {0.3908f, 0.2049f}, {0.3813f, 0.2173f}, {0.3740f, 0.1998f}, {0.3653f, 0.2100f},
    {0.5643f, 0.2486f}, {0.5410f, 0.2967f}, {0.5475f, 0.2435f}, {0.5257f, 0.2880f},
    {0.3937f, 0.2049f}, {0.3850f, 0.2187f}, {0.3762f, 0.1998f}, {0.3689f, 0.2114f},
};

constexpr CF32 kNuc256Rate5Of15Quadrant[kNuc256QuadrantPoints] = {
    {0.1524f, 0.3087f}, {0.1525f, 0.3087f}, {0.1513f, 0.3043f}, {0.1513f, 0.3043f},
    {0.1682f, 0.3004f}, {0.1682f, 0.3005f}, {0.1663f, 0.2964f}, {0.1663f, 0.2964f},
    {0.1964f, 0.6584f}, {0.1965f, 0.6583f}, {0.1967f, 0.6652f}, {0.1968f, 0.6652f},
    {0.3371f, 0.5987f}, {0.3370f, 0.5987f}, {0.3414f, 0.6039f}, {0.3413f, 0.6039f},
    {0.3087f, 0.1524f}, {0.3087f, 0.1525f}, {0.3043f, 0.1513f}, {0.3043f, 0.1513f},
    {0.3004f, 0.1682f}, {0.3005f, 0.1682f}, {0.2964f, 0.1663f}, {0.2964f, 0.1663f},
    {0.6584f, 0.1964f}, {0.6583f, 0.1965f}, {0.6652f, 0.1967f}, {0.6652f, 0.1968f},
    {0.5987f, 0.3371f}, {0.5987f, 0.3370f}, {0.6039f, 0.3414f}, {0.6039f, 0.3413f},
    {0.3183f, 1.5992f}, {0.3186f, 1.5991f}, {0.2756f, 1.3848f}, {0.2759f, 1.3847f},
    {0.9060f, 1.3557f}, {0.9058f, 1.3559f}, {0.7846f, 1.1739f}, {0.7843f, 1.1741f},
    {0.2257f, 0.9956f}, {0.2259f, 0.9956f}, {0.2276f, 1.0326f}, {0.2278f, 1.0326f},
    {0.5446f, 0.8635f}, {0.5445f, 0.8636f}, {0.5694f, 0.8910f}, {0.5692f, 0.8911f},
    {1.5992f, 0.3183f}, {1.5991f, 0.3186f}, {1.3848f, 0.2756f}, {1.3847f, 0.2759f},
    {1.3557f, 0.9060f}, {1.3559f, 0.9058f}, {1.1739f, 0.7846f}, {1.1741f, 0.7843f},
    {0.9956f, 0.2257f}, {0.9956f, 0.2259f}, {1.0326f, 0.2276f}, {1.0326f, 0.2278f},
    {0.8635f, 0.5446f}, {0.8636f, 0.5445f}, {0.8910f, 0.5694f}, {0.8911f, 0.5692f},
};

constexpr CF32 kNuc256Rate6Of15Quadrant[kNuc256QuadrantPoints] = {
    {0.1430f, 0.3078f}, {0.1430f, 0.3077f}, {0.1413f, 0.3003f}, {0.1414f, 0.3002f},
    {0.1637f, 0.2973f}, {0.1636f, 0.2973f}, {0.1604f, 0.2905f}, {0.1603f, 0.2905f},
    {0.1768f, 0.6686f}, {0.1793f, 0.6679f}, {0.1769f, 0.6707f}, {0.1793f, 0.6700f},
    {0.3506f, 0.5961f}, {0.3484f, 0.5974f}, {0.3523f, 0.5975f}, {0.3501f, 0.5987f},
    {0.3078f, 0.1430f}, {0.3077f, 0.1430f}, {0.3003f, 0.1413f}, {0.3002f, 0.1414f},
    {0.2973f, 0.1637f}, {0.2973f, 0.1636f}, {0.2905f, 0.1604f}, {0.2905f, 0.1603f},
    {0.6686f, 0.1768f}, {0.6679f, 0.1793f}, {0.6707f, 0.1769f}, {0.6700f, 0.1793f},
    {0.5961f, 0.3506f}, {0.5974f, 0.3484f}, {0.5975f, 0.3523f}, {0.5987f, 0.3501f},
    {0.2071f, 1.6690f}, {0.4482f, 1.6210f}, {0.2080f, 1.3641f}, {0.3307f, 1.3397f},
    {1.0341f, 1.3264f}, {0.8297f, 1.4630f}, {0.8178f, 1.1114f}, {0.7138f, 1.1809f},
    {0.1957f, 0.9674f}, {0.2170f, 0.9629f}, {0.1977f, 1.0341f}, {0.2288f, 1.0277f},
    {0.5458f, 0.8224f}, {0.5276f, 0.8342f}, {0.5916f, 0.8709f}, {0.5651f, 0.8883f},
    {1.6690f, 0.2071f}, {1.6210f, 0.4482f}, {1.3641f, 0.2080f}, {1.3397f, 0.3307f},
    {1.3264f, 1.0341f}, {1.4630f, 0.8297f}, {1.1114f, 0.8178f}, {1.1809f, 0.7138f},
    {0.9674f, 0.1957f}, {0.9629f, 0.2170f}, {1.0341f, 0.1977f}, {1.0277f, 0.2288f},
    {0.8224f, 0.5458f}, {0.8342f, 0.5276f}, {0.8709f, 0.5916f}, {0.8883f, 0.5651f},
};

constexpr CF32 kNuc256Rate7Of15Quadrant[kNuc256QuadrantPoints] = {
    {0.1170f, 0.3003f}, {0.1171f, 0.3003f}, {0.1204f, 0.3233f}, {0.1204f, 0.3233f},
    {0.1454f, 0.2877f}, {0.1453f, 0.2877f}, {0.1566f, 0.3074f}, {0.1565f, 0.3074f},
    {0.1427f, 0.6856f}, {0.1562f, 0.6826f}, {0.1422f, 0.6584f}, {0.1529f, 0.6560f},
    {0.3840f, 0.5856f}, {0.3723f, 0.5931f}, {0.3651f, 0.5660f}, {0.3559f, 0.5718f},
    {0.3003f, 0.1170f}, {0.3003f, 0.1171f}, {0.3233f, 0.1204f}, {0.3233f, 0.1204f},
    {0.2877f, 0.1454f}, {0.2877f, 0.1453f}, {0.3074f, 0.1566f}, {0.3074f, 0.1565f},
    {0.6856f, 0.1427f}, {0.6826f, 0.1562f}, {0.6584f, 0.1422f}, {0.6560f, 0.1529f},
    {0.5856f, 0.3840f}, {0.5931f, 0.3723f}, {0.5660f, 0.3651f}, {0.5718f, 0.3559f},
    {0.1683f, 1.7041f}, {0.4972f, 1.6386f}, {0.1495f, 1.3560f}, {0.3814f, 1.3099f},
    {1.0862f, 1.3238f}, {0.8074f, 1.5101f}, {0.8534f, 1.0644f}, {0.6568f, 1.1958f},
    {0.1552f, 0.9481f}, {0.2200f, 0.9352f}, {0.1577f, 1.0449f}, {0.2548f, 1.0255f},
    {0.5609f, 0.7800f}, {0.5060f, 0.8167f}, {0.6276f, 0.8501f}, {0.5452f, 0.9052f},
    {1.7041f, 0.1683f}, {1.6386f, 0.4972f}, {1.3560f, 0.1495f}, {1.3099f, 0.3814f},
    {1.3238f, 1.0862f}, {1.5101f, 0.8074f}, {1.0644f, 0.8534f}, {1.1958f, 0.6568f},
    {0.9481f, 0.1552f}, {0.9352f, 0.2200f}, {1.0449f, 0.1577f}, {1.0255f, 0.2548f},
    {0.7800f, 0.5609f}, {0.8167f, 0.5060f}, {0.8501f, 0.6276f}, {0.9052f, 0.5452f},
};

constexpr CF32 kNuc256Rate8Of15Quadrant[kNuc256QuadrantPoints] = {
    {0.0995f, 0.2435f}, {0.0996f, 0.2434f}, {0.1169f, 0.3886f}, {0.1179f, 0.3883f},
    {0.1192f, 0.2345f}, {0.1192f, 0.2345f}, {0.1953f, 0.3558f}, {0.1944f, 0.3563f},
    {0.1293f, 0.7217f}, {0.1616f, 0.7151f}, {0.1287f, 0.6355f}, {0.1456f, 0.6318f},
    {0.4191f, 0.6016f}, {0.3916f, 0.6198f}, {0.3585f, 0.5403f}, {0.3439f, 0.5497f},
    {0.2435f, 0.0995f}, {0.2434f, 0.0996f}, {0.3886f, 0.1169f}, {0.3883f, 0.1179f},
    {0.2345f, 0.1192f}, {0.2345f, 0.1192f}, {0.3558f, 0.1953f}, {0.3563f, 0.1944f},
    {0.7217f, 0.1293f}, {0.7151f, 0.1616f}, {0.6355f, 0.1287f}, {0.6318f, 0.1456f},
    {0.6016f, 0.4191f}, {0.6198f, 0.3916f}, {0.5403f, 0.3585f}, {0.5497f, 0.3439f},
    {0.1665f, 1.6859f}, {0.4919f, 1.6211f}, {0.1360f, 1.3498f}, {0.3914f, 1.2989f},
    {1.0746f, 1.3096f}, {0.7987f, 1.4940f}, {0.8585f, 1.0504f}, {0.6419f, 1.1951f},
    {0.1334f, 0.9483f}, {0.2402f, 0.9271f}, {0.1323f, 1.0786f}, {0.2910f, 1.0470f},
    {0.5764f, 0.7648f}, {0.4860f, 0.8252f}, {0.6693f, 0.8561f}, {0.5348f, 0.9459f},
    {1.6859f, 0.1665f}, {1.6211f, 0.4919f}, {1.3498f, 0.1360f}, {1.2989f, 0.3914f},
    {1.3096f, 1.0746f}, {1.4940f, 0.7987f}, {1.0504f, 0.8585f}, {1.1951f, 0.6419f},
    {0.9483f, 0.1334f}, {0.9271f, 0.2402f}, {1.0786f, 0.1323f}, {1.0470f, 0.2910f},
    {0.7648f, 0.5764f}, {0.8252f, 0.4860f}, {0.8561f, 0.6693f}, {0.9459f, 0.5348f},
};

constexpr CF32 kNuc256Rate9Of15Quadrant[kNuc256QuadrantPoints] = {
    {0.0899f, 0.1337f}, {0.0910f, 0.1377f}, {0.0873f, 0.3862f}, {0.0883f, 0.3873f},
    {0.1115f, 0.1442f}, {0.1135f, 0.1472f}, {0.2067f, 0.3591f}, {0.1975f, 0.3621f},
    {0.1048f, 0.7533f}, {0.1770f, 0.7412f}, {0.1022f, 0.5904f}, {0.1191f, 0.5890f},
    {0.4264f, 0.6230f}, {0.3650f, 0.6689f}, {0.3254f, 0.5153f}, {0.2959f, 0.5302f},
    {0.3256f, 0.0768f}, {0.3266f, 0.0870f}, {0.4721f, 0.0994f}, {0.4721f, 0.1206f},
    {0.2927f, 0.1267f}, {0.2947f, 0.1296f}, {0.3823f, 0.2592f}, {0.3944f, 0.2521f},
    {0.7755f, 0.1118f}, {0.7513f, 0.2154f}, {0.6591f, 0.1033f}, {0.6446f, 0.1737f},
    {0.5906f, 0.4930f}, {0.6538f, 0.4155f}, {0.4981f, 0.3921f}, {0.5373f, 0.3586f},
    {0.1630f, 1.6621f}, {0.4720f, 1.5898f}, {0.1268f, 1.3488f}, {0.3752f, 1.2961f},
    {1.0398f, 1.2991f}, {0.7733f, 1.4772f}, {0.8380f, 1.0552f}, {0.6242f, 1.2081f},
    {0.1103f, 0.9397f}, {0.2415f, 0.9155f}, {0.1118f, 1.1163f}, {0.3079f, 1.0866f},
    {0.5647f, 0.7638f}, {0.4385f, 0.8433f}, {0.6846f, 0.8841f}, {0.5165f, 1.0034f},
    {1.6489f, 0.1630f}, {1.5848f, 0.4983f}, {1.3437f, 0.1389f}, {1.2850f, 0.4025f},
    {1.2728f, 1.0661f}, {1.4509f, 0.7925f}, {1.0249f, 0.8794f}, {1.1758f, 0.6545f},
    {0.9629f, 0.1113f}, {0.9226f, 0.2849f}, {1.1062f, 0.1118f}, {1.0674f, 0.3393f},
    {0.7234f, 0.6223f}, {0.8211f, 0.4860f}, {0.8457f, 0.7260f}, {0.9640f, 0.5518f},
};

constexpr CF32 kNuc256Quadrant[kNuc256QuadrantPoints] = {
    {0.0754f, 0.2310f}, {0.0768f, 0.2305f}, {0.0924f, 0.4136f}, {0.1043f, 0.4125f},
    {0.0829f, 0.1135f}, {0.0836f, 0.1149f}, {0.2682f, 0.3856f}, {0.2531f, 0.3906f},
    {0.0836f, 0.7817f}, {0.2052f, 0.7608f}, {0.0838f, 0.6034f}, {0.1394f, 0.5961f},
    {0.4861f, 0.6331f}, {0.3661f, 0.7034f}, {0.3732f, 0.5159f}, {0.3095f, 0.5511f},
    {0.3030f, 0.0811f}, {0.3017f, 0.0853f}, {0.4758f, 0.0932f}, {0.4676f, 0.1242f},
    {0.2425f, 0.1081f}, {0.2447f, 0.1115f}, {0.3837f, 0.2813f}, {0.3959f, 0.2642f},
    {0.7929f, 0.0859f}, {0.7652f, 0.2324f}, {0.6365f, 0.0872f}, {0.6207f, 0.1757f},
    {0.6149f, 0.5145f}, {0.6987f, 0.3934f}, {0.5063f, 0.4029f}, {0.5526f, 0.3356f},
    {0.1598f, 1.6262f}, {0.4733f, 1.5637f}, {0.1307f, 1.3502f}, {0.3877f, 1.2983f},
    {1.0328f, 1.2617f}, {0.7675f, 1.4398f}, {0.8496f, 1.0508f}, {0.6297f, 1.1967f},
    {0.0910f, 0.9531f}, {0.2649f, 0.9198f}, {0.1080f, 1.1340f}, {0.3214f, 1.0926f},
    {0.5941f, 0.7527f}, {0.4371f, 0.8528f}, {0.7093f, 0.8880f}, {0.5235f, 1.0090f},
    {1.6180f, 0.1602f}, {1.5540f, 0.4734f}, {1.3411f, 0.1336f}, {1.2883f, 0.3955f},
    {1.2561f, 1.0337f}, {1.4311f, 0.7676f}, {1.0362f, 0.8626f}, {1.1845f, 0.6419f},
    {0.9546f, 0.0957f}, {0.9163f, 0.2834f}, {1.1282f, 0.1128f}, {1.0838f, 0.3340f},
    {0.7329f, 0.6204f}, {0.8428f, 0.4615f}, {0.8680f, 0.7295f}, {0.9959f, 0.5426f},
};

constexpr CF32 kNuc256Rate11Of15Quadrant[kNuc256QuadrantPoints] = {
    {0.0593f, 0.2193f}, {0.0690f, 0.3047f}, {0.0663f, 0.4879f}, {0.1151f, 0.4474f},
    {0.1689f, 0.2163f}, {0.1971f, 0.2525f}, {0.3096f, 0.3796f}, {0.2489f, 0.3933f},
    {0.0790f, 0.7970f}, {0.2340f, 0.7710f}, {0.0723f, 0.6395f}, {0.1896f, 0.6163f},
    {0.5090f, 0.6272f}, {0.3787f, 0.7126f}, {0.4079f, 0.5049f}, {0.3088f, 0.5677f},
    {0.0675f, 0.0626f}, {0.3475f, 0.0595f}, {0.5482f, 0.0626f}, {0.4784f, 0.1124f},
    {0.1674f, 0.0751f}, {0.2856f, 0.1132f}, {0.4134f, 0.3028f}, {0.4235f, 0.2289f},
    {0.8258f, 0.0840f}, {0.7936f, 0.2483f}, {0.6788f, 0.0783f}, {0.6501f, 0.2025f},
    {0.6246f, 0.5211f}, {0.7241f, 0.3961f}, {0.5144f, 0.4089f}, {0.5918f, 0.3146f},
    {0.1631f, 1.5801f}, {0.4806f, 1.5133f}, {0.1260f, 1.3365f}, {0.3750f, 1.2897f},
    {1.0324f, 1.2029f}, {0.7737f, 1.3837f}, {0.8350f, 1.0529f}, {0.6147f, 1.1949f},
    {0.0929f, 0.9596f}, {0.2768f, 0.9260f}, {0.1095f, 1.1349f}, {0.3250f, 1.0941f},
    {0.6086f, 0.7556f}, {0.4514f, 0.8566f}, {0.7161f, 0.8933f}, {0.5294f, 1.0121f},
    {1.5809f, 0.1471f}, {1.5253f, 0.4385f}, {1.3380f, 0.1363f}, {1.2837f, 0.4026f},
    {1.2476f, 0.9785f}, {1.4137f, 0.7196f}, {1.0246f, 0.8681f}, {1.1771f, 0.6494f},
    {0.9782f, 0.0985f}, {0.9383f, 0.2922f}, {1.1455f, 0.1158f}, {1.0972f, 0.3418f},
    {0.7446f, 0.6273f}, {0.8573f, 0.4721f}, {0.8767f, 0.7377f}, {1.0059f, 0.5518f},
};

constexpr std::array<CF32, 4> kAtsc3Qpsk = {{
    {1.0f, 1.0f}, {-1.0f, 1.0f}, {1.0f, -1.0f}, {-1.0f, -1.0f},
}};

constexpr std::array<CF32, 4> kDabQpsk = {{
    {1.0f, 1.0f}, {1.0f, -1.0f}, {-1.0f, 1.0f}, {-1.0f, -1.0f},
}};

struct NucTable {
    const char* name;
    const CF32* quadrant;
    U64 bitsPerSymbol;
};

constexpr std::array<NucTable, 12> kNucTables = {{
    {"16nuc_10_15", kNuc16Rate10Of15Quadrant, 4},
    {"64nuc_10_15", kNuc64Rate10Of15Quadrant, 6},
    {"256nuc_2_15", kNuc256Rate2Of15Quadrant, 8},
    {"256nuc_3_15", kNuc256Rate3Of15Quadrant, 8},
    {"256nuc_4_15", kNuc256Rate4Of15Quadrant, 8},
    {"256nuc_5_15", kNuc256Rate5Of15Quadrant, 8},
    {"256nuc_6_15", kNuc256Rate6Of15Quadrant, 8},
    {"256nuc_7_15", kNuc256Rate7Of15Quadrant, 8},
    {"256nuc_8_15", kNuc256Rate8Of15Quadrant, 8},
    {"256nuc_9_15", kNuc256Rate9Of15Quadrant, 8},
    {"256nuc", kNuc256Quadrant, 8},
    {"256nuc_11_15", kNuc256Rate11Of15Quadrant, 8},
}};

const NucTable* FindNuc(const std::string& constellation) {
    for (const auto& entry : kNucTables) {
        if (constellation == entry.name) {
            return &entry;
        }
    }

    return nullptr;
}

struct Dvbs2Constellation {
    const char* name;
    U64 bits;
    F32 middleRatio;
    F32 outerRatio;
};

constexpr std::array<Dvbs2Constellation, 13> kDvbs2Constellations{{
    {"dvbs2_qpsk", 2, 0.0f, 1.0f},
    {"dvbs2_8psk", 3, 0.0f, 1.0f},
    {"dvbs2_16apsk_2_3", 4, 0.0f, 3.15f},
    {"dvbs2_16apsk_3_4", 4, 0.0f, 2.85f},
    {"dvbs2_16apsk_4_5", 4, 0.0f, 2.75f},
    {"dvbs2_16apsk_5_6", 4, 0.0f, 2.70f},
    {"dvbs2_16apsk_8_9", 4, 0.0f, 2.60f},
    {"dvbs2_16apsk_9_10", 4, 0.0f, 2.57f},
    {"dvbs2_32apsk_3_4", 5, 2.84f, 5.27f},
    {"dvbs2_32apsk_4_5", 5, 2.72f, 4.87f},
    {"dvbs2_32apsk_5_6", 5, 2.64f, 4.64f},
    {"dvbs2_32apsk_8_9", 5, 2.54f, 4.33f},
    {"dvbs2_32apsk_9_10", 5, 2.53f, 4.30f},
}};

const Dvbs2Constellation* FindDvbs2(const std::string& name) {
    for (const auto& constellation : kDvbs2Constellations) {
        if (name == constellation.name) {
            return &constellation;
        }
    }

    return nullptr;
}

template<std::size_t N>
void BuildRing(const std::array<U64, N>& labels, const F32 radius, const F32 phase, CF32* points) {
    constexpr F32 step = 2.0f * std::numbers::pi_v<F32> / N;
    for (U64 index = 0; index < N; ++index) {
        points[labels[index]] = std::polar(radius, phase + step * static_cast<F32>(index));
    }
}

void BuildDvbs2(const Dvbs2Constellation& constellation, CF32* points) {
    // ETSI EN 302 307-1 V1.4.1, figures 9-12 and tables 9-10.
    constexpr F32 quarterPi = std::numbers::pi_v<F32> / 4.0f;
    constexpr F32 twelfthPi = std::numbers::pi_v<F32> / 12.0f;
    if (constellation.bits == 2) {
        BuildRing(std::array<U64, 4>{0, 2, 3, 1}, 1.0f, quarterPi, points);
    } else if (constellation.bits == 3) {
        BuildRing(std::array<U64, 8>{1, 0, 4, 6, 2, 3, 7, 5}, 1.0f, 0.0f, points);
    } else if (constellation.bits == 4) {
        const F32 ratio = constellation.outerRatio;
        const F32 inner = 2.0f / std::sqrt(1.0f + 3.0f * ratio * ratio);
        BuildRing(std::array<U64, 4>{12, 14, 15, 13}, inner, quarterPi, points);
        BuildRing(std::array<U64, 12>{4, 0, 8, 10, 2, 6, 7, 3, 11, 9, 1, 5},
                  inner * ratio, twelfthPi, points);
    } else {
        const F32 middle = constellation.middleRatio;
        const F32 outer = constellation.outerRatio;
        const F32 inner = std::sqrt(8.0f / (1.0f + 3.0f * middle * middle + 4.0f * outer * outer));
        BuildRing(std::array<U64, 4>{17, 21, 23, 19}, inner, quarterPi, points);
        BuildRing(std::array<U64, 12>{16, 0, 1, 5, 4, 20, 22, 6, 7, 3, 2, 18},
                  inner * middle, twelfthPi, points);
        BuildRing(std::array<U64, 16>{24, 8, 25, 9, 13, 29, 12, 28, 30, 14, 31, 15, 11, 27, 10, 26},
                  inner * outer, 0.0f, points);
    }
}

bool BitsPerSymbolOf(const std::string& constellation, U64& bitsPerSymbol) {
    if (const NucTable* nuc = FindNuc(constellation)) {
        bitsPerSymbol = nuc->bitsPerSymbol;
        return true;
    }
    if (const auto* dvbs2 = FindDvbs2(constellation)) {
        bitsPerSymbol = dvbs2->bits;
        return true;
    }

    if (constellation == "qpsk" || constellation == "atsc3_qpsk" || constellation == "dab_qpsk") {
        bitsPerSymbol = 2;
    } else if (constellation == "16qam") {
        bitsPerSymbol = 4;
    } else if (constellation == "64qam") {
        bitsPerSymbol = 6;
    } else if (constellation == "256qam") {
        bitsPerSymbol = 8;
    } else {
        return false;
    }

    return true;
}

F32 GrayToAmplitude(const U64 gray, const U64 levels) {
    U64 binary = 0;
    for (U64 mask = gray; mask > 0; mask >>= 1) {
        binary ^= mask;
    }

    return static_cast<F32>(2 * static_cast<I64>(binary) - static_cast<I64>(levels - 1));
}

void BuildSquareQam(const U64 bitsPerSymbol, CF32* points) {
    const U64 bitsPerAxis = bitsPerSymbol / 2;
    const U64 levels = U64{1} << bitsPerAxis;
    const U64 pointCount = levels * levels;

    F64 energy = 0.0;
    for (U64 index = 0; index < pointCount; ++index) {
        const F32 real = GrayToAmplitude((index >> bitsPerAxis) & (levels - 1), levels);
        const F32 imag = GrayToAmplitude(index & (levels - 1), levels);
        points[index] = {real, imag};
        energy += static_cast<F64>(real * real + imag * imag);
    }

    const F32 scale = 1.0f / static_cast<F32>(std::sqrt(energy / static_cast<F64>(pointCount)));
    for (U64 index = 0; index < pointCount; ++index) {
        points[index] *= scale;
    }
}

void BuildNuc(const CF32* quadrant, const U64 quadrantPoints, CF32* points) {
    for (U64 index = 0; index < quadrantPoints; ++index) {
        const CF32 point = quadrant[index];
        points[index] = point;
        points[quadrantPoints + index] = {-point.real(), point.imag()};
        points[2 * quadrantPoints + index] = {point.real(), -point.imag()};
        points[3 * quadrantPoints + index] = {-point.real(), -point.imag()};
    }
}

}  // namespace

Result SoftDemapperImpl::validate() {
    const auto& config = *candidate();

    if (!BitsPerSymbolOf(config.constellation, validatedBitsPerSymbol)) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER] Unsupported constellation '{}'.", config.constellation);
        return Result::ERROR;
    }

    if (!std::isfinite(config.noiseFactor) || config.noiseFactor <= 0.0f) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER] Noise factor must be finite and positive ({}).",
                  config.noiseFactor);
        return Result::ERROR;
    }

    if (!std::isfinite(config.noiseVariance) || config.noiseVariance < 0.0f) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER] Noise variance must be finite and not negative ({}).",
                  config.noiseVariance);
        return Result::ERROR;
    }

    if (!std::isfinite(config.reliabilityExponent) || config.reliabilityExponent < 0.0f) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER] Reliability exponent must be finite and not negative ({}).",
                  config.reliabilityExponent);
        return Result::ERROR;
    }

    if (!std::isfinite(config.llrClip) || config.llrClip <= 0.0f) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER] LLR clip must be finite and positive ({}).", config.llrClip);
        return Result::ERROR;
    }

    if (!inputs().contains("cells")) {
        return Result::SUCCESS;
    }

    const Tensor& cellsTensor = inputs().at("cells").tensor;
    if (!cellsTensor.validShape() || cellsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (cellsTensor.rank() == 0) {
        JST_ERROR("[MODULE_SOFT_DEMAPPER] Input 'cells' must have at least one axis.");
        return Result::ERROR;
    }

    if (inputs().contains("reliability")) {
        const Tensor& reliabilityTensor = inputs().at("reliability").tensor;
        if (reliabilityTensor.validShape() && reliabilityTensor.size() > 0 &&
            reliabilityTensor.shape() != cellsTensor.shape()) {
            JST_ERROR("[MODULE_SOFT_DEMAPPER] Input 'reliability' shape {} must match 'cells' shape {}.",
                      reliabilityTensor.shape(), cellsTensor.shape());
            return Result::ERROR;
        }
    }

    return Result::SUCCESS;
}

Result SoftDemapperImpl::define() {
    JST_CHECK(defineTaint(Module::Taint::STATELESS));

    JST_CHECK(defineInterfaceInput("cells"));
    if (inputs().contains("reliability")) {
        JST_CHECK(defineInterfaceInput("reliability"));
    }
    JST_CHECK(defineInterfaceOutput("llrs"));

    return Result::SUCCESS;
}

Result SoftDemapperImpl::create() {
    cells = inputs().at("cells").tensor;
    bitsPerSymbol = validatedBitsPerSymbol;
    cellsPerBlock = cells.shape(cells.rank() - 1);
    groupedBits = constellation == "dab_qpsk";
    batchCount = cells.size() / cellsPerBlock;

    hasReliability = inputs().contains("reliability") && inputs().at("reliability").tensor.size() > 0;
    if (hasReliability) {
        reliability = inputs().at("reliability").tensor;
    }

    const NucTable* nuc = FindNuc(constellation);
    nuc256 = (nuc != nullptr && nuc->bitsPerSymbol == 8);

    JST_CHECK(constellationCpu.create(DeviceType::CPU, DataType::CF32, {U64{1} << bitsPerSymbol}));
    if (nuc != nullptr) {
        BuildNuc(nuc->quadrant, U64{1} << (bitsPerSymbol - 2), constellationCpu.data<CF32>());
    } else if (const auto* dvbs2 = FindDvbs2(constellation)) {
        BuildDvbs2(*dvbs2, constellationCpu.data<CF32>());
    } else if (constellation == "atsc3_qpsk") {
        for (U64 index = 0; index < kAtsc3Qpsk.size(); ++index) {
            constellationCpu.data<CF32>()[index] = kAtsc3Qpsk[index] / std::numbers::sqrt2_v<F32>;
        }
    } else if (constellation == "dab_qpsk") {
        for (U64 index = 0; index < kDabQpsk.size(); ++index) {
            constellationCpu.data<CF32>()[index] = kDabQpsk[index] / std::numbers::sqrt2_v<F32>;
        }
    } else {
        BuildSquareQam(bitsPerSymbol, constellationCpu.data<CF32>());
    }

    Shape outputShape = cells.shape();
    outputShape.back() = cellsPerBlock * bitsPerSymbol;
    JST_CHECK(llrs.create(device(), DataType::F32, outputShape));
    JST_CHECK(llrs.propagateAttributes(cells));
    outputs()["llrs"].produced(name(), "llrs", llrs);

    return Result::SUCCESS;
}

}  // namespace Jetstream::Modules
