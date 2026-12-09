#include "module_impl.hh"

#include <array>
#include <cmath>
#include <numbers>

namespace Jetstream::Modules {

namespace {

constexpr U64 kNuc256QuadrantPoints = 64;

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

constexpr std::array<CF32, 4> kAtsc3Qpsk = {{
    {1.0f, 1.0f}, {-1.0f, 1.0f}, {1.0f, -1.0f}, {-1.0f, -1.0f},
}};

constexpr std::array<CF32, 4> kDabQpsk = {{
    {1.0f, 1.0f}, {1.0f, -1.0f}, {-1.0f, 1.0f}, {-1.0f, -1.0f},
}};

bool BitsPerSymbolOf(const std::string& constellation, U64& bitsPerSymbol) {
    if (constellation == "qpsk" || constellation == "atsc3_qpsk" || constellation == "dab_qpsk") {
        bitsPerSymbol = 2;
    } else if (constellation == "16qam") {
        bitsPerSymbol = 4;
    } else if (constellation == "64qam") {
        bitsPerSymbol = 6;
    } else if (constellation == "256qam" || constellation == "256nuc") {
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

void BuildNuc256(CF32* points) {
    for (U64 index = 0; index < kNuc256QuadrantPoints; ++index) {
        const CF32 point = kNuc256Quadrant[index];
        points[index] = point;
        points[kNuc256QuadrantPoints + index] = {-point.real(), point.imag()};
        points[2 * kNuc256QuadrantPoints + index] = {point.real(), -point.imag()};
        points[3 * kNuc256QuadrantPoints + index] = {-point.real(), -point.imag()};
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

    JST_CHECK(constellationCpu.create(DeviceType::CPU, DataType::CF32, {U64{1} << bitsPerSymbol}));
    if (constellation == "256nuc") {
        BuildNuc256(constellationCpu.data<CF32>());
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
