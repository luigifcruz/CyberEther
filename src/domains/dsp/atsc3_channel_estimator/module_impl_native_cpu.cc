#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

#include <pocketfft_hdronly.h>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

using Complex = std::complex<F64>;

F64 WrapPhase(const F64 phase) {
    F64 wrapped = std::fmod(phase + std::numbers::pi, 2.0 * std::numbers::pi);
    if (wrapped < 0.0) {
        wrapped += 2.0 * std::numbers::pi;
    }

    return wrapped - std::numbers::pi;
}

void FitLine(const std::vector<F64>& positions,
             const std::vector<F64>& values,
             const std::vector<F64>& weights,
             const F64 minimumWeight,
             F64& intercept,
             F64& slope) {
    F64 total = 0.0;
    F64 meanPosition = 0.0;
    F64 meanValue = 0.0;
    for (U64 index = 0; index < positions.size(); ++index) {
        const F64 weight = weights[index] * weights[index];
        total += weight;
        meanPosition += weight * positions[index];
        meanValue += weight * values[index];
    }
    meanPosition /= std::max(total, minimumWeight);
    meanValue /= std::max(total, minimumWeight);

    F64 variance = 0.0;
    F64 covariance = 0.0;
    for (U64 index = 0; index < positions.size(); ++index) {
        const F64 weight = weights[index] * weights[index];
        const F64 offset = positions[index] - meanPosition;
        variance += weight * offset * offset;
        covariance += weight * offset * (values[index] - meanValue);
    }

    slope = covariance / std::max(variance, minimumWeight);
    intercept = meanValue - slope * meanPosition;
}

F64 Median(std::vector<F64>& values) {
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());

    return *middle;
}

}  // namespace

struct Atsc3ChannelEstimatorImplNativeCpu : public Atsc3ChannelEstimatorImpl,
                                            public NativeCpuRuntimeContext,
                                            public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;

    Result computeSubmit() override;

 private:
    void interpolate(U64 rangeStart, U64 rangeEnd, std::vector<Complex>& response);
    void smooth(const std::vector<Complex>& response, U64 rangeStart, U64 rangeEnd, I64 windowStart,
                U64 windowLength, std::vector<Complex>& smoothed);
    void estimatePreamble();
    void estimatePayload();
    bool fitSymbol(const SymbolPlan& plan, const std::vector<Complex>& estimates, F64& amplitude, F64& intercept,
                   F64& slope);
    F64 carrierPosition(U32 carrier) const;

    std::vector<Complex> sums;
    std::vector<U32> counts;
    std::vector<Complex> reference;
    std::vector<Complex> linear;
    std::vector<Complex> smoothed;
    std::vector<Complex> bins;
    std::vector<Complex> impulse;
    std::vector<Complex> estimates;
    std::vector<F64> positions;
    std::vector<F64> phases;
    std::vector<F64> unwrapped;
    std::vector<F64> weights;
    std::vector<F64> magnitudes;
    std::vector<F64> residuals;
    std::vector<F64> deviations;
    std::vector<F64> robustWeights;
};

Result Atsc3ChannelEstimatorImplNativeCpu::validate() {
    JST_CHECK(Atsc3ChannelEstimatorImpl::validate());

    if (!inputs().contains("spectra")) {
        return Result::SUCCESS;
    }

    const Tensor& spectraTensor = inputs().at("spectra").tensor;
    if (spectraTensor.validShape() && spectraTensor.size() > 0 && spectraTensor.dtype() != DataType::CF32) {
        JST_ERROR("[MODULE_ATSC3_CHANNEL_ESTIMATOR_NATIVE_CPU] Unsupported 'spectra' data type: {}.",
                  spectraTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result Atsc3ChannelEstimatorImplNativeCpu::create() {
    JST_CHECK(Atsc3ChannelEstimatorImpl::create());

    sums.assign(layout.maximumCarriers, {});
    counts.assign(layout.maximumCarriers, 0);
    reference.assign(layout.maximumCarriers, {});
    linear.assign(layout.maximumCarriers, {});
    smoothed.assign(layout.maximumCarriers, {});
    bins.assign(layout.fftSize, {});
    impulse.assign(layout.fftSize, {});

    writeCellMaps(preambleCellMap.data<U32>(), payloadCellMap.data<U32>());

    std::fill_n(preambleChannel.data<CF32>(), preambleChannel.size(), CF32{1.0f, 0.0f});
    std::fill_n(payloadChannel.data<CF32>(), payloadChannel.size(), CF32{1.0f, 0.0f});
    F32* corrections = symbolCorrection.data<F32>();
    for (U64 row = 0; row < plans.size(); ++row) {
        F32* correction = corrections + row * kCorrectionFields;
        correction[0] = 1.0f;
        correction[1] = 0.0f;
        correction[2] = 0.0f;
        correction[3] = 1.0f;
    }

    return Result::SUCCESS;
}

F64 Atsc3ChannelEstimatorImplNativeCpu::carrierPosition(const U32 carrier) const {
    const F64 carriers = static_cast<F64>(layout.maximumCarriers);

    return (static_cast<F64>(carrier) - 0.5 * (carriers - 1.0)) / carriers;
}

void Atsc3ChannelEstimatorImplNativeCpu::interpolate(const U64 rangeStart,
                                                     const U64 rangeEnd,
                                                     std::vector<Complex>& response) {
    std::fill(response.begin(), response.end(), Complex{});

    U64 previous = rangeEnd;
    for (U64 carrier = rangeStart; carrier < rangeEnd; ++carrier) {
        if (counts[carrier] == 0) {
            continue;
        }

        const Complex value = sums[carrier] / static_cast<F64>(counts[carrier]);
        if (previous == rangeEnd) {
            std::fill(response.begin() + static_cast<std::ptrdiff_t>(rangeStart),
                      response.begin() + static_cast<std::ptrdiff_t>(carrier), value);
        } else {
            const Complex step = (value - response[previous]) / static_cast<F64>(carrier - previous);
            for (U64 index = previous + 1; index < carrier; ++index) {
                response[index] = response[previous] + step * static_cast<F64>(index - previous);
            }
        }
        response[carrier] = value;
        previous = carrier;
    }

    if (previous != rangeEnd) {
        std::fill(response.begin() + static_cast<std::ptrdiff_t>(previous) + 1,
                  response.begin() + static_cast<std::ptrdiff_t>(rangeEnd), response[previous]);
    }
}

void Atsc3ChannelEstimatorImplNativeCpu::smooth(const std::vector<Complex>& response,
                                                const U64 rangeStart,
                                                const U64 rangeEnd,
                                                const I64 windowStart,
                                                const U64 windowLength,
                                                std::vector<Complex>& output) {
    const I64 size = static_cast<I64>(layout.fftSize);
    const I64 center = static_cast<I64>(layout.maximumCarriers - 1) / 2;
    const auto binOf = [size, center](const U64 carrier) {
        return static_cast<U64>(((static_cast<I64>(carrier) - center) % size + size) % size);
    };

    std::fill(bins.begin(), bins.end(), Complex{});
    for (U64 carrier = rangeStart; carrier < rangeEnd; ++carrier) {
        bins[binOf(carrier)] = response[carrier];
    }

    const pocketfft::shape_t shape = {static_cast<std::size_t>(layout.fftSize)};
    const pocketfft::stride_t stride = {static_cast<std::ptrdiff_t>(sizeof(Complex))};
    const pocketfft::shape_t axes = {0};
    pocketfft::c2c(shape, stride, stride, axes, pocketfft::BACKWARD, bins.data(), impulse.data(),
                   1.0 / static_cast<F64>(layout.fftSize));

    std::fill(bins.begin(), bins.end(), Complex{});
    for (I64 delay = windowStart; delay < windowStart + static_cast<I64>(windowLength); ++delay) {
        const U64 index = static_cast<U64>((delay % size + size) % size);
        bins[index] = impulse[index];
    }
    pocketfft::c2c(shape, stride, stride, axes, pocketfft::FORWARD, bins.data(), impulse.data(), 1.0);

    for (U64 carrier = 0; carrier < layout.maximumCarriers; ++carrier) {
        output[carrier] = impulse[binOf(carrier)];
    }
}

void Atsc3ChannelEstimatorImplNativeCpu::estimatePreamble() {
    const CF32* rows = spectra.data<CF32>();

    std::fill(sums.begin(), sums.end(), Complex{});
    std::fill(counts.begin(), counts.end(), 0);
    for (U64 row = 0; row < layout.preambleSymbols; ++row) {
        const SymbolPlan& plan = plans[row];
        const CF32* symbolBins = rows + row * layout.fftSize + activeStart;
        for (U64 pilot = 0; pilot < plan.pilotCarriers.size(); ++pilot) {
            const U32 carrier = plan.pilotCarriers[pilot];
            sums[carrier] += Complex(symbolBins[carrier].real(), symbolBins[carrier].imag()) / plan.pilotValues[pilot];
            ++counts[carrier];
        }
    }

    interpolate(preambleStart, preambleEnd, linear);
    smooth(linear, preambleStart, preambleEnd, preambleWindowStart, preambleWindowLength, smoothed);

    CF32* channel = preambleChannel.data<CF32>();
    for (U64 carrier = 0; carrier < layout.maximumCarriers; ++carrier) {
        channel[carrier] = {static_cast<F32>(smoothed[carrier].real()), static_cast<F32>(smoothed[carrier].imag())};
    }
}

bool Atsc3ChannelEstimatorImplNativeCpu::fitSymbol(const SymbolPlan& plan,
                                                   const std::vector<Complex>& pilotEstimates,
                                                   F64& amplitude,
                                                   F64& intercept,
                                                   F64& slope) {
    const U64 stride = std::max<U64>(1, plan.pilotCarriers.size() / kFitPoints);
    positions.clear();
    phases.clear();
    weights.clear();
    magnitudes.clear();
    for (U64 pilot = 0; pilot < plan.pilotCarriers.size(); pilot += stride) {
        const U32 carrier = plan.pilotCarriers[pilot];
        const Complex response = reference[carrier];
        if (std::abs(response) < kMinimumResponse) {
            continue;
        }

        const Complex ratio = pilotEstimates[pilot] / response;
        positions.push_back(carrierPosition(carrier));
        phases.push_back(std::arg(ratio));
        magnitudes.push_back(std::abs(ratio));
        weights.push_back(plan.pilotAmplitudes[pilot] * std::abs(response));
    }

    if (positions.size() < kMinimumFitPoints) {
        return false;
    }

    unwrapped = phases;
    F64 turns = 0.0;
    for (U64 index = 1; index < phases.size(); ++index) {
        const F64 step = phases[index] - phases[index - 1];
        if (step > std::numbers::pi) {
            turns -= 2.0 * std::numbers::pi;
        } else if (step < -std::numbers::pi) {
            turns += 2.0 * std::numbers::pi;
        }
        unwrapped[index] += turns;
    }
    FitLine(positions, unwrapped, weights, kMinimumWeight, intercept, slope);

    residuals.resize(positions.size());
    deviations.resize(positions.size());
    robustWeights.resize(positions.size());
    for (U64 iteration = 0; iteration < kRobustIterations; ++iteration) {
        for (U64 index = 0; index < positions.size(); ++index) {
            residuals[index] = WrapPhase(phases[index] - intercept - slope * positions[index]);
            deviations[index] = std::fabs(residuals[index]);
        }

        const F64 scale = std::max(kMedianDeviationScale * Median(deviations), kMinimumDeviation);
        for (U64 index = 0; index < positions.size(); ++index) {
            const F64 huber = std::min(1.0, kHuberThreshold * scale / std::max(std::fabs(residuals[index]),
                                                                               kMinimumResidual));
            robustWeights[index] = weights[index] * std::sqrt(huber);
        }

        F64 interceptStep = 0.0;
        F64 slopeStep = 0.0;
        FitLine(positions, residuals, robustWeights, kMinimumWeight, interceptStep, slopeStep);
        intercept += interceptStep;
        slope += slopeStep;
    }

    amplitude = std::max(Median(magnitudes), kMinimumResponse);

    return true;
}

void Atsc3ChannelEstimatorImplNativeCpu::estimatePayload() {
    const CF32* rows = spectra.data<CF32>();
    F32* corrections = symbolCorrection.data<F32>();

    std::fill(sums.begin(), sums.end(), Complex{});
    std::fill(counts.begin(), counts.end(), 0);

    for (U64 symbol = 0; symbol < layout.payloadSymbols; ++symbol) {
        const U64 row = layout.preambleSymbols + symbol;
        const SymbolPlan& plan = plans[row];
        const CF32* symbolBins = rows + row * layout.fftSize + activeStart;

        estimates.resize(plan.pilotCarriers.size());
        for (U64 pilot = 0; pilot < plan.pilotCarriers.size(); ++pilot) {
            const CF32 value = symbolBins[plan.pilotCarriers[pilot]];
            estimates[pilot] = Complex(value.real(), value.imag()) / plan.pilotValues[pilot];
        }

        if (symbol == 0) {
            for (U64 pilot = 0; pilot < plan.pilotCarriers.size(); ++pilot) {
                sums[plan.pilotCarriers[pilot]] = estimates[pilot];
                counts[plan.pilotCarriers[pilot]] = 1;
            }
            interpolate(payloadStart, payloadEnd, reference);
            std::fill(sums.begin(), sums.end(), Complex{});
            std::fill(counts.begin(), counts.end(), 0);
        }

        F64 amplitude = 1.0;
        F64 intercept = 0.0;
        F64 slope = 0.0;
        if (symbol > 0 && !fitSymbol(plan, estimates, amplitude, intercept, slope)) {
            amplitude = 1.0;
            intercept = 0.0;
            slope = 0.0;
        }

        F32* correction = corrections + row * kCorrectionFields;
        correction[0] = static_cast<F32>(amplitude);
        correction[1] = static_cast<F32>(intercept);
        correction[2] = static_cast<F32>(slope);
        correction[3] = 1.0f;

        for (U64 pilot = 0; pilot < plan.pilotCarriers.size(); ++pilot) {
            const U32 carrier = plan.pilotCarriers[pilot];
            sums[carrier] += estimates[pilot] / std::polar(amplitude, intercept + slope * carrierPosition(carrier));
            ++counts[carrier];
        }
    }

    interpolate(payloadStart, payloadEnd, linear);
    smooth(linear, payloadStart, payloadEnd, payloadWindowStart, payloadWindowLength, smoothed);

    CF32* channel = payloadChannel.data<CF32>();
    for (U64 carrier = 0; carrier < layout.maximumCarriers; ++carrier) {
        const Complex value = kPayloadWindowWeight * smoothed[carrier] + (1.0 - kPayloadWindowWeight) * linear[carrier];
        channel[carrier] = {static_cast<F32>(value.real()), static_cast<F32>(value.imag())};
    }
}

Result Atsc3ChannelEstimatorImplNativeCpu::computeSubmit() {
    estimatePreamble();
    estimatePayload();

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(Atsc3ChannelEstimatorImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
