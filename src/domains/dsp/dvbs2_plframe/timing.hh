#ifndef JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_TIMING_HH
#define JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_TIMING_HH

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <span>
#include <vector>

#include "jetstream/types.hh"

namespace Jetstream::detail::dvbs2 {

class Timing {
 public:
    enum class Filter {
        Polyphase,
        Linear,
    };

    struct Symbol {
        CF32 value;
        F64 sample;
    };

    // samplesPerSymbol >= 2, with finite positive bandwidth and roll-off.
    Timing(F64 samplesPerSymbol, F64 rolloff, Filter filter = Filter::Polyphase)
        : nominal(samplesPerSymbol), period(samplesPerSymbol),
          radius(static_cast<U64>(std::ceil(kHalfSpan * samplesPerSymbol))),
          width(2 * radius + 1), phases(filter == Filter::Polyphase ? kPhases : 1),
          bank(phases * width), history(width + 1) {
        for (U64 phase = 0; phase < phases; ++phase) {
            const F64 delay = static_cast<F64>(phase) / phases;
            F64 sum = 0;
            for (U64 i = 0; i < width; ++i) {
                const F64 t = (static_cast<F64>(i) - radius - delay) / nominal;
                const F64 coefficient = Pulse(t, rolloff);
                bank[phase * width + i] = static_cast<F32>(coefficient);
                sum += coefficient;
            }
            for (U64 i = 0; i < width; ++i) {
                bank[phase * width + i] /= static_cast<F32>(sum);
            }
        }
    }

    template<typename Emit>
    void push(std::span<const CF32> input, Emit&& emit) {
        for (const CF32 sample : input) {
            history[samples % history.size()] = sample;
            ++samples;
            while (static_cast<U64>(next) + radius + 1 < samples) {
                const F64 time = next;
                const CF32 value = interpolate(time);
                next += period * 0.5;
                if (midpoint) {
                    middle = value;
                } else {
                    if (hasPrevious) {
                        const F32 energy = std::norm(value) + std::norm(previous);
                        if (energy > kMinEnergy) {
                            const F64 error = std::clamp(static_cast<F64>(2.0f *
                                ((value - previous) * std::conj(middle)).real() / energy), -1.0, 1.0);
                            period = std::clamp(period - kIntegral * nominal * error,
                                                nominal * (1.0 - kMaxDrift), nominal * (1.0 + kMaxDrift));
                            next -= kProportional * nominal * error;
                        }
                    }
                    previous = value;
                    hasPrevious = true;
                    emit(Symbol{value, time});
                }
                midpoint = !midpoint;
            }
        }
    }

    void reset() {
        period = nominal;
        samples = 0;
        next = 0;
        midpoint = false;
        hasPrevious = false;
    }

 private:
    static constexpr U64 kPhases = 64;
    static constexpr F64 kHalfSpan = 6.0;
    static constexpr F64 kIntegral = 0.000015;
    static constexpr F64 kProportional = 0.009;
    static constexpr F64 kMaxDrift = 0.015;
    static constexpr F32 kMinEnergy = 1e-10f;

    static F64 Pulse(F64 t, F64 rolloff) {
        constexpr F64 pi = std::numbers::pi_v<F64>;
        if (std::abs(t) < 1e-10) {
            return 1.0 + rolloff * (4.0 / pi - 1.0);
        }
        const F64 u = 4.0 * rolloff * t;
        if (std::abs(std::abs(u) - 1.0) < 1e-10) {
            const F64 angle = pi / (4.0 * rolloff);
            return rolloff / std::numbers::sqrt2_v<F64> *
                   ((1.0 + 2.0 / pi) * std::sin(angle) + (1.0 - 2.0 / pi) * std::cos(angle));
        }
        return (std::sin(pi * t * (1.0 - rolloff)) + u * std::cos(pi * t * (1.0 + rolloff))) /
               (pi * t * (1.0 - u * u));
    }

    CF32 dot(U64 center, U64 phase) const {
        CF32 result{};
        const U64 start = center < radius ? radius - center : 0;
        const U64 head = (center + start - radius) % history.size();
        const U64 count = width - start;
        const U64 contiguous = std::min(count, history.size() - head);
        const F32* weights = bank.data() + phase * width + start;
        const CF32* values = history.data();
        for (U64 i = 0; i < contiguous; ++i) {
            result += values[head + i] * weights[i];
        }
        for (U64 i = contiguous; i < count; ++i) {
            result += values[i - contiguous] * weights[i];
        }
        return result;
    }

    CF32 interpolate(F64 time) const {
        const U64 index = static_cast<U64>(time);
        const F64 fraction = time - static_cast<F64>(index);
        if (phases == 1) {
            const F32 mix = static_cast<F32>(fraction);
            return (1.0f - mix) * dot(index, 0) + mix * dot(index + 1, 0);
        }
        const U64 phase = static_cast<U64>(std::round(fraction * phases));
        return dot(index + phase / phases, phase % phases);
    }

    const F64 nominal;
    F64 period;
    const U64 radius;
    const U64 width;
    const U64 phases;
    std::vector<F32> bank;
    std::vector<CF32> history;
    U64 samples = 0;
    F64 next = 0;
    bool midpoint = false;
    bool hasPrevious = false;
    CF32 previous{};
    CF32 middle{};
};

}  // namespace Jetstream::detail::dvbs2

#endif  // JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_TIMING_HH
