#ifndef JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_PHYSICAL_HH
#define JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_PHYSICAL_HH

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <span>

#include "jetstream/detail/dvbs2_profile.hh"

namespace Jetstream::detail::dvbs2 {

class Physical {
 public:
    static constexpr U64 kGoldPeriod = (U64{1} << 18) - 1;
    static constexpr U64 kDummySymbols = 36 * kSlotSymbols;

    struct Header {
        std::optional<Profile> profile;
        U64 symbol;
        F64 sample;
        F32 phase;
        F32 radiansPerSymbol;
        F64 samplesPerSymbol;
        F32 amplitude;
        F32 frequencyDeviation;
        F32 residualPower;
    };

    struct Frame {
        Header header;
        std::span<const CF32> cells;
        bool locked;
        F64 lastSample;
    };

    explicit Physical(U64 goldCode = 0) : initialGold(goldCode) {}

    void reset() {
        received = 0;
        differentialSof = 0;
        differentialPls = 0;
        nextHeaderEnd = kSearch;
        tracking = false;
        locked = false;
        payloadLeft = cellCount = 0;
        latest.reset();
    }

    const std::optional<Header>& latestHeader() const { return latest; }

    template<typename Emit, typename Lost>
    void push(CF32 value, F64 sample, Emit&& emit, Lost&& lost) {
        const U64 index = received++;
        history[index % history.size()] = value;
        sampleHistory[index % history.size()] = sample;
        const CF32 differential = value * std::conj(previous);
        previous = value;
        differentialSof = (differentialSof << 1) | static_cast<U32>(differentialPls >> 63);
        differentialPls = (differentialPls << 1) | static_cast<U64>(differential.imag() < 0);

        if (payloadLeft != 0) {
            --payloadLeft;
            if (current.profile) {
                const CF32 cell = descramble(value, gold.next()) * inverseAmplitude;
                const CF32 corrected = cell * oscillator;
                const U64 position = index - current.symbol;
                CF32 direct{};
                if (current.profile->pilots) {
                    direct = cell * pilotOscillator;
                    pilotOscillator *= pilotStep;
                    if (payloadLeft % kOscillatorNormalize == 0) {
                        pilotOscillator /= std::abs(pilotOscillator);
                    }
                }
                if (pilotLeft != 0) {
                    oscillator *= step;
                    pilotSum += corrected;
                    directPilotSum += direct;
                    if (--pilotLeft == 0) {
                        completePilot(position);
                    }
                } else {
                    trackPhase(corrected);
                    if (current.profile->pilots) {
                        directCells[cellCount - pendingCells] = direct;
                    }
                    cells[cellCount++] = corrected;
                    if (current.profile->pilots && payloadLeft != 0 && cellCount % kPilotInterval == 0) {
                        pilotLeft = kPilotBlockSymbols;
                        step = std::polar(1.0f, -trackedFrequency);
                    }
                }
            }
            if (payloadLeft == 0) {
                if (current.profile && current.profile->pilots) {
                    selectSegment(0.0f, directSlope, 0.0f, directSlope);
                }
                emit(Frame{current, std::span(cells).first(cellCount), locked, sample});
            }
            return;
        }

        constexpr U64 kTrackingWindow = 2;
        if (index < kSlotSymbols - 1 || (nextHeaderEnd != kSearch && index + kTrackingWindow < nextHeaderEnd)) {
            return;
        }
        const U64 first = received - kSlotSymbols;
        const U32 endMarker = differentialSof & kSofMask;
        if (nextHeaderEnd == kSearch && std::popcount(endMarker ^ SofDifferential()) > kMaxSofErrors) {
            return;
        }
        const auto decoded = decode(first);
        if (!decoded) {
            if (tracking && index >= nextHeaderEnd + kTrackingWindow) {
                lost();
                tracking = locked = false;
                nextHeaderEnd = kSearch;
            }
            return;
        }

        const F32 pilotFrequency = pilotNominalFrequency + pilotSlopePrediction();
        const F32 pilotAlias = 2 * std::numbers::pi_v<F32> / (kPilotInterval + kPilotBlockSymbols);
        const bool hasPilotFrequency = tracking && index == nextHeaderEnd && current.profile &&
                                       current.profile->pilots && pilotPosition > kSlotSymbols &&
                                       std::abs(pilotFrequency - decoded->radiansPerSymbol) <
                                           std::max(pilotAlias / 2, 2 * decoded->frequencyDeviation);
        current = *decoded;
        latest = current;
        locked = tracking && index == nextHeaderEnd;
        if (tracking && !locked) {
            lost();
        }
        tracking = true;
        gold = initialGold;
        cellCount = pilotLeft = 0;
        payloadLeft = current.profile ? current.profile->physicalSymbols() - kSlotSymbols : kDummySymbols;
        nextHeaderEnd = index + payloadLeft + kSlotSymbols;
        trackedFrequency = hasPilotFrequency ? pilotFrequency : current.radiansPerSymbol;
        const F32 headerCenter = (kSlotSymbols - 1) * 0.5f;
        const F32 centerPhase = current.phase + headerCenter * current.radiansPerSymbol;
        oscillator = std::polar(1.0f, -centerPhase - (kSlotSymbols - headerCenter) * trackedFrequency);
        if (current.profile) {
            inverseAmplitude = 1.0f / current.amplitude;
            rings = Rings(*current.profile, 1.0f);
            if (current.profile->pilots) {
                pilotOscillator = oscillator;
                pilotStep = std::polar(1.0f, -trackedFrequency);
                pilotNominalFrequency = trackedFrequency;
                pilotSum = directPilotSum = {};
                directPhase = directSlope = 0;
                slopeCount = 0;
                pilotPrior = hasPilotFrequency;
                pilotPosition = headerCenter;
                pendingStart = kSlotSymbols;
                pendingCells = 0;
            }
        }
    }

 private:
    static constexpr U64 kSofBits = 26;
    static constexpr U64 kPlsBits = 64;
    static constexpr U32 kSof = 0x18D2E82;
    static constexpr U32 kSofMask = (U32{1} << (kSofBits - 1)) - 1;
    static constexpr int kMaxSofErrors = 8;
    static constexpr U64 kPlsMask = 0x719D83C953422DFA;
    static constexpr U64 kSearch = std::numeric_limits<U64>::max();
    static constexpr U64 kPilotInterval = kSlotSymbols * kPilotSpacingSlots;
    static constexpr U64 kOscillatorNormalize = 256;
    static constexpr F32 kPhaseGain = 0.025f;
    static constexpr F32 kPilotConfidence = 2.0f;
    static constexpr U64 kMaxCells = 64800 / 2;
    static constexpr F32 kComponent = std::numbers::sqrt2_v<F32> / 2;
    static constexpr F32 kMinSofCoherence = 0.65f;
    static constexpr F32 kMinPlsCoherence = 0.60f;
    static constexpr F32 kMinPlsMargin = 0.09f;

    struct RingThresholds {
        F32 middle = 0;
        F32 outer = 0;
    };

    static RingThresholds Rings(const Profile& profile, F32 amplitude) {
        if (profile.bitsPerSymbol == 4) {
            constexpr std::array<F32, 6> ratios{3.15f, 2.85f, 2.75f, 2.70f, 2.60f, 2.57f};
            const F32 outer = ratios[profile.modcod - 18];
            const F32 inner = 2.0f / std::sqrt(1 + 3 * outer * outer);
            return {amplitude * inner * (1 + outer) / 2, 0};
        }
        if (profile.bitsPerSymbol == 5) {
            constexpr std::array<F32, 5> middleRatios{2.84f, 2.72f, 2.64f, 2.54f, 2.53f};
            constexpr std::array<F32, 5> outerRatios{5.27f, 4.87f, 4.64f, 4.33f, 4.30f};
            const F32 middle = middleRatios[profile.modcod - 24];
            const F32 outer = outerRatios[profile.modcod - 24];
            const F32 inner = std::sqrt(8.0f / (1 + 3 * middle * middle + 4 * outer * outer));
            return {amplitude * inner * (1 + middle) / 2, amplitude * inner * (middle + outer) / 2};
        }
        return {};
    }

    F32 phaseCost(CF32 cell) const {
        const F32 residual = phaseError(cell);
        return std::norm(cell) * residual * residual;
    }

    template<typename Sink>
    void correctSegment(std::span<const CF32> input, F32 phase, F32 drift, Sink&& sink) const {
        const F32 offset = static_cast<F32>(pendingStart) - pilotPosition;
        CF32 correction = std::polar(1.0f, -phase - drift * offset);
        const CF32 increment = std::polar(1.0f, -drift);
        for (U64 i = 0; i < input.size(); ++i) {
            sink(i, input[i] * correction);
            correction *= increment;
            if ((i + 1) % kOscillatorNormalize == 0) {
                correction /= std::abs(correction);
            }
        }
    }

    F32 selectSegment(F32 loopDrift, F32 predictedDrift, F32 aliasSpacing, F32 trackedDrift) {
        const U64 count = cellCount - pendingCells;
        const auto direct = std::span(directCells).first(count);
        const auto tracked = std::span(cells).subspan(pendingCells, count);
        F32 trackedError = 0;
        correctSegment(tracked, 0, loopDrift, [&](U64 i, CF32 cell) {
            tracked[i] = cell;
            trackedError += phaseCost(cell);
        });
        const auto coherentCost = [&](F32 drift) {
            F32 error = 0;
            correctSegment(direct, directPhase, drift, [&](U64, CF32 cell) { error += phaseCost(cell); });
            return error;
        };
        F32 bestDrift = predictedDrift;
        const F32 predictedError = coherentCost(bestDrift);
        F32 coherentError = predictedError;
        const bool hasPrior = pilotPrior || slopeCount >= previousSlopes.size();
        const auto significant = [count](F32 difference, F32 squaredDifference, F32 bias) {
            const F32 variance = squaredDifference - difference * difference / count;
            const F32 improvement = difference - bias;
            return improvement > 0 && improvement * improvement > kPilotConfidence * kPilotConfidence * variance;
        };
        // Pilots measure phase modulo one turn. Discriminate adjacent aliases
        // with the payload, even when the decision loop also slipped.
        if (aliasSpacing != 0) {
            const auto consider = [&](F32 candidate) {
                const F32 error = coherentCost(candidate);
                if (error >= coherentError) {
                    return;
                }
                if (hasPrior) {
                    // Compare the payload fits on the same noisy symbols. With a
                    // pilot-derived prior, don't change winding on an improvement
                    // smaller than two standard errors of the paired cost.
                    const F32 offset = static_cast<F32>(pendingStart) - pilotPosition;
                    CF32 reference = std::polar(1.0f, -directPhase - predictedDrift * offset);
                    const CF32 referenceStep = std::polar(1.0f, -predictedDrift);
                    F32 squaredDifference = 0;
                    correctSegment(direct, directPhase, candidate, [&](U64 i, CF32 cell) {
                        const F32 difference = phaseCost(direct[i] * reference) - phaseCost(cell);
                        squaredDifference += difference * difference;
                        reference *= referenceStep;
                        if ((i + 1) % kOscillatorNormalize == 0) {
                            reference /= std::abs(reference);
                        }
                    });
                    const F32 improvement = predictedError - error;
                    if (!significant(improvement, squaredDifference, 0)) {
                        return;
                    }
                }
                bestDrift = candidate;
                coherentError = error;
            };
            consider(predictedDrift - aliasSpacing);
            consider(predictedDrift + aliasSpacing);
        }

        // The per-symbol loop has already fit the noise in these same data.
        // Prefer the pilot-only fit unless the data loop improves the residual
        // by more than its first-order noise-fitting gain.
        bool useTracked = trackedError < coherentError * (1 - kPhaseGain);
        if (useTracked && hasPrior) {
            F32 squaredDifference = 0;
            correctSegment(direct, directPhase, bestDrift, [&](U64 i, CF32 cell) {
                const F32 difference = phaseCost(cell) - phaseCost(tracked[i]);
                squaredDifference += difference * difference;
            });
            useTracked = significant(coherentError - trackedError, squaredDifference, coherentError * kPhaseGain);
        }
        if (useTracked) {
            bestDrift = trackedDrift;
        } else {
            correctSegment(direct, directPhase, bestDrift, [&](U64 i, CF32 cell) { tracked[i] = cell; });
        }
        pendingCells = cellCount;
        return bestDrift;
    }

    void completePilot(U64 position) {
        constexpr F32 pi = std::numbers::pi_v<F32>;
        const F32 center = static_cast<F32>(position) - (kPilotBlockSymbols - 1) * 0.5f;
        const F32 spacing = center - pilotPosition;
        // Use the known pilot phase to correct the residual left by the
        // decision-directed loop, without replacing its within-slot tracking.
        const F32 residual = std::remainder(std::arg(pilotSum) - pi / 4, 2 * pi);
        const F32 drift = residual / spacing;
        const F32 phase = std::arg(directPilotSum) - pi / 4;
        const auto unwrap = [&](F32 slope) {
            constexpr F32 turn = 2 * std::numbers::pi_v<F32>;
            const F32 delta = phase - directPhase;
            const F32 turns = std::round((slope * spacing - delta) / turn);
            return (delta + turns * turn) / spacing;
        };
        const F32 aliasSpacing = 2 * pi / spacing;
        directSlope = selectSegment(drift, unwrap(pilotSlopePrediction()), aliasSpacing,
                                    unwrap(trackedFrequency + drift - pilotNominalFrequency));
        previousSlopes[slopeCount++ % previousSlopes.size()] = directSlope;
        directPhase = phase;
        oscillator *= std::polar(1.0f, -residual - drift * (position + 1 - center));
        oscillator /= std::abs(oscillator);
        trackedFrequency += drift;
        pilotPosition = center;
        pendingStart = position + 1;
        pilotSum = directPilotSum = {};
    }

    F32 pilotSlopePrediction() const {
        if (slopeCount < previousSlopes.size()) {
            return directSlope;
        }
        auto ordered = previousSlopes;
        std::ranges::sort(ordered);
        return ordered[1];
    }

    F32 phaseError(CF32 corrected) const {
        constexpr F32 pi = std::numbers::pi_v<F32>;
        F32 spacing = pi / 2;
        F32 orientation = pi / 4;
        const U64 bits = current.profile->bitsPerSymbol;
        if (bits == 3) {
            spacing = pi / 4;
            orientation = 0;
        } else if (bits >= 4) {
            const F32 amplitude = std::abs(corrected);
            if (bits == 5 && amplitude >= rings.outer) {
                spacing = pi / 8;
                orientation = 0;
            } else if (amplitude >= rings.middle) {
                spacing = pi / 6;
                orientation = pi / 12;
            }
        }
        return std::remainder(std::arg(corrected) - orientation, spacing);
    }

    void trackPhase(CF32 corrected) {
        const F32 error = phaseError(corrected);
        constexpr F32 kFrequencyGain = 0.00015f;
        trackedFrequency += kFrequencyGain * error;
        oscillator *= std::polar(1.0f, -trackedFrequency - kPhaseGain * error);
        if (payloadLeft % kOscillatorNormalize == 0) {
            oscillator /= std::abs(oscillator);
        }
    }

    struct Gold {
        static constexpr U32 kPeriod = static_cast<U32>(kGoldPeriod);
        static constexpr U32 kXMask = (1 << 7) | 1;
        static constexpr U32 kYMask = (1 << 10) | (1 << 7) | (1 << 5) | 1;
        static constexpr U32 kQuadratureOffset = 131072;
        U32 x = 1;
        U32 y = kPeriod;
        U32 xq;
        U32 yq = kPeriod;

        explicit Gold(U64 code) {
            for (U64 i = 0; i < code; ++i) {
                advance(x, kXMask);
            }
            xq = x;
            for (U32 i = 0; i < kQuadratureOffset; ++i) {
                advance(xq, kXMask);
                advance(yq, kYMask);
            }
        }

        static void advance(U32& state, U32 mask) {
            state = (state >> 1) | (static_cast<U32>(std::popcount(state & mask) & 1) << 17);
        }

        U32 next() {
            const U32 value = ((x ^ y) & 1) | (((xq ^ yq) & 1) << 1);
            advance(x, kXMask);
            advance(y, kYMask);
            advance(xq, kXMask);
            advance(yq, kYMask);
            return value;
        }
    };

    static constexpr CF32 HeaderSymbol(bool bit, U64 index) {
        const F32 q = bit ? -kComponent : kComponent;
        return {(index & 1) ? -q : q, q};
    }

    static constexpr CF32 SofSymbol(U64 index) {
        return HeaderSymbol((kSof >> (kSofBits - index - 1)) & 1, index);
    }

    static constexpr U32 SofDifferential() {
        U32 expected = 0;
        for (U64 i = 1; i < kSofBits; ++i) {
            expected = (expected << 1) | (SofSymbol(i).imag() * SofSymbol(i - 1).real() -
                                            SofSymbol(i).real() * SofSymbol(i - 1).imag() < 0);
        }
        return expected;
    }

    static constexpr U64 ReverseModcod(U64 modcod) {
        return ((modcod & 1) << 4) | ((modcod & 2) << 2) | (modcod & 4) |
               ((modcod & 8) >> 2) | ((modcod & 16) >> 4);
    }

    static constexpr bool PlsBit(U64 pls, U64 index) {
        const bool linear = (std::popcount(ReverseModcod(pls >> 2) & (index / 2)) & 1) != 0;
        return linear ^ ((pls >> 1) & 1) ^ ((index & 1) && (pls & 1)) ^ ((kPlsMask >> (63 - index)) & 1);
    }

    static constexpr CF32 descramble(CF32 value, U32 rotation) {
        switch (rotation) {
            case 1: return {value.imag(), -value.real()};
            case 2: return -value;
            case 3: return {-value.imag(), value.real()};
            default: return value;
        }
    }

    CF32 at(U64 index) const {
        return history[index % history.size()];
    }

    std::optional<Header> decode(U64 first) const {
        constexpr U64 kLag = 8;
        std::array<CF32, kSofBits> alignedSof{};
        CF32 differential{};
        CF32 delayed{};
        for (U64 i = 0; i < kSofBits; ++i) {
            alignedSof[i] = at(first + i) * std::conj(SofSymbol(i));
            if (i != 0) {
                differential += alignedSof[i] * std::conj(alignedSof[i - 1]);
            }
            if (i >= kLag) {
                delayed += alignedSof[i] * std::conj(alignedSof[i - kLag]);
            }
        }
        F32 sofWeight = 0;
        F32 adjacentWeight = 0;
        for (U64 i = 0; i < kSofBits; ++i) {
            sofWeight += std::abs(alignedSof[i]);
            if (i != 0) {
                adjacentWeight += std::abs(alignedSof[i]) * std::abs(alignedSof[i - 1]);
            }
        }
        if (sofWeight == 0 || (!tracking && std::abs(differential) < 0.37f * adjacentWeight)) {
            return std::nullopt;
        }

        constexpr U64 kWords = 32;
        std::array<CF32, kPlsBits> soft{};
        F32 weight = 0;
        for (U64 i = 0; i < soft.size(); ++i) {
            soft[i] = at(first + kSofBits + i) * std::conj(HeaderSymbol(PlsBit(0, i), i));
            weight += std::abs(soft[i]);
        }
        if (weight == 0) {
            return std::nullopt;
        }

        const F32 coarse = std::arg(differential);
        const F32 estimated = coarse + std::remainder(std::arg(delayed) - coarse * kLag,
                                                      2 * std::numbers::pi_v<F32>) / kLag;
        const F32 start = tracking ? trackedFrequency : estimated;
        constexpr int kSearchRadius = 8;
        constexpr F32 kSearchStep = 0.014f;
        std::array<F32, 128> scores{};
        F32 best = 0;
        U64 bestPls = 0;
        F32 frequency = 0;
        for (int bin = -kSearchRadius; bin <= kSearchRadius; ++bin) {
            const F32 candidate = start + kSearchStep * bin;
            const CF32 delta = std::polar(1.0f, -candidate);
            CF32 rotation{1, 0};
            CF32 sof{};
            for (const auto value : alignedSof) {
                sof += value * rotation;
                rotation *= delta;
            }
            const F32 sofThreshold = tracking ? 0.54f : kMinSofCoherence;
            if (std::abs(sof) < sofThreshold * sofWeight) {
                continue;
            }
            std::array<CF32, kWords> sums{}, differences{};
            for (U64 i = 0; i < kWords; ++i) {
                const CF32 a = soft[2 * i] * rotation;
                rotation *= delta;
                const CF32 b = soft[2 * i + 1] * rotation;
                rotation *= delta;
                sums[i] = a + b;
                differences[i] = a - b;
            }
            // The 32-symbol generator is affine over five binary coordinates.
            // Walsh spectra evaluate all linear words for each pilot hypothesis.
            for (U64 half = 1; half < kWords; half *= 2) {
                for (U64 block = 0; block < kWords; block += 2 * half) {
                    for (U64 i = block; i < block + half; ++i) {
                        const CF32 a = sums[i], b = sums[i + half];
                        sums[i] = a + b;
                        sums[i + half] = a - b;
                        const CF32 c = differences[i], d = differences[i + half];
                        differences[i] = c + d;
                        differences[i + half] = c - d;
                    }
                }
            }
            const CF32 phaseReference = std::conj(sof) / std::abs(sof);
            for (U64 pls = 0; pls < scores.size(); ++pls) {
                const U64 address = ReverseModcod(pls >> 2);
                auto correlation = (pls & 1) ? differences[address] : sums[address];
                if (pls & 2) {
                    correlation = -correlation;
                }
                const F32 plsThreshold = tracking ? 0.50f : kMinPlsCoherence;
                if ((correlation * phaseReference).real() < plsThreshold * weight) {
                    continue;
                }
                const F32 score = std::abs(sof + correlation);
                scores[pls] = std::max(scores[pls], score);
                if (score > best) {
                    best = score;
                    bestPls = pls;
                    frequency = candidate;
                }
            }
        }
        scores[bestPls] = 0;
        if (best == 0 || best - *std::ranges::max_element(scores) < kMinPlsMargin * (weight + sofWeight)) {
            return std::nullopt;
        }
        const auto profile = ResolveProfile(bestPls >> 2, (bestPls & 2) != 0, (bestPls & 1) != 0);
        if (!profile && bestPls != 0) {
            return std::nullopt;
        }
        std::array<CF32, kSlotSymbols> aligned{};
        for (U64 i = 0; i < aligned.size(); ++i) {
            const auto known = i < kSofBits ? SofSymbol(i) : HeaderSymbol(PlsBit(bestPls, i - kSofBits), i);
            aligned[i] = at(first + i) * std::conj(known);
        }
        const auto correlate = [&](F32 f) {
            const CF32 advance = std::polar(1.0f, -f);
            CF32 rotation{1, 0};
            CF32 sum{};
            for (const auto cell : aligned) {
                sum += cell * rotation;
                rotation *= advance;
            }
            return sum;
        };
        // Refine the coherent power peak without fitting wrapped per-symbol phases.
        const F32 left = std::norm(correlate(frequency - kSearchStep));
        const F32 middle = best * best;
        const F32 right = std::norm(correlate(frequency + kSearchStep));
        const F32 curvature = 2 * middle - left - right;
        const F32 delta = curvature > 0 ?
            std::clamp(kSearchStep * (right - left) / (2 * curvature), -kSearchStep, kSearchStep) : 0;
        frequency += delta;
        const CF32 peak = correlate(frequency);
        const F64 firstSample = sampleHistory[first % history.size()];
        const F64 lastSample = sampleHistory[(first + kSlotSymbols - 1) % history.size()];
        const F32 amplitude = std::abs(peak) / kSlotSymbols;
        F32 energy = 0;
        for (const auto value : aligned) {
            energy += std::norm(value);
        }
        const F32 residualPower = std::max(0.0f, energy / kSlotSymbols - amplitude * amplitude);
        constexpr F32 kCenteredTimeEnergy = kSlotSymbols * (kSlotSymbols * kSlotSymbols - 1) / 12.0f;
        const F32 deviation = std::sqrt(residualPower / (2 * kCenteredTimeEnergy)) / amplitude;
        return Header{profile, first, firstSample, std::arg(peak), frequency,
                      (lastSample - firstSample) / (kSlotSymbols - 1), amplitude, deviation, residualPower};
    }

    const Gold initialGold;
    Gold gold = initialGold;
    std::array<CF32, kSlotSymbols> history{};
    std::array<F64, kSlotSymbols> sampleHistory{};
    std::array<CF32, kMaxCells> cells{};
    std::array<CF32, kPilotInterval> directCells{};
    Header current{};
    std::optional<Header> latest;
    U64 received = 0;
    U64 nextHeaderEnd = kSearch;
    U64 cellCount = 0;
    U64 payloadLeft = 0;
    U64 pilotLeft = 0;
    // The SOF differential window precedes the 64-bit PLS field.
    U32 differentialSof = 0;
    U64 differentialPls = 0;
    CF32 previous{};
    CF32 oscillator{};
    CF32 step{};
    F32 trackedFrequency = 0;
    F32 inverseAmplitude = 1;
    CF32 pilotSum{};
    CF32 directPilotSum{};
    CF32 pilotOscillator{};
    CF32 pilotStep{};
    F32 directPhase = 0;
    F32 directSlope = 0;
    std::array<F32, 3> previousSlopes{};
    U64 slopeCount = 0;
    bool pilotPrior = false;
    F32 pilotNominalFrequency = 0;
    F32 pilotPosition = 0;
    U64 pendingStart = 0;
    U64 pendingCells = 0;
    RingThresholds rings;
    bool tracking = false;
    bool locked = false;
};

}  // namespace Jetstream::detail::dvbs2

#endif  // JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_PHYSICAL_HH
