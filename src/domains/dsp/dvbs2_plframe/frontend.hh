#ifndef JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_FRONTEND_HH
#define JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_FRONTEND_HH

#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <span>

#include "carrier.hh"
#include "physical.hh"
#include "timing.hh"

namespace Jetstream::detail::dvbs2 {

class Frontend {
 public:
    Frontend(F64 samplesPerSymbol, F64 rolloff, U64 goldCode)
        : timing(samplesPerSymbol, rolloff), physical(goldCode) {}

    template<typename Emit, typename Lost>
    void push(std::span<const CF32> samples, Emit&& emit, Lost&& lost) {
        for (const auto sample : samples) {
            const CF32 rotated = carrier.push(sample);
            timing.push(std::span(&rotated, 1), [&](Timing::Symbol symbol) {
                // Refer PL measurements to a stable phase coordinate even if a timing
                // window straddles a prefilter correction command.
                const auto phase = static_cast<F32>(std::remainder(carrier.phaseAt(symbol.sample), 2 * std::numbers::pi_v<F64>));
                physical.push(symbol.value * std::polar(1.0f, phase), symbol.sample, emit, lost);
                const auto& header = physical.latestHeader();
                if (header && header->symbol != lastHeader) {
                    lastHeader = header->symbol;
                    const F64 applied = carrier.appliedAt(header->sample);
                    const F64 measured = header->radiansPerSymbol / header->samplesPerSymbol;
                    const Carrier::Measurement source{header->symbol, static_cast<U64>(header->sample), applied, measured - applied};
                    carrier.schedule({source, carrier.position()});
                }
            });
        }
    }

    const Carrier& carrierState() const { return carrier; }
    const auto& latestHeader() const { return physical.latestHeader(); }

    void reset() {
        carrier.reset();
        timing.reset();
        physical.reset();
        lastHeader = std::numeric_limits<U64>::max();
    }

 private:
    Carrier carrier;
    Timing timing;
    Physical physical;
    U64 lastHeader = std::numeric_limits<U64>::max();
};

}  // namespace Jetstream::detail::dvbs2

#endif  // JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_FRONTEND_HH
