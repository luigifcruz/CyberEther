#ifndef JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_CARRIER_HH
#define JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_CARRIER_HH

#include <cmath>
#include <complex>
#include <numbers>
#include <optional>

#include "jetstream/types.hh"

namespace Jetstream::detail::dvbs2 {

class Carrier {
 public:
    struct Measurement {
        U64 frame;
        U64 measuredSample;
        F64 appliedRadiansPerSample;
        F64 residualRadiansPerSample;
    };

    struct Command {
        Measurement source;
        U64 target;
    };

    struct Execution {
        Command command;
        U64 sample;
        F64 appliedRadiansPerSample;
    };

    bool schedule(const Command& command) {
        if (command.target < nextSample || command.target <= command.source.measuredSample || pending) {
            return false;
        }
        pending = command;
        return true;
    }

    CF32 push(CF32 sample) {
        const CF32 corrected = sample * oscillator;
        if (pending && pending->target == nextSample) {
            phaseAtExecution += correction * (nextSample - executionSample);
            phaseAtExecution = std::remainder(phaseAtExecution, 2 * std::numbers::pi_v<F64>);
            previousCorrection = correction;
            executionSample = nextSample;
            correction = pending->source.appliedRadiansPerSample + pending->source.residualRadiansPerSample;
            step = std::polar(1.0f, static_cast<F32>(-correction));
            execution = Execution{*pending, nextSample, correction};
            pending.reset();
        }
        oscillator *= step;
        ++nextSample;
        if (nextSample % kRenormalize == 0) {
            oscillator /= std::abs(oscillator);
        }
        return corrected;
    }

    U64 position() const { return nextSample; }
    F64 applied() const { return correction; }

    // Available for delayed timing outputs back to the previous command.
    F64 phaseAt(F64 position) const {
        const F64 delta = position - static_cast<F64>(executionSample);
        return phaseAtExecution + delta * (delta < 0 ? previousCorrection : correction);
    }

    F64 appliedAt(F64 position) const {
        return position < static_cast<F64>(executionSample) ? previousCorrection : correction;
    }
    const std::optional<Execution>& lastExecution() const { return execution; }

    void reset() { *this = Carrier{}; }

 private:
    static constexpr U64 kRenormalize = 256;
    U64 nextSample = 0;
    F64 correction = 0;
    F64 previousCorrection = 0;
    F64 phaseAtExecution = 0;
    U64 executionSample = 0;
    CF32 oscillator{1, 0};
    CF32 step{1, 0};
    std::optional<Command> pending;
    std::optional<Execution> execution;
};

}  // namespace Jetstream::detail::dvbs2

#endif  // JETSTREAM_DOMAINS_DSP_DVBS2_PLFRAME_CARRIER_HH
