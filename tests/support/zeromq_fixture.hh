#ifndef JETSTREAM_TESTS_SUPPORT_ZEROMQ_FIXTURE_HH
#define JETSTREAM_TESTS_SUPPORT_ZEROMQ_FIXTURE_HH

#include <catch2/catch_test_macros.hpp>

#include <memory>
#include <random>

#include "jetstream/domains/io/zeromq_receiver/module.hh"
#include "jetstream/domains/io/zeromq_transmitter/module.hh"
#include "jetstream/registry.hh"
#include "module_guard.hh"

namespace TestSupport {

constexpr Jetstream::U16 kMinLoopbackPort = 30000;
constexpr Jetstream::U16 kMaxLoopbackPort = 60000;
constexpr Jetstream::U64 kLoopbackPortAttempts = 32;

inline Jetstream::U16 BindZeromqReceiver(const Jetstream::Registry::ModuleRegistration& impl,
                                         const Jetstream::U64 samples,
                                         const Jetstream::U64 bufferMultiplier,
                                         ModuleGuard& guard) {
    std::random_device entropy;
    std::uniform_int_distribution<Jetstream::U16> distribution(kMinLoopbackPort, kMaxLoopbackPort);

    for (Jetstream::U64 attempt = 0; attempt < kLoopbackPortAttempts; ++attempt) {
        const Jetstream::U16 port = distribution(entropy);
        REQUIRE(Jetstream::Registry::BuildModule("zeromq_receiver",
                                                 impl.device,
                                                 impl.runtime,
                                                 impl.provider,
                                                 guard.module) == Jetstream::Result::SUCCESS);

        Jetstream::Modules::ZeromqReceiver config;
        config.pattern = "pull";
        config.mode = "bind";
        config.address = "127.0.0.1";
        config.port = port;
        config.dataType = "U8";
        config.numberOfBatches = 1;
        config.numberOfTimeSamples = samples;
        config.bufferMultiplier = bufferMultiplier;

        if (guard.module->create("receiver", config, {}) == Jetstream::Result::SUCCESS) {
            return port;
        }
        guard.module.reset();
    }

    return 0;
}

inline void ConnectZeromqTransmitter(const Jetstream::Registry::ModuleRegistration& impl,
                                     const Jetstream::U16 port,
                                     const Jetstream::TensorMap& inputs,
                                     ModuleGuard& guard) {
    REQUIRE(Jetstream::Registry::BuildModule("zeromq_transmitter",
                                             impl.device,
                                             impl.runtime,
                                             impl.provider,
                                             guard.module) == Jetstream::Result::SUCCESS);

    Jetstream::Modules::ZeromqTransmitter config;
    config.pattern = "push";
    config.mode = "connect";
    config.address = "127.0.0.1";
    config.port = port;
    config.sendAttributes = false;
    REQUIRE(guard.module->create("transmitter", config, inputs) == Jetstream::Result::SUCCESS);

    guard.runtime = std::make_unique<Jetstream::Runtime>("transmitter_runtime", impl.device, impl.runtime);
    REQUIRE(guard.runtime->create({{"transmitter", guard.module}}) == Jetstream::Result::SUCCESS);
}

}  // namespace TestSupport

#endif  // JETSTREAM_TESTS_SUPPORT_ZEROMQ_FIXTURE_HH
