#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>

#include <ais.h>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr F32 kSymbolRate = 9600.0f;
constexpr F32 kTimingGain = 0.25f;
constexpr U64 kMaxFrameBits = 1040;
constexpr U16 kCrcInitial = 0xFFFF;
constexpr U16 kCrcPolynomial = 0x8408;
constexpr U16 kCrcResidue = 0xF0B8;
constexpr U64 kCrcBytes = 2;
constexpr U64 kBitsPerByte = 8;
constexpr U64 kMinimumFrameBits = 24;
constexpr U64 kPayloadCharacterBits = 6;
constexpr U8 kArmorThreshold = 40;
constexpr U8 kArmorLowOffset = 48;
constexpr U8 kArmorHighOffset = 56;
constexpr F32 kSpeedNotAvailable = 102.25f;
constexpr F32 kFullCircleDegrees = 360.0f;
constexpr F64 kMaximumLatitude = 90.0;
constexpr F64 kMaximumLongitude = 180.0;
constexpr U32 kClassAFirstPositionType = 1;
constexpr U32 kClassALastPositionType = 3;
constexpr U32 kStaticVoyageType = 5;
constexpr U32 kClassBPositionType = 18;
constexpr U32 kClassBExtendedPositionType = 19;
constexpr U32 kStaticDataType = 24;
constexpr U64 kFlagOnes = 6;
constexpr U64 kStuffOnes = 5;
constexpr const char* kWarmupPayload = "15M67FC000G?ufbE`FepT@3n00Sa";

bool CheckCrc(const std::vector<U8>& bytes) {
    U16 crc = kCrcInitial;
    for (const U8 byte : bytes) {
        crc ^= byte;
        for (U64 bit = 0; bit < kBitsPerByte; ++bit) {
            crc = (crc & 1) ? static_cast<U16>((crc >> 1) ^ kCrcPolynomial) : static_cast<U16>(crc >> 1);
        }
    }
    return crc == kCrcResidue;
}

std::string ArmorPayload(const std::vector<U8>& bits, U64& pad) {
    pad = (kPayloadCharacterBits - bits.size() % kPayloadCharacterBits) % kPayloadCharacterBits;
    std::string payload;
    for (U64 start = 0; start < bits.size(); start += kPayloadCharacterBits) {
        U8 value = 0;
        for (U64 bit = start; bit < start + kPayloadCharacterBits; ++bit) {
            value = static_cast<U8>((value << 1) | (bit < bits.size() ? bits[bit] : 0));
        }
        payload += static_cast<char>(value < kArmorThreshold ? value + kArmorLowOffset : value + kArmorHighOffset);
    }
    return payload;
}

std::string TrimName(std::string name) {
    name.resize(std::min(name.size(), name.find('@')));
    while (!name.empty() && name.back() == ' ') {
        name.pop_back();
    }
    return name;
}

}  // namespace

struct AisImplNativeCpu : public AisImpl,
                          public NativeCpuRuntimeContext,
                          public Scheduler::Context {
 public:
    Result validate() final;
    Result create() final;
    Result destroy() final;

    Result computeSubmit() override;

 private:
    struct Lane {
        F32 phase = 0.0f;
        F32 previous = 0.0f;
        bool level = false;
        U64 ones = 0;
        bool inFrame = false;
        std::vector<U8> bits;
    };

    std::vector<Lane> lanes;
    std::vector<U64> laneOffsets;

    void receiveBit(Lane& lane, U8 bit, U64 now);
    void receiveFrame(const std::vector<U8>& bits, U64 now);
    void updatePosition(ShipInfo& ship, const libais::AisPoint& position, U64 now);
    void updateVelocity(ShipInfo& ship, F32 sog, F32 cog, I32 trueHeading);
};

Result AisImplNativeCpu::validate() {
    JST_CHECK(AisImpl::validate());

    if (!inputs().contains("signal")) {
        return Result::SUCCESS;
    }

    const Tensor& inputTensor = inputs().at("signal").tensor;
    if (!inputTensor.validShape() || inputTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (inputTensor.dtype() != DataType::F32) {
        JST_ERROR("[MODULE_AIS_NATIVE_CPU] Unsupported input data type: {}.", inputTensor.dtype());
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

Result AisImplNativeCpu::create() {
    JST_CHECK(AisImpl::create());

    static const bool libaisReady = [] {
        return !libais::Ais1_2_3(kWarmupPayload, 0).had_error();
    }();
    (void)libaisReady;

    lanes.assign(laneCount, Lane{});
    laneOffsets.assign(laneCount, 0);
    for (U64 laneIndex = 0; laneIndex < laneCount; ++laneIndex) {
        U64 coordinates = laneIndex;
        for (Index axis = input.rank(); axis-- > 0;) {
            if (axis == *signalAxes.sample || (signalAxes.batch && axis == *signalAxes.batch)) {
                continue;
            }
            laneOffsets[laneIndex] += (coordinates % input.shape(axis)) * input.stride(axis);
            coordinates /= input.shape(axis);
        }
    }

    return Result::SUCCESS;
}

Result AisImplNativeCpu::destroy() {
    lanes.clear();
    laneOffsets.clear();
    JST_CHECK(AisImpl::destroy());

    return Result::SUCCESS;
}

void AisImplNativeCpu::receiveBit(Lane& lane, const U8 bit, const U64 now) {
    if (bit) {
        ++lane.ones;
        if (lane.ones > kFlagOnes) {
            lane.inFrame = false;
            lane.bits.clear();
            return;
        }
    } else {
        const U64 ones = lane.ones;
        lane.ones = 0;
        if (ones == kFlagOnes) {
            if (lane.inFrame && lane.bits.size() > kFlagOnes) {
                lane.bits.resize(lane.bits.size() - kFlagOnes - 1);
                receiveFrame(lane.bits, now);
            }
            lane.inFrame = true;
            lane.bits.clear();
            return;
        }
        if (ones == kStuffOnes) {
            return;
        }
    }

    if (!lane.inFrame) {
        return;
    }
    lane.bits.push_back(bit);
    if (lane.bits.size() > kMaxFrameBits) {
        lane.inFrame = false;
        lane.bits.clear();
    }
}

void AisImplNativeCpu::receiveFrame(const std::vector<U8>& bits, const U64 now) {
    if (bits.size() % kBitsPerByte != 0 || bits.size() < kMinimumFrameBits) {
        return;
    }

    std::vector<U8> bytes(bits.size() / kBitsPerByte, 0);
    for (U64 i = 0; i < bits.size(); ++i) {
        bytes[i / kBitsPerByte] |= static_cast<U8>(bits[i] << (i % kBitsPerByte));
    }
    if (!CheckCrc(bytes)) {
        return;
    }

    std::vector<U8> message;
    message.reserve((bytes.size() - kCrcBytes) * kBitsPerByte);
    for (U64 i = 0; i + kCrcBytes < bytes.size(); ++i) {
        for (U64 bit = kBitsPerByte; bit-- > 0;) {
            message.push_back((bytes[i] >> bit) & 1);
        }
    }

    U64 pad = 0;
    const auto payload = ArmorPayload(message, pad);
    const U32 id = bytes[0] >> 2;

    const auto ship = [&](const libais::AisMsg& msg) -> ShipInfo& {
        auto& info = shipMap[static_cast<U32>(msg.mmsi)];
        info.mmsi = static_cast<U32>(msg.mmsi);
        shipTableDirty = true;
        mapTargetsDirty = true;
        return info;
    };

    if (id >= kClassAFirstPositionType && id <= kClassALastPositionType) {
        const libais::Ais1_2_3 msg(payload.c_str(), pad);
        if (msg.had_error()) {
            return;
        }
        auto& info = ship(msg);
        updatePosition(info, msg.position, now);
        updateVelocity(info, msg.sog, msg.cog, msg.true_heading);
    } else if (id == kStaticVoyageType) {
        const libais::Ais5 msg(payload.c_str(), pad);
        if (msg.had_error()) {
            return;
        }
        auto& info = ship(msg);
        info.name = TrimName(msg.name);
        info.hasName = !info.name.empty();
    } else if (id == kClassBPositionType) {
        const libais::Ais18 msg(payload.c_str(), pad);
        if (msg.had_error()) {
            return;
        }
        auto& info = ship(msg);
        updatePosition(info, msg.position, now);
        updateVelocity(info, msg.sog, msg.cog, msg.true_heading);
    } else if (id == kClassBExtendedPositionType) {
        const libais::Ais19 msg(payload.c_str(), pad);
        if (msg.had_error()) {
            return;
        }
        auto& info = ship(msg);
        updatePosition(info, msg.position, now);
        updateVelocity(info, msg.sog, msg.cog, msg.true_heading);
        info.name = TrimName(msg.name);
        info.hasName = !info.name.empty();
    } else if (id == kStaticDataType) {
        const libais::Ais24 msg(payload.c_str(), pad);
        if (msg.had_error()) {
            return;
        }
        auto& info = ship(msg);
        if (msg.part_num == 0) {
            info.name = TrimName(msg.name);
            info.hasName = !info.name.empty();
        }
    }
}

void AisImplNativeCpu::updatePosition(ShipInfo& ship, const libais::AisPoint& position, const U64 now) {
    if (std::abs(position.lat_deg) > kMaximumLatitude || std::abs(position.lng_deg) > kMaximumLongitude) {
        return;
    }

    ship.latitude = position.lat_deg;
    ship.longitude = position.lng_deg;
    ship.hasPosition = true;
    ship.lastPositionTimestamp = now;
    ship.track.emplace_back(ship.latitude, ship.longitude);
    if (ship.track.size() > kMaxTrackPoints) {
        ship.track.erase(ship.track.begin());
    }
}

void AisImplNativeCpu::updateVelocity(ShipInfo& ship, const F32 sog, const F32 cog, const I32 trueHeading) {
    ship.hasSpeed = sog < kSpeedNotAvailable;
    ship.speed = ship.hasSpeed ? sog : 0.0f;
    if (trueHeading >= 0 && static_cast<F32>(trueHeading) < kFullCircleDegrees) {
        ship.heading = static_cast<F32>(trueHeading);
        ship.hasHeading = true;
    } else if (cog >= 0.0f && cog < kFullCircleDegrees) {
        ship.heading = cog;
        ship.hasHeading = true;
    } else {
        ship.hasHeading = false;
    }
}

Result AisImplNativeCpu::computeSubmit() {
    const F32* inputData = input.data<F32>();
    const Index sampleAxis = *signalAxes.sample;
    const U64 sampleCount = input.shape(sampleAxis);
    const U64 sampleStride = input.stride(sampleAxis);
    const U64 batchCount = signalAxes.batch ? input.shape(*signalAxes.batch) : 1;
    const U64 batchStride = signalAxes.batch ? input.stride(*signalAxes.batch) : 0;
    const F32 step = kSymbolRate / sampleRate;
    const U64 now = static_cast<U64>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());

    for (U64 batch = 0; batch < batchCount; ++batch) {
        for (U64 sample = 0; sample < sampleCount; ++sample) {
            const U64 offset = batch * batchStride + sample * sampleStride;
            for (U64 laneIndex = 0; laneIndex < laneCount; ++laneIndex) {
                auto& lane = lanes[laneIndex];
                F32 value = inputData[laneOffsets[laneIndex] + offset];
                if (!std::isfinite(value)) {
                    value = 0.0f;
                }

                lane.phase += step;
                if ((value > 0.0f) != (lane.previous > 0.0f)) {
                    const F32 fraction = lane.previous / (lane.previous - value);
                    const F32 crossing = lane.phase - step * (1.0f - fraction);
                    lane.phase -= kTimingGain * (crossing - 0.5f);
                }
                lane.previous = value;

                if (lane.phase >= 1.0f) {
                    lane.phase -= 1.0f;
                    const bool level = value > 0.0f;
                    receiveBit(lane, level == lane.level ? 1 : 0, now);
                    lane.level = level;
                }
            }
        }
    }

    updateShipTable();

    const auto steadyNow = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const auto systemNow = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    JST_CHECK(publishMapTargets(static_cast<U64>(steadyNow), static_cast<U64>(systemNow)));

    return Result::SUCCESS;
}

JST_REGISTER_MODULE(AisImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
