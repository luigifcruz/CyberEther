#ifndef JETSTREAM_DOMAINS_DSP_AIS_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_AIS_MODULE_IMPL_HH

#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <jetstream/domains/dsp/ais/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/memory/axis.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct AisImpl : public Module::Impl, public DynamicConfig<Ais> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;

    struct ShipInfo {
        U32 mmsi = 0;
        std::string name;
        F32 speed = 0.0f;
        F32 heading = 0.0f;
        F64 latitude = 0.0;
        F64 longitude = 0.0;
        bool hasName = false;
        bool hasSpeed = false;
        bool hasHeading = false;
        bool hasPosition = false;
        U64 lastPositionTimestamp = 0;
        std::vector<std::pair<F64, F64>> track;
    };

    JETSTREAM_API void updateShipTable();
    JETSTREAM_API Result publishMapTargets(U64 steadyNow, U64 systemNow);
    JETSTREAM_API const std::string& getMapKey() const;

    JETSTREAM_API static Parser::Map MapTargets(const std::map<U32, ShipInfo>& ships,
                                                U64 steadyNow, U64 systemNow);

 protected:
    static constexpr U64 kMaxTrackPoints = 128;

    Tensor input;

    SignalAxes validatedSignalAxes;
    U64 validatedLaneCount = 0;
    F32 validatedSampleRate = 0.0f;
    std::string validatedMapKey;

    SignalAxes signalAxes;
    U64 laneCount = 0;
    F32 sampleRate = 0.0f;
    std::string mapKey;

    Tools::Snapshot<Parser::Map> shipTable{Parser::Map{}};

    std::map<U32, ShipInfo> shipMap;
    bool shipTableDirty = true;
    bool mapTargetsDirty = false;
    std::optional<U64> lastMapPublish;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_AIS_MODULE_IMPL_HH
