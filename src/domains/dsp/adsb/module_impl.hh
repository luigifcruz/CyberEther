#ifndef JETSTREAM_DOMAINS_DSP_ADSB_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_DSP_ADSB_MODULE_IMPL_HH

#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <jetstream/domains/dsp/adsb/module.hh>
#include <jetstream/detail/module_impl.hh>
#include <jetstream/tools/snapshot.hh>

namespace Jetstream::Modules {

struct AdsbImpl : public Module::Impl, public DynamicConfig<Adsb> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;

    struct AircraftInfo {
        U32 icao = 0;
        std::string callsign;
        I32 altitude = 0;
        F32 speed = 0.0f;
        F32 heading = 0.0f;
        F64 latitude = 0.0;
        F64 longitude = 0.0;
        bool hasCallsign = false;
        bool hasAltitude = false;
        bool hasVelocity = false;
        bool hasPosition = false;
        U64 lastPositionTimestamp = 0;  // Steady-clock milliseconds.

        // Position history for drawing tracks.
        std::vector<std::pair<F64, F64>> track;  // (lat, lon)

        // CPR tracking state.
        I32 rawLatEven = 0;
        I32 rawLonEven = 0;
        I32 rawLatOdd = 0;
        I32 rawLonOdd = 0;
        U64 evenTimestamp = 0;
        U64 oddTimestamp = 0;
    };

    JETSTREAM_API Parser::Map getAircraftTable() const;
    JETSTREAM_API void updateAircraftTable();
    JETSTREAM_API Result publishMapTargets(U64 steadyNow, U64 systemNow);
    JETSTREAM_API const std::string& getMapKey() const;

    JETSTREAM_API static Parser::Map MapTargets(const std::map<U32, AircraftInfo>& aircraft,
                                                U64 steadyNow, U64 systemNow);

 protected:
    static constexpr U64 maxTrackPoints = 128;

    Tensor input;
    Index validatedSampleAxis = 0;
    std::optional<Index> validatedBatchAxis;
    std::string validatedMapKey;
    Index sampleAxis = 0;
    std::optional<Index> batchAxis;
    std::string mapKey;
    Tools::Snapshot<Parser::Map> aircraftTable{Parser::Map{}};

    std::map<U32, AircraftInfo> aircraftMap;
    bool aircraftTableDirty = true;
    bool mapTargetsDirty = false;
    std::optional<U64> lastMapPublish;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_DSP_ADSB_MODULE_IMPL_HH
