#include "device.hh"
#include "stream.hh"
#include "sweep.hh"

#ifdef JETSTREAM_LOADER_RTLSDR_AVAILABLE
#include "rtlsdr/base.hh"
#endif
#ifdef JETSTREAM_LOADER_AIRSPY_AVAILABLE
#include "airspy/base.hh"
#endif
#ifdef JETSTREAM_LOADER_AIRSPYHF_AVAILABLE
#include "airspyhf/base.hh"
#endif
#ifdef JETSTREAM_LOADER_HACKRF_AVAILABLE
#include "hackrf/base.hh"
#endif
#ifdef JETSTREAM_LOADER_LIMESUITE_AVAILABLE
#include "limesdr/base.hh"
#endif
#ifdef JETSTREAM_LOADER_BLADERF_AVAILABLE
#include "bladerf/base.hh"
#endif
#ifdef JETSTREAM_LOADER_PLUTOSDR_AVAILABLE
#include "plutosdr/base.hh"
#endif
#ifdef JETSTREAM_LOADER_BIRRIASDR_AVAILABLE
#include "birriasdr/base.hh"
#endif
#include "soapy/base.hh"

#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>

#include "jetstream/logger.hh"

#ifdef JST_OS_BROWSER
#include <emscripten.h>
#endif

namespace Jetstream::Radio {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto DiscoveryLifetime = std::chrono::seconds(1);

struct DiscoveryCache {
    std::mutex mutex;
    std::optional<std::vector<Device::Driver>> overrideDrivers;
    std::vector<Device::Info> devices;
    std::map<std::string, Device::Capabilities> capabilities;
    Clock::time_point expiresAt{};
    bool ready = false;
#ifdef JST_OS_BROWSER
    int usbRevision = -1;
#endif
};

DiscoveryCache& Cache() {
    static DiscoveryCache cache;
    return cache;
}

#ifdef JST_OS_BROWSER
int WebUsbRevision() {
    return MAIN_THREAD_EM_ASM_INT({
        if (!navigator.usb) {
            return -1;
        }
        let state = Module['sdrUsbDiscovery'];
        if (!state || state.usb !== navigator.usb) {
            state = ({
                usb: navigator.usb,
                revision: state ? (state.revision + 1) & 0x7fffffff : 0
            });
            Module['sdrUsbDiscovery'] = state;
            const changed = () => {
                state.revision = (state.revision + 1) & 0x7fffffff;
            };
            state.usb.addEventListener('connect', changed);
            state.usb.addEventListener('disconnect', changed);
        }
        return state.revision;
    });
}
#endif

std::vector<Device::Driver> BuiltinDrivers() {
    std::vector<Device::Driver> drivers;
#ifdef JETSTREAM_LOADER_RTLSDR_AVAILABLE
    drivers.push_back({"rtlsdr", "RTL-SDR", &RtlSdr::Enumerate, &RtlSdr::Stream, &RtlSdr::Sweep});
#endif
#ifdef JETSTREAM_LOADER_AIRSPY_AVAILABLE
    drivers.push_back({"airspy", "Airspy", &Airspy::Enumerate, &Airspy::Stream, &Airspy::Sweep});
#endif
#ifdef JETSTREAM_LOADER_AIRSPYHF_AVAILABLE
    drivers.push_back({"airspyhf", "Airspy HF+", &AirspyHf::Enumerate, &AirspyHf::Stream, &AirspyHf::Sweep});
#endif
#ifdef JETSTREAM_LOADER_HACKRF_AVAILABLE
    drivers.push_back({"hackrf", "HackRF", &HackRf::Enumerate, &HackRf::Stream, &HackRf::Sweep});
#endif
#ifdef JETSTREAM_LOADER_LIMESUITE_AVAILABLE
    drivers.push_back({"limesdr", "LimeSDR", &LimeSdr::Enumerate, &LimeSdr::Stream, &LimeSdr::Sweep});
#endif
#ifdef JETSTREAM_LOADER_BLADERF_AVAILABLE
    drivers.push_back({"bladerf", "bladeRF", &BladeRf::Enumerate, &BladeRf::Stream, &BladeRf::Sweep});
#endif
#ifdef JETSTREAM_LOADER_PLUTOSDR_AVAILABLE
    drivers.push_back({"plutosdr", "PlutoSDR", &PlutoSdr::Enumerate, &PlutoSdr::Stream, &PlutoSdr::Sweep});
#endif
#ifdef JETSTREAM_LOADER_BIRRIASDR_AVAILABLE
    drivers.push_back({"birriasdr", "BirriaSDR", &BirriaSdr::Enumerate, &BirriaSdr::Stream, &BirriaSdr::Sweep});
#endif
#if !defined(JST_OS_BROWSER) && !defined(JST_OS_IOS) && !defined(JST_OS_ANDROID)
    drivers.push_back({"soapy", "SoapySDR", &SoapySdr::Enumerate, &SoapySdr::Stream, &SoapySdr::Sweep});
#endif
    return drivers;
}

std::vector<Device::Info> Enumerate(const std::vector<Device::Driver>& drivers) {
    std::vector<Device::Info> devices;
    for (const auto& driver : drivers) {
        try {
            for (auto& info : driver.enumerate()) {
                info.driver = driver.name;
                info.driverLabel = driver.label.empty() ? driver.name : driver.label;
                if (info.name.empty()) {
                    info.name = info.label.empty() ? driver.name : info.label;
                }
                devices.push_back(std::move(info));
            }
        } catch (const std::exception& e) {
            JST_ERROR("[SDR] Failed to enumerate {} devices: {}", driver.name, e.what());
        } catch (...) {
            JST_ERROR("[SDR] Failed to enumerate {} devices.", driver.name);
        }
    }
    return devices;
}

template<typename Mode, typename Factory>
Result OpenMode(const std::string& selector, Factory Device::Driver::* factory,
                std::unique_ptr<Mode>& mode) {
    mode.reset();

    const auto selection = Device::Selection::Parse(selector);
    if (!selection) {
        JST_ERROR("[SDR] Device selection '{}' is not a valid direct device selection.", selector);
        return Result::ERROR;
    }

    const auto drivers = Device::Drivers();
    const auto driver = std::find_if(drivers.begin(), drivers.end(), [&](const auto& entry) {
        return entry.name == selection->driver;
    });
    if (driver == drivers.end()) {
        JST_ERROR("[SDR] Driver '{}' is not available in this build.", selection->driver);
        return Result::INCOMPLETE;
    }
#ifdef JST_OS_BROWSER
    if (WebUsbRevision() < 0) {
        JST_ERROR("[SDR] Browser not compatible with WebUSB.");
        return Result::INCOMPLETE;
    }
#endif

    std::vector<Device::Info> matches;
    for (const auto& info : Enumerate({*driver})) {
        if (selection->matches(info)) {
            matches.push_back(info);
        }
    }
    if (matches.empty()) {
        JST_ERROR("[SDR] Selected device ({}) was not found. It may be unplugged, "
                  "in use by another program, or missing USB access.", selector);
        return Result::INCOMPLETE;
    }
    if (matches.size() != 1) {
        JST_ERROR("[SDR] Device selection ({}) is ambiguous: {} devices share this "
                  "serial number.", selector, matches.size());
        return Result::INCOMPLETE;
    }

    Result result = Result::ERROR;
    try {
        result = ((*driver).*factory)(matches.front(), mode);
    } catch (const std::exception& e) {
        JST_ERROR("[SDR] Failed to open device ({}): {}", selector, e.what());
        result = Result::ERROR;
    } catch (...) {
        JST_ERROR("[SDR] Failed to open device ({}).", selector);
        result = Result::ERROR;
    }

    if (result != Result::SUCCESS || !mode) {
        mode.reset();
        Device::ClearCache();
        return result == Result::SUCCESS ? Result::ERROR : result;
    }

    auto& cache = Cache();
    std::lock_guard lock(cache.mutex);
    cache.capabilities[selector] = mode->capabilities();
    return Result::SUCCESS;
}

}  // namespace

std::string Device::Info::selector() const {
    return jst::fmt::format("driver={},serial={}", driver, serial);
}

std::optional<Device::Selection> Device::Selection::Parse(const std::string& selector) {
    Selection selection;
    bool hasDriver = false;
    bool hasSerial = false;
    std::size_t begin = 0;
    while (begin <= selector.size()) {
        const auto end = std::min(selector.find(',', begin), selector.size());
        const auto field = selector.substr(begin, end - begin);
        const auto split = field.find('=');
        if (split == std::string::npos) {
            return std::nullopt;
        }
        const auto key = field.substr(0, split);
        const auto value = field.substr(split + 1);
        if (key == "driver" && !hasDriver) {
            selection.driver = value;
            hasDriver = true;
        } else if (key == "serial" && !hasSerial) {
            selection.serial = value;
            hasSerial = true;
        } else {
            return std::nullopt;
        }
        begin = end + 1;
    }
    if (!hasDriver || !hasSerial || selection.driver.empty()) {
        return std::nullopt;
    }
    return selection;
}

bool Device::Selection::matches(const Info& info) const {
    return info.driver == driver && info.serial == serial;
}

std::vector<Device::Driver> Device::Drivers() {
    auto& cache = Cache();
    std::lock_guard lock(cache.mutex);
    return cache.overrideDrivers ? *cache.overrideDrivers : BuiltinDrivers();
}

void Device::Override(std::optional<std::vector<Driver>> drivers) {
    auto& cache = Cache();
    std::lock_guard lock(cache.mutex);
    cache.overrideDrivers = std::move(drivers);
    cache.ready = false;
    cache.devices.clear();
}

void Device::ClearCache() {
    auto& cache = Cache();
    std::lock_guard lock(cache.mutex);
    cache.ready = false;
    cache.devices.clear();
}

std::vector<Device::Info> Device::List(const bool refresh, const bool includeSecondary) {
#ifdef JST_OS_BROWSER
    const auto usbRevision = WebUsbRevision();
    if (usbRevision < 0) {
        JST_ERROR("[SDR] Browser not compatible with WebUSB.");
        return {};
    }
#endif

    const auto visible = [&](const std::vector<Info>& all) {
        if (includeSecondary) {
            return all;
        }
        std::vector<Info> filtered;
        filtered.reserve(all.size());
        for (const auto& device : all) {
            if (!device.secondary) {
                filtered.push_back(device);
            }
        }
        return filtered;
    };

    auto& cache = Cache();
    {
        std::lock_guard lock(cache.mutex);
#ifdef JST_OS_BROWSER
        if (cache.usbRevision != usbRevision) {
            cache.ready = false;
            cache.usbRevision = usbRevision;
        }
#endif
        if (!refresh && cache.ready && Clock::now() < cache.expiresAt) {
            return visible(cache.devices);
        }
    }

    const auto devices = Enumerate(Drivers());

    std::lock_guard lock(cache.mutex);
    cache.devices = devices;
    cache.expiresAt = Clock::now() + DiscoveryLifetime;
    cache.ready = true;
    return visible(devices);
}

Device::Labels Device::Label(const std::vector<Info>& devices) {
    Labels labeled;
    std::map<std::string, U64> counts;
    for (const auto& device : devices) {
        ++counts[device.label];
    }
    std::map<std::string, U64> used;
    for (const auto& device : devices) {
        std::string label = device.label.empty() ? device.driver : device.label;
        if (counts[device.label] > 1 && !device.serial.empty() &&
            label.find(device.serial) == std::string::npos) {
            label += " [" + device.serial + "]";
        }
        const auto base = label;
        U64 suffix = 2;
        while (used.contains(label)) {
            label = base + " #" + std::to_string(suffix++);
        }
        used[label] = 1;
        labeled.emplace_back(std::move(label), device);
    }
    return labeled;
}

std::optional<Device::Info> Device::Find(const std::string& selector) {
    const auto selection = Selection::Parse(selector);
    if (!selection) {
        return std::nullopt;
    }
    for (const auto& info : List(false, true)) {
        if (selection->matches(info)) {
            return info;
        }
    }
    return std::nullopt;
}

std::string Device::DriverLabel(const std::string& driver) {
    for (const auto& entry : Drivers()) {
        if (entry.name == driver) {
            return entry.label.empty() ? entry.name : entry.label;
        }
    }
    return driver;
}

std::optional<Device::Capabilities> Device::Cached(const std::string& selector) {
    auto& cache = Cache();
    std::lock_guard lock(cache.mutex);
    const auto entry = cache.capabilities.find(selector);
    if (entry == cache.capabilities.end()) {
        return std::nullopt;
    }
    return entry->second;
}

bool Device::SupportsBandwidth(const std::string& selector) {
    if (const auto capabilities = Cached(selector)) {
        return !capabilities->bandwidthRanges.empty();
    }
    return true;
}

bool Device::SupportsBiasTee(const std::string& selector) {
    if (selector.empty()) {
        return true;
    }
    if (const auto capabilities = Cached(selector)) {
        return capabilities->biasTee;
    }
    if (const auto info = Find(selector)) {
        return info->biasTee;
    }
    return true;
}

U64 Device::ReceiveChannels(const std::string& selector) {
    if (const auto capabilities = Cached(selector)) {
        return capabilities->receiveChannels;
    }
    if (const auto info = Find(selector)) {
        return info->receiveChannels;
    }
    return 1;
}

Result Stream::Open(const std::string& selector, std::unique_ptr<Stream>& stream) {
    return OpenMode(selector, &Device::Driver::stream, stream);
}

Result Sweep::Open(const std::string& selector, std::unique_ptr<Sweep>& sweep) {
    return OpenMode(selector, &Device::Driver::sweep, sweep);
}

}  // namespace Jetstream::Radio
