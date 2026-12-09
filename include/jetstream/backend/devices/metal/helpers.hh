#ifndef JETSTREAM_BACKEND_DEVICE_METAL_HELPERS_HH
#define JETSTREAM_BACKEND_DEVICE_METAL_HELPERS_HH

#include <string_view>
#include <vector>

#include "jetstream/backend/devices/metal/base.hh"
#include "jetstream/logger.hh"
#include "jetstream/types.hh"

namespace Jetstream::Backend {

inline MTL::Function* LoadShader(const std::string_view source,
                                 MTL::Device* device,
                                 const std::string_view entryPoint = "main0",
                                 const bool fastMath = true) {
    auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    options->setFastMathEnabled(fastMath);
    options->setLanguageVersion(MTL::LanguageVersion3_0);
    options->setLibraryType(MTL::LibraryTypeExecutable);

    auto text = NS::TransferPtr(NS::String::alloc()->init(const_cast<char*>(source.data()),
                                                          source.size(),
                                                          NS::UTF8StringEncoding,
                                                          false));
    if (!text) {
        JST_ERROR("[METAL] Failed to decode shader source as UTF-8.");
        return nullptr;
    }

    NS::Error* error = nullptr;
    auto library = NS::TransferPtr(device->newLibrary(text.get(), options.get(), &error));
    if (!library) {
        JST_ERROR("[METAL] Library error:\n{}", error ? error->localizedDescription()->utf8String() : "unknown");
        return nullptr;
    }

    auto entryStr = NS::TransferPtr(NS::String::alloc()->init(const_cast<char*>(entryPoint.data()),
                                                              entryPoint.size(),
                                                              NS::UTF8StringEncoding,
                                                              false));
    if (!entryStr) {
        JST_ERROR("[METAL] Failed to decode shader entry point as UTF-8.");
        return nullptr;
    }

    MTL::Function* function = library->newFunction(entryStr.get());
    if (!function) {
        JST_ERROR("[METAL] Failed to create shader function '{}'.", entryPoint);
    }
    return function;
}

inline MTL::Function* LoadShader(const std::vector<U8>& data,
                                 MTL::Device* device,
                                 const std::string_view entryPoint = "main0",
                                 const bool fastMath = true) {
    return LoadShader(std::string_view(reinterpret_cast<const char*>(data.data()), data.size()),
                      device,
                      entryPoint,
                      fastMath);
}

}  // namespace Jetstream::Backend

#endif  // JETSTREAM_BACKEND_DEVICE_METAL_HELPERS_HH
