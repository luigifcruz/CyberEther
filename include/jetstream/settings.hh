#ifndef JETSTREAM_SETTINGS_HH
#define JETSTREAM_SETTINGS_HH

#include <optional>
#include <string>
#include <vector>

#include "jetstream/parser.hh"
#include "jetstream/render/components/map_options.hh"

namespace Jetstream {

struct JETSTREAM_API Settings {
 public:
    struct Size {
        U64 width = 1920;
        U64 height = 1080;

        JST_SERDES(width, height);
    };

    struct Gpu {
        std::string uuid;
        std::string name;

        bool operator==(const Gpu&) const = default;

        JST_SERDES(uuid, name);
    };

    struct Graphics {
        std::optional<DeviceType> device{};
        std::optional<U64> deviceId{};
        Gpu gpu;
        bool headless = false;
        Size size;
        F32 scale = 1.0f;
        U64 framerate = 60;

        JST_SERDES(device, gpu, size, scale, framerate);
    };

    struct Remote {
        struct Access {
            bool autoApprove = false;
            std::string token;

            JST_SERDES(autoApprove, token);
        };

        struct Video {
            U64 framerate = 30;
            std::string codec = "h264";
            std::string encoder = "auto";
            bool matchViewer = true;

            JST_SERDES(framerate, codec, encoder, matchViewer);
        };

        struct Audio {
            bool enabled = true;

            JST_SERDES(enabled);
        };

        struct Broker {
            std::string address = "0.0.0.0";
            U64 port = 8686;
            std::string publicUrl;
            std::string certificate;
            std::string key;

            JST_SERDES(address, port, publicUrl, certificate, key);
        };

        struct Media {
            std::string transport = "auto";
            U64 minPort = 0;
            U64 maxPort = 0;
            std::string address;

            JST_SERDES(transport, minPort, maxPort, address);
        };

        Access access;
        Video video;
        Broker broker;
        Media media;
        Audio audio;

        JST_SERDES(access, video, broker, media, audio);
    };

    struct Interface {
        struct FlowgraphEntry {
            std::string path;
            std::string title;
            U64 accessed = 0;

            JST_SERDES(path, title, accessed);
        };

        static constexpr F32 DefaultTouchpadScrollSpeed = 1.0f;

        std::string themeKey = "Dark";
        bool backgroundParticles = true;
        bool showTips = true;
        F32 touchpadScrollSpeed = DefaultTouchpadScrollSpeed;
        std::vector<FlowgraphEntry> recentFlowgraphs;
        std::vector<FlowgraphEntry> favoriteFlowgraphs;
        std::string welcomeVersion;

        JST_SERDES(themeKey, backgroundParticles, showTips, touchpadScrollSpeed, recentFlowgraphs, favoriteFlowgraphs,
                   welcomeVersion);
    };

    struct Maps {
        bool highResolution = true;
        Render::Components::MapRenderingOptions rendering;

        JST_SERDES(highResolution, rendering);
    };

    struct Intelligence {
        struct Provider {
            std::string name;
            std::string host;
            std::string api;
            std::string chatPath;
            std::string modelsPath;
            std::string apiKeyId;
            std::string apiKeyEnv;
            std::string auth;
            std::string account;
            bool requestReasoning = false;

            JST_SERDES(name, host, api, chatPath, modelsPath, apiKeyId, apiKeyEnv, auth, account, requestReasoning);
        };

        struct Model {
            std::string provider;
            std::string id;
            std::string name;
            U64 contextLength = 0;
            U64 maxOutputTokens = 0;
            std::string reasoningEffort;
            std::string reasoningContext;
            U64 outputLength = 0;
            std::vector<std::string> reasoningEfforts;
            bool priced = false;
            F64 inputCost = 0.0;
            F64 outputCost = 0.0;

            JST_SERDES(provider, id, name, contextLength, maxOutputTokens, reasoningEffort, reasoningContext, outputLength,
                       reasoningEfforts, priced, inputCost, outputCost);
        };

        struct Voice {
            std::string model;
            std::string voice;
            Model backend;

            JST_SERDES(model, voice, backend);
        };

        struct Mcp {
            bool enabled = false;
            std::string address = "127.0.0.1";
            U64 port = 7373;

            JST_SERDES(enabled, address, port);
        };

        struct Connector {
            std::string name;
            std::string url;
            std::string credentialId;
            bool token = false;
            bool enabled = true;
            bool trusted = false;

            bool operator==(const Connector&) const = default;

            JST_SERDES(name, url, credentialId, token, enabled, trusted);
        };

        bool enabled = false;
        std::string provider;
        std::string model;
        std::vector<Model> models;
        std::vector<Provider> customProviders;
        Voice voice;
        Mcp mcp;
        std::vector<Connector> connectors;

        JST_SERDES(enabled, provider, model, models, customProviders, voice, mcp, connectors);
    };

    struct Developer {
        I32 logLevel = JST_LOG_DEBUG_DEFAULT_LEVEL;
        bool timingEnabled = false;
        bool renderStatsEnabled = false;

        JST_SERDES(logLevel, timingEnabled, renderStatsEnabled);
    };

    struct Benchmark {
        std::string format = "markdown";

        JST_SERDES(format);
    };

    struct Runtime {
        struct Python {
            std::string path;

            JST_SERDES(path);
        };

        Python python;
        std::string dependencyPolicy = "prompt";

        JST_SERDES(python, dependencyPolicy);
    };

    struct Plugins {
        std::string updatePolicy = "prompt";

        JST_SERDES(updatePolicy);
    };

    Graphics graphics;
    Remote remote;
    Interface interface;
    Maps maps;
    Intelligence intelligence;
    Developer developer;
    Benchmark benchmark;
    Runtime runtime;
    Plugins plugins;

    JST_SERDES(graphics, remote, interface, maps, intelligence, developer, runtime, plugins);

    static Result Get(Settings& settings);
    static Result Set(const Settings& settings, bool persist = true);
    static Result SetAsync(const Settings& settings);
    static std::optional<std::string> TakePersistenceError();
    static Result Flush();

 private:
    struct Impl;
};

}  // namespace Jetstream

#endif  // JETSTREAM_SETTINGS_HH
