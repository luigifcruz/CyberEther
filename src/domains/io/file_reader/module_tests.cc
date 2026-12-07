#include <catch2/catch_test_macros.hpp>

#include <any>
#include <filesystem>
#include <limits>

#include "jetstream/platform.hh"
#include <fstream>
#include <string>
#include <vector>

#include "jetstream/domains/io/file_reader/module.hh"
#include "jetstream/registry.hh"
#include "jetstream/testing.hh"

using namespace Jetstream;

namespace {

std::filesystem::path TestFilePath(const std::string& suffix) {
    auto path = std::filesystem::temp_directory_path() /
                Platform::PathFromUtf8("jst_test_file_reader_" + suffix + ".raw");
    return path;
}

void Cleanup(const std::filesystem::path& path) {
    if (std::filesystem::exists(path)) {
        std::filesystem::remove(path);
    }
}

void RequireFileReaderValidationError(const Registry::ModuleRegistration& impl,
                                      const Modules::FileReader& config) {
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("file_reader", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, {}) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->outputs().empty());
}

void RequireFileReaderCreateIncomplete(const Registry::ModuleRegistration& impl,
                                       const Modules::FileReader& config) {
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("file_reader", impl.device, impl.runtime,
                                  impl.provider, module) == Result::SUCCESS);
    REQUIRE(module->create("test", config, {}) == Result::INCOMPLETE);
    REQUIRE(module->state() == Module::State::INCOMPLETE);
    REQUIRE(module->outputs().contains("signal"));

    const Tensor& output = module->outputs().at("signal").tensor;
    REQUIRE(output.dtype() == NameToDataType(config.dataType));
    REQUIRE(output.shape() == Shape{config.batchSize});
    REQUIRE(output.hasAttribute("sampleAxis"));
    REQUIRE(output.attribute("sampleAxis").type() == typeid(Index));
    REQUIRE(std::any_cast<Index>(output.attribute("sampleAxis")) == Index{0});
    REQUIRE_FALSE(output.hasAttribute("batchAxis"));
    REQUIRE_FALSE(output.hasAttribute("channelAxis"));
    REQUIRE(module->destroy() == Result::SUCCESS);
}

template<typename T>
void WriteRawFile(const std::filesystem::path& path, const std::vector<T>& data) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()),
               static_cast<std::streamsize>(data.size() * sizeof(T)));
}

template<typename T>
void ExpectFirstBatch(const std::string& suffix,
                      const std::string& dataType,
                      const DataType expectedDtype,
                      const std::vector<T>& data,
                      const std::vector<T>& expectedBatch) {
    auto implementations = Registry::ListAvailableModules("file_reader");
    REQUIRE(!implementations.empty());

    const auto path = TestFilePath(suffix);
    Cleanup(path);
    WriteRawFile(path, data);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            TestContext ctx("file_reader", impl.device, impl.runtime,
                            impl.provider);

            Modules::FileReader config;
            config.filepath = Platform::PathToUtf8(path);
            config.dataType = dataType;
            config.batchSize = expectedBatch.size();
            config.loop = false;
            config.playing = true;
            ctx.setConfig(config);

            REQUIRE(ctx.run() == Result::SUCCESS);
            auto& out = ctx.output("signal");
            REQUIRE(out.dtype() == expectedDtype);
            REQUIRE(out.rank() == 1);
            REQUIRE(out.shape(0) == expectedBatch.size());

            for (U64 i = 0; i < expectedBatch.size(); ++i) {
                REQUIRE(out.at<T>(i) == expectedBatch[i]);
            }
        }
    }

    Cleanup(path);
}

}  // namespace

TEST_CASE("FileReader module reads the configured first F32 batch",
          "[modules][file_reader][f32]") {
    ExpectFirstBatch<F32>("f32_order",
                          "F32",
                          DataType::F32,
                          {1.5f, -2.0f, 3.0f, 4.25f},
                          {1.5f, -2.0f});
}

TEST_CASE("FileReader module reads the configured first CI8 batch",
          "[modules][file_reader][ci8]") {
    ExpectFirstBatch<CI8>("ci8_order",
                          "CI8",
                          DataType::CI8,
                          {CI8(1, -2), CI8(3, 4), CI8(-5, 6)},
                          {CI8(1, -2), CI8(3, 4)});
}

TEST_CASE("FileReader module reads the configured first I8 batch",
          "[modules][file_reader][i8]") {
    ExpectFirstBatch<I8>("i8_order",
                         "I8",
                         DataType::I8,
                         {I8(1), I8(-2), I8(3), I8(4)},
                         {I8(1), I8(-2)});
}

TEST_CASE("FileReader module reads the configured first CU8 batch",
          "[modules][file_reader][cu8]") {
    ExpectFirstBatch<CU8>("cu8_order",
                          "CU8",
                          DataType::CU8,
                          {CU8(1, 2), CU8(3, 4), CU8(5, 6)},
                          {CU8(1, 2), CU8(3, 4)});
}

TEST_CASE("FileReader module reads the configured first U8 batch",
          "[modules][file_reader][u8]") {
    ExpectFirstBatch<U8>("u8_order",
                         "U8",
                         DataType::U8,
                         {U8(1), U8(2), U8(3), U8(4)},
                         {U8(1), U8(2)});
}

TEST_CASE("FileReader module reads the configured first CI16 batch",
          "[modules][file_reader][ci16]") {
    ExpectFirstBatch<CI16>("ci16_order",
                           "CI16",
                           DataType::CI16,
                           {CI16(1024, -2048), CI16(4096, 8192), CI16(-1, 1)},
                           {CI16(1024, -2048), CI16(4096, 8192)});
}

TEST_CASE("FileReader module reads the configured first I16 batch",
          "[modules][file_reader][i16]") {
    ExpectFirstBatch<I16>("i16_order",
                          "I16",
                          DataType::I16,
                          {I16(1024), I16(-2048), I16(4096), I16(8192)},
                          {I16(1024), I16(-2048)});
}

TEST_CASE("FileReader module reads the configured first CU16 batch",
          "[modules][file_reader][cu16]") {
    ExpectFirstBatch<CU16>("cu16_order",
                           "CU16",
                           DataType::CU16,
                           {CU16(1024, 2048), CU16(4096, 8192), CU16(1, 2)},
                           {CU16(1024, 2048), CU16(4096, 8192)});
}

TEST_CASE("FileReader module reads the configured first U16 batch",
          "[modules][file_reader][u16]") {
    ExpectFirstBatch<U16>("u16_order",
                          "U16",
                          DataType::U16,
                          {U16(1024), U16(2048), U16(4096), U16(8192)},
                          {U16(1024), U16(2048)});
}

TEST_CASE("FileReader module validation rejects invalid config",
          "[modules][file_reader][validation]") {
    auto implementations = Registry::ListAvailableModules("file_reader");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        SECTION("invalid file format") {
            Modules::FileReader config;
            config.fileFormat = "unknown";
            RequireFileReaderValidationError(impl, config);
        }

        SECTION("invalid data type") {
            Modules::FileReader config;
            config.dataType = "I32";
            RequireFileReaderValidationError(impl, config);
        }

        SECTION("supported data types reach create with an empty path") {
            for (const auto& dataType : {"CI8", "I8", "CU8", "U8",
                                         "CI16", "I16", "CU16", "U16"}) {
                Modules::FileReader config;
                config.dataType = dataType;
                RequireFileReaderCreateIncomplete(impl, config);
            }
        }

        SECTION("zero batch size") {
            Modules::FileReader config;
            config.batchSize = 0;
            RequireFileReaderValidationError(impl, config);
        }
    }
}

TEST_CASE("FileReader module validation rejects unrepresentable output",
          "[modules][file_reader][validation][overflow]") {
    auto implementations = Registry::ListAvailableModules("file_reader");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            Modules::FileReader config;
            config.dataType = "CF64";
            config.batchSize = std::numeric_limits<U64>::max();
            RequireFileReaderValidationError(impl, config);

            if (impl.device == DeviceType::CPU) {
                config = {};
                config.dataType = "F32";
                config.batchSize = std::numeric_limits<U64>::max() /
                                   DataTypeSize(DataType::F32);
                RequireFileReaderValidationError(impl, config);

                if constexpr (std::numeric_limits<std::streamsize>::digits <
                                  std::numeric_limits<U64>::digits &&
                              std::numeric_limits<std::streamsize>::digits <
                                  std::numeric_limits<std::size_t>::digits) {
                    config = {};
                    config.dataType = "U8";
                    config.batchSize = static_cast<U64>(
                        std::numeric_limits<std::streamsize>::max()) + 1;
                    RequireFileReaderValidationError(impl, config);
                }
            }
        }
    }
}

TEST_CASE("FileReader module reports incomplete when file is missing",
          "[modules][file_reader][errors]") {
    auto implementations = Registry::ListAvailableModules("file_reader");
    REQUIRE(!implementations.empty());

    const auto missing = TestFilePath("missing");
    Cleanup(missing);

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            Modules::FileReader config;
            config.filepath = Platform::PathToUtf8(missing);
            config.dataType = "CF32";
            config.batchSize = 4;
            RequireFileReaderCreateIncomplete(impl, config);
        }
    }
}

TEST_CASE("FileReader module loop wraps at end-of-file",
          "[modules][file_reader][state]") {
    auto implementations = Registry::ListAvailableModules("file_reader");
    REQUIRE(!implementations.empty());

    const auto path = TestFilePath("loop");
    Cleanup(path);

    WriteRawFile(path, std::vector<F32>{7.0f, 9.0f, 11.0f, 13.0f});

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            TestContext ctx("file_reader", impl.device, impl.runtime,
                            impl.provider);
            Modules::FileReader config;
            config.filepath = Platform::PathToUtf8(path);
            config.dataType = "F32";
            config.batchSize = 2;
            config.loop = true;
            config.playing = true;
            ctx.setConfig(config);

            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            auto& out = ctx.output("signal");
            REQUIRE(out.at<F32>(0) == 7.0f);
            REQUIRE(out.at<F32>(1) == 9.0f);

            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(out.at<F32>(0) == 11.0f);
            REQUIRE(out.at<F32>(1) == 13.0f);

            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(out.at<F32>(0) == 7.0f);
            REQUIRE(out.at<F32>(1) == 9.0f);
            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }

    Cleanup(path);
}

TEST_CASE("FileReader module playing=false is a no-op success",
          "[modules][file_reader][state]") {
    auto implementations = Registry::ListAvailableModules("file_reader");
    REQUIRE(!implementations.empty());

    const auto path = TestFilePath("paused");
    Cleanup(path);

    WriteRawFile(path, std::vector<F32>{1.0f, 2.0f, 3.0f, 4.0f});

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime) {
            TestContext ctx("file_reader", impl.device, impl.runtime,
                            impl.provider);
            Modules::FileReader config;
            config.filepath = Platform::PathToUtf8(path);
            config.dataType = "F32";
            config.batchSize = 2;
            config.loop = false;
            config.playing = false;
            ctx.setConfig(config);

            REQUIRE(ctx.run() == Result::SUCCESS);
            auto& out = ctx.output("signal");
            REQUIRE(out.dtype() == DataType::F32);
            REQUIRE(out.shape(0) == 2);
        }
    }

    Cleanup(path);
}

TEST_CASE("FileReader module playback bounds restrict reading and looping",
          "[modules][file_reader][state][bounds]") {
    auto implementations = Registry::ListAvailableModules("file_reader");
    REQUIRE(!implementations.empty());

    const auto path = TestFilePath("bounds");
    Cleanup(path);
    WriteRawFile(path, std::vector<F32>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("file_reader", impl.device, impl.runtime, impl.provider);
            Modules::FileReader config;
            config.filepath = Platform::PathToUtf8(path);
            config.dataType = "F32";
            config.batchSize = 2;
            config.loop = true;
            config.playing = true;
            config.startPosition = 0.25f;
            config.endPosition = 0.75f;
            ctx.setConfig(config);

            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            auto& out = ctx.output("signal");
            REQUIRE(out.at<F32>(0) == 2.0f);
            REQUIRE(out.at<F32>(1) == 3.0f);

            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(out.at<F32>(0) == 4.0f);
            REQUIRE(out.at<F32>(1) == 5.0f);

            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(out.at<F32>(0) == 2.0f);
            REQUIRE(out.at<F32>(1) == 3.0f);
            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }

    Cleanup(path);
}

TEST_CASE("FileReader module validation rejects invalid playback bounds",
          "[modules][file_reader][validation][bounds]") {
    auto implementations = Registry::ListAvailableModules("file_reader");
    REQUIRE(!implementations.empty());

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            Modules::FileReader config;
            config.startPosition = -0.1f;
            RequireFileReaderValidationError(impl, config);

            config = {};
            config.endPosition = 1.5f;
            RequireFileReaderValidationError(impl, config);

            config = {};
            config.startPosition = 0.5f;
            config.endPosition = 0.5f;
            RequireFileReaderValidationError(impl, config);

            config = {};
            config.startPosition = 0.7f;
            config.endPosition = 0.3f;
            RequireFileReaderValidationError(impl, config);
        }
    }
}

TEST_CASE("FileReader module zeroes short trimmed frames",
          "[modules][file_reader][bounds]") {
    auto implementations = Registry::ListAvailableModules("file_reader");
    REQUIRE(!implementations.empty());

    const auto path = TestFilePath("short_trim");
    Cleanup(path);
    WriteRawFile(path, std::vector<F32>{10.0f, 20.0f, 30.0f, 40.0f});

    for (const auto& impl : implementations) {
        DYNAMIC_SECTION("Device: " << impl.device
                        << " Runtime: " << impl.runtime
                        << " Provider: " << impl.provider) {
            TestContext ctx("file_reader", impl.device, impl.runtime, impl.provider);
            Modules::FileReader config;
            config.filepath = Platform::PathToUtf8(path);
            config.dataType = "F32";
            config.batchSize = 2;
            config.loop = false;
            config.playing = true;
            config.startPosition = 0.0f;
            config.endPosition = 1.0f;
            ctx.setConfig(config);

            REQUIRE(ctx.start() == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            auto& out = ctx.output("signal");
            REQUIRE(out.at<F32>(0) == 10.0f);
            REQUIRE(out.at<F32>(1) == 20.0f);

            config.startPosition = 0.5f;
            config.endPosition = 0.75f;
            REQUIRE(ctx.reconfigure(config) == Result::SUCCESS);
            REQUIRE(ctx.compute() == Result::SUCCESS);
            REQUIRE(out.at<F32>(0) == 30.0f);
            REQUIRE(out.at<F32>(1) == 0.0f);
            REQUIRE(ctx.stop() == Result::SUCCESS);
        }
    }

    Cleanup(path);
}
