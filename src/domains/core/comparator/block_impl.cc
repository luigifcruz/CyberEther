#include <jetstream/domains/core/comparator/block.hh>
#include <jetstream/detail/block_impl.hh>

#include <jetstream/domains/core/comparator/module.hh>

#include <algorithm>

namespace Jetstream::Blocks {

namespace {

constexpr U64 kMaxComparatorInputs = 16;

}  // namespace

struct ComparatorImpl : public Block::Impl, public DynamicConfig<Blocks::Comparator> {
    Result validate() override;
    Result configure() override;
    Result define() override;
    Result create() override;

 protected:
    std::shared_ptr<Modules::Comparator> moduleConfig = std::make_shared<Modules::Comparator>();
};

Result ComparatorImpl::validate() {
    const auto& config = *candidate();

    if (config.inputCount < 2 || config.inputCount > kMaxComparatorInputs) {
        JST_ERROR("[BLOCK_COMPARATOR] Input count must be between 2 and {} (got {}).",
                  kMaxComparatorInputs,
                  config.inputCount);
        return Result::ERROR;
    }

    if (config.inputCount < inputCount) {
        for (U64 i = config.inputCount; i < inputCount; ++i) {
            const auto port = jst::fmt::format("input{}", i);
            if (inputs().contains(port)) {
                JST_ERROR("[BLOCK_COMPARATOR] Disconnect '{}' before reducing input count.",
                          port);
                return Result::ERROR;
            }
        }
    }

    if (inputCount != config.inputCount) {
        return Result::RECREATE;
    }

    return Result::SUCCESS;
}

Result ComparatorImpl::configure() {
    moduleConfig->inputCount = inputCount;
    moduleConfig->tolerance = tolerance;

    return Result::SUCCESS;
}

Result ComparatorImpl::define() {
    const auto& config = *candidate();
    const U64 interfaceInputCount = std::min(config.inputCount, kMaxComparatorInputs);

    JST_CHECK(defineInterfaceOutput("error",
                                    "Error",
                                    "Per-element absolute difference against the reference input."));

    for (U64 i = 0; i < interfaceInputCount; ++i) {
        const auto index = std::to_string(i);
        const auto label = i == 0 ? std::string("Reference") : ("Input " + index);
        const auto description = i == 0
            ? std::string("Reference tensor other inputs are compared against.")
            : ("Tensor compared against the reference input.");
        JST_CHECK(defineInterfaceInput(jst::fmt::format("input{}", i), label, description));
    }

    JST_CHECK(defineInterfaceConfig("inputCount",
                                    "Input Count",
                                    "Number of tensors to compare (2 to 16).",
                                    {{"type", "uint"}}));
    JST_CHECK(defineInterfaceConfig("tolerance",
                                    "Tolerance",
                                    "Maximum allowed absolute difference for a PASS result.",
                                    {{"type", "float"}, {"precision", 9}}));

    JST_CHECK(defineInterfaceMetric("maxDiff",
                                    "Max Diff",
                                    "Largest absolute difference observed in the latest buffer.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto maxDiff = moduleReadout<F64>("comparator", "maxDiff");
            if (!maxDiff) {
                return std::string("n/a");
            }
            return jst::fmt::format("{:.3g}", *maxDiff);
        }));

    JST_CHECK(defineInterfaceMetric("meanDiff",
                                    "Mean Diff",
                                    "Mean absolute difference observed in the latest buffer.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto meanDiff = moduleReadout<F64>("comparator", "meanDiff");
            if (!meanDiff) {
                return std::string("n/a");
            }
            return jst::fmt::format("{:.3g}", *meanDiff);
        }));

    JST_CHECK(defineInterfaceMetric("mse",
                                    "MSE",
                                    "Mean squared error observed in the latest buffer.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto mse = moduleReadout<F64>("comparator", "mse");
            if (!mse) {
                return std::string("n/a");
            }
            return jst::fmt::format("{:.3g}", *mse);
        }));

    JST_CHECK(defineInterfaceMetric("match",
                                    "Match",
                                    "Whether the latest comparison stayed within tolerance.",
                                    {{"type", "label"}},
        [this]() -> std::any {
            const auto match = moduleReadout<bool>("comparator", "match");
            if (!match) {
                return std::string("N/A");
            }
            return std::string(*match ? "PASS" : "FAIL");
        }));

    return Result::SUCCESS;
}

Result ComparatorImpl::create() {
    TensorMap moduleInputs;
    for (U64 i = 0; i < inputCount; ++i) {
        const auto port = jst::fmt::format("input{}", i);
        moduleInputs[port] = inputs().at(port);
    }

    JST_CHECK(moduleCreate("comparator", moduleConfig, moduleInputs));
    JST_CHECK(moduleExposeOutput("error", {"comparator", "error"}));

    return Result::SUCCESS;
}

JST_REGISTER_BLOCK(ComparatorImpl, {"comparator"});

}  // namespace Jetstream::Blocks
