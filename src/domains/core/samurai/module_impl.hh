#ifndef JETSTREAM_DOMAINS_CORE_SAMURAI_MODULE_IMPL_HH
#define JETSTREAM_DOMAINS_CORE_SAMURAI_MODULE_IMPL_HH

#include <string>
#include <vector>

#include <jetstream/detail/module_impl.hh>
#include <jetstream/domains/core/samurai/module.hh>
#include <jetstream/memory/axis.hh>

namespace Jetstream::Modules {

struct SamuraiImpl : public Module::Impl, public DynamicConfig<Samurai> {
 public:
    Result validate() override;
    Result define() override;
    Result create() override;
    Result destroy() override;
    Result reconfigure() override;

 protected:
    struct OutputPlan {
        DataType dtype = DataType::None;
        Shape shape;
        U64 elementCount = 0;
        U64 sizeBytes = 0;
        SignalAxesLayout axesLayout;
    };

    static std::string inputPortName(U64 index);
    static std::string outputPortName(U64 index);
    static void normalizeOutputSpecs(Samurai& config);

    std::vector<Tensor> inputTensors;
    std::vector<Tensor> outputTensors;

    std::string validatedKernelSource;
    std::vector<OutputPlan> validatedOutputPlans;

    std::string kernelSource;
    std::vector<OutputPlan> outputPlans;
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_CORE_SAMURAI_MODULE_IMPL_HH
