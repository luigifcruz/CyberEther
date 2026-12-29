#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/tools/snapshot.hh>

#include <string>
#include <vector>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr const char* kSamuraiKernelName = "samurai_kernel";
constexpr const char* kReplacementKernelName = "samurai_replacement";
constexpr U64 kMaxWorkItemThreads = U64{1} << 32;

Runtime::Context::Diagnostic KernelDiagnostic(const Jetstream::Samurai::Diagnostic& error, bool running) {
    Runtime::Context::Diagnostic result;
    result.healthy = false;
    result.status = error.message;
    if (error.line > 0) {
        result.line = error.line;
        if (error.column > 0) {
            result.column = error.column;
        }
    }
    if (running) {
        result.console.emplace_back("Running the previous kernel.");
    }
    result.console.push_back(error.message);
    return result;
}

void AddSpecs(Jetstream::Samurai::SpecMap& specs,
              const std::string& prefix,
              const U64 size,
              const DataType dtype,
              const Shape& shape) {
    specs[prefix + "_N"] = size;
    specs[prefix + "_RANK"] = static_cast<U64>(shape.size());
    specs[prefix + "_T"] = dtype;
    specs[prefix + "_SHAPE"] = std::vector<U64>(shape.begin(), shape.end());
    specs[prefix + "_IS_COMPLEX"] = IsDataTypeComplex(dtype);
}

void AddTensorSpecs(Jetstream::Samurai::SpecMap& specs,
                    const std::string& prefix,
                    const Tensor& tensor) {
    AddSpecs(specs, prefix, tensor.size(), tensor.dtype(), tensor.shape());
}

Result ValidateArtifact(const Jetstream::Samurai::Artifact& artifact,
                        const std::vector<DataType>& inputDtypes,
                        const std::vector<DataType>& outputDtypes,
                        const U64 workItemCount,
                        const U64 elementCount,
                        const Extent3D<U64>& maxGrid,
                        Extent3D<U64>& launchGrid) {
    if (artifact.usesPointerMemory) {
        JST_ERROR("[MODULE_SAMURAI_SAMURAI] Raw pointer memory operations are not supported.");
        return Result::ERROR;
    }

    if (artifact.pushConstantBytes > 0) {
        JST_ERROR("[MODULE_SAMURAI_SAMURAI] Scalar kernel parameters are not supported. Pass compile-time constants through (spec ...).");
        return Result::ERROR;
    }

    std::vector<Jetstream::Samurai::ParamLayout> bufferParams;
    for (const auto& param : artifact.params) {
        if (!param.isBuffer) {
            JST_ERROR("[MODULE_SAMURAI_SAMURAI] Scalar kernel parameter '{}' is not supported. Pass compile-time constants through (spec ...).",
                      param.name);
            return Result::ERROR;
        }
        bufferParams.push_back(param);
    }

    const U64 expectedBufferCount = inputDtypes.size() + outputDtypes.size();
    if (bufferParams.size() != expectedBufferCount) {
        JST_ERROR("[MODULE_SAMURAI_SAMURAI] Kernel declares {} buffer parameters, but the block has {} inputs and {} outputs.",
                  bufferParams.size(), inputDtypes.size(), outputDtypes.size());
        return Result::ERROR;
    }

    for (U64 i = 0; i < inputDtypes.size(); ++i) {
        const auto& param = bufferParams[i];
        if (param.isMutable) {
            JST_ERROR("[MODULE_SAMURAI_SAMURAI] Input buffer parameter '{}' must be read-only (Buf ...).",
                      param.name);
            return Result::ERROR;
        }
        if (param.dataType != inputDtypes[i]) {
            JST_ERROR("[MODULE_SAMURAI_SAMURAI] Input buffer parameter '{}' expects {}, but input{} has {}.",
                      param.name, DataTypeToName(param.dataType), i, DataTypeToName(inputDtypes[i]));
            return Result::ERROR;
        }
    }

    for (U64 i = 0; i < outputDtypes.size(); ++i) {
        const auto& param = bufferParams[inputDtypes.size() + i];
        if (!param.isMutable) {
            JST_ERROR("[MODULE_SAMURAI_SAMURAI] Output buffer parameter '{}' must be mutable (MutBuf ...).",
                      param.name);
            return Result::ERROR;
        }
        if (param.dataType != outputDtypes[i]) {
            JST_ERROR("[MODULE_SAMURAI_SAMURAI] Output buffer parameter '{}' expects {}, but output{} has {}.",
                      param.name, DataTypeToName(param.dataType), i, DataTypeToName(outputDtypes[i]));
            return Result::ERROR;
        }
    }

    if (workItemCount > 0 && (artifact.workgroupSize.y > 1 || artifact.workgroupSize.z > 1)) {
        JST_ERROR("[MODULE_SAMURAI_SAMURAI] Work item count {} needs a one-dimensional workgroup, but the kernel declares ({}, {}, {}).",
                  workItemCount, artifact.workgroupSize.x, artifact.workgroupSize.y, artifact.workgroupSize.z);
        return Result::ERROR;
    }

    const U64 launchCount = workItemCount > 0 ? workItemCount : elementCount;
    const U64 workgroupX = artifact.workgroupSize.x > 0 ? artifact.workgroupSize.x : 1;
    launchGrid = {
        (launchCount / workgroupX) + ((launchCount % workgroupX) != 0 ? 1 : 0),
        1,
        1,
    };

    if (launchGrid.x > maxGrid.x || launchGrid.y > maxGrid.y || launchGrid.z > maxGrid.z) {
        JST_ERROR("[MODULE_SAMURAI_SAMURAI] Launch grid ({}, {}, {}) exceeds device limit ({}, {}, {}).",
                  launchGrid.x, launchGrid.y, launchGrid.z, maxGrid.x, maxGrid.y, maxGrid.z);
        return Result::ERROR;
    }

    if (workItemCount > 0 && launchGrid.x > kMaxWorkItemThreads / workgroupX) {
        JST_ERROR("[MODULE_SAMURAI_SAMURAI] Work item count {} launches {} threads, but at most {} are supported.",
                  workItemCount, launchGrid.x * workgroupX, kMaxWorkItemThreads);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

}  // namespace

template<DeviceType D>
struct SamuraiImplSamurai : public SamuraiImpl,
                            public SamuraiRuntimeContext<D>,
                            public Scheduler::Context {
 public:
    Result create() final;
    Result reconfigure() final;
    Runtime::Context::Diagnostic diagnostic() const final;

    Result computeInitialize() override;
    void computePlan(Jetstream::Samurai::Plan& plan) const override;
    void computeCommit() override;
    Result computeDeinitialize() override;

 private:
    Result loadKernel(const std::string& source, Jetstream::Samurai::Diagnostic& diagnostic);
    void publishKernelStatus();

    std::string activeKernel;
    bool kernelSubmitted = false;
    Tools::Snapshot<Runtime::Context::Diagnostic> kernelDiagnostic;
    Jetstream::Samurai::SpecMap specs;
    std::vector<const Tensor*> bufferPointers;
    Extent3D<U64> launchGrid = {1, 1, 1};
};

template<DeviceType D>
Result SamuraiImplSamurai<D>::create() {
    JST_CHECK(SamuraiImpl::create());

    kernelDiagnostic.publish({});
    specs.clear();
    bufferPointers.clear();
    bufferPointers.reserve(inputTensors.size() + outputTensors.size());

    for (U64 i = 0; i < inputTensors.size(); ++i) {
        AddTensorSpecs(specs, "IN" + std::to_string(i), inputTensors[i]);
        bufferPointers.push_back(&inputTensors[i]);
    }

    for (U64 i = 0; i < outputTensors.size(); ++i) {
        AddTensorSpecs(specs, "OUT" + std::to_string(i), outputTensors[i]);
        bufferPointers.push_back(&outputTensors[i]);
    }

    if (!outputTensors.empty()) {
        specs["N"] = outputTensors[0].size();
        specs["T"] = outputTensors[0].dtype();
    } else if (!inputTensors.empty()) {
        specs["N"] = inputTensors[0].size();
        specs["T"] = inputTensors[0].dtype();
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Runtime::Context::Diagnostic SamuraiImplSamurai<D>::diagnostic() const {
    return kernelDiagnostic.get();
}

template<DeviceType D>
void SamuraiImplSamurai<D>::publishKernelStatus() {
    if (source == "editor" && code != kernelSource) {
        return;
    }
    kernelDiagnostic.publish({.status = kernelSubmitted ? "Running." : "Ready."});
}

template<DeviceType D>
Result SamuraiImplSamurai<D>::computeInitialize() {
    Jetstream::Samurai::Diagnostic error;
    const auto result = loadKernel(kernelSource, error);
    if (result == Result::ERROR && !error.message.empty()) {
        kernelDiagnostic.publish(KernelDiagnostic(error, false));
    } else if (result == Result::SUCCESS) {
        publishKernelStatus();
    }
    return result;
}

template<DeviceType D>
Result SamuraiImplSamurai<D>::loadKernel(const std::string& source, Jetstream::Samurai::Diagnostic& diagnostic) {
    const std::string next = activeKernel == kSamuraiKernelName ? kReplacementKernelName : kSamuraiKernelName;
    Jetstream::Samurai::Artifact artifact;
    const auto creation = this->createKernel(next, source, specs, artifact, diagnostic);
    if (creation != Result::SUCCESS) {
        if (diagnostic.message.empty()) {
            diagnostic.message = JST_LOG_LAST_ERROR();
        }
        return creation;
    }

    std::vector<DataType> inputDtypes;
    inputDtypes.reserve(inputTensors.size());
    for (const auto& tensor : inputTensors) {
        inputDtypes.push_back(tensor.dtype());
    }

    std::vector<DataType> outputDtypes;
    outputDtypes.reserve(outputTensors.size());
    for (const auto& tensor : outputTensors) {
        outputDtypes.push_back(tensor.dtype());
    }

    const U64 elementCount = !outputTensors.empty()
                                 ? outputTensors[0].size()
                                 : (!inputTensors.empty() ? inputTensors[0].size() : 0);

    Extent3D<U64> grid;
    const auto validation = ValidateArtifact(artifact,
                                             inputDtypes,
                                             outputDtypes,
                                             workItemCount,
                                             elementCount,
                                             this->maxGridSize(),
                                             grid);
    if (validation != Result::SUCCESS) {
        const auto message = JST_LOG_LAST_ERROR();
        JST_CHECK(this->destroyKernel(next));
        diagnostic.message = message;
        return validation;
    }
    if (!activeKernel.empty()) {
        const auto result = this->destroyKernel(activeKernel);
        if (result != Result::SUCCESS) {
            JST_CHECK(this->destroyKernel(next));
            return result;
        }
    }
    activeKernel = next;
    launchGrid = grid;
    kernelSubmitted = false;

    return Result::SUCCESS;
}

template<DeviceType D>
Result SamuraiImplSamurai<D>::reconfigure() {
    JST_CHECK(SamuraiImpl::reconfigure());
    if (activeKernel.empty()) {
        return Result::RECREATE;
    }

    const auto& config = *candidate();
    if (validatedKernelSource != kernelSource) {
        Jetstream::Samurai::Diagnostic error;
        const auto result = loadKernel(validatedKernelSource, error);
        if (result == Result::ERROR && !error.message.empty()) {
            kernelDiagnostic.publish(KernelDiagnostic(error, true));
            code = config.code;
            return Result::SUCCESS;
        }
        JST_CHECK(result);
        kernelSource = validatedKernelSource;
    }
    code = config.code;
    publishKernelStatus();

    return Result::SUCCESS;
}

template<DeviceType D>
void SamuraiImplSamurai<D>::computePlan(Jetstream::Samurai::Plan& plan) const {
    if (launchGrid.x == 0 || launchGrid.y == 0 || launchGrid.z == 0) {
        return;
    }

    plan.dispatch(activeKernel, launchGrid, bufferPointers);
}

template<DeviceType D>
void SamuraiImplSamurai<D>::computeCommit() {
    if (!kernelSubmitted) {
        kernelSubmitted = true;
        publishKernelStatus();
    }
}

template<DeviceType D>
Result SamuraiImplSamurai<D>::computeDeinitialize() {
    if (!activeKernel.empty()) {
        JST_CHECK(this->destroyKernel(activeKernel));
        activeKernel.clear();
    }

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(SamuraiImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(SamuraiImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(SamuraiImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
