#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/backend/base.hh>
#include <jetstream/backend/devices/cuda/helpers.hh>

#include "runtime/helpers.hh"

namespace Jetstream {

struct NativeCudaRuntimeContext::Impl {
    struct KernelState {
        CUfunction function;
        CUmodule module;
    };

    std::unordered_map<std::string, KernelState> kernels;
};

NativeCudaRuntimeContext::NativeCudaRuntimeContext() {
    pimpl = std::make_unique<Impl>();
}

NativeCudaRuntimeContext::~NativeCudaRuntimeContext() {
    pimpl.reset();
}

Result NativeCudaRuntimeContext::createKernel(const std::string& name,
                                              const std::string& source,
                                              const std::unordered_map<std::string, std::string>& pieces,
                                              const std::vector<std::string>& headers) {
    if (pimpl->kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Kernel name '{}' already exists.", name);
        return Result::ERROR;
    }

    Impl::KernelState kernel;

    std::string expandedSource = source;
    if (!pieces.empty()) {
        JST_CHECK(ExpandSourcePieces(source, pieces, expandedSource));
        JST_TRACE("[RUNTIME_CONTEXT_NATIVE_CUDA] Expanded kernel source ({}):\n{}", name, expandedSource);
    }

    // Create program.

    nvrtcProgram program;
    JST_NVRTC_CHECK(nvrtcCreateProgram(&program, expandedSource.c_str(), nullptr, 0, nullptr, nullptr), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't create program: {}", err);
    });

    // Load headers into program.

    (void)headers;  // TODO: Implement header loading.

    // Add name expression.

    JST_NVRTC_CHECK(nvrtcAddNameExpression(program, name.c_str()), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't add name expression: {}", err);
    });

    // Compile program.

    std::string cc = Backend::State<DeviceType::CUDA>()->getComputeCapability();
    std::string arch = jst::fmt::format("--gpu-architecture=compute_{}", cc);

    const std::vector<const char*> options = {
        arch.c_str(),
        "--std=c++20"
    };

    JST_TRACE("[RUNTIME_CONTEXT_NATIVE_CUDA] Compiling kernel with options: {}", options);

    JST_NVRTC_CHECK(nvrtcCompileProgram(program, options.size(), options.data()), [&]{
        size_t logSize;
        nvrtcGetProgramLogSize(program, &logSize);
        std::vector<char> log(logSize);
        nvrtcGetProgramLog(program, log.data());
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't compile program:\n{}", log.data());
    });

    // Get PTX.

    size_t ptxSize;
    JST_NVRTC_CHECK(nvrtcGetPTXSize(program, &ptxSize), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't get PTX size: {}", err);
    });

    std::vector<char> ptx(ptxSize);
    JST_NVRTC_CHECK(nvrtcGetPTX(program, ptx.data()), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't get PTX: {}", err);
    });

    // Print PTX.

    JST_TRACE("[RUNTIME_CONTEXT_NATIVE_CUDA] Generated kernel PTX ({}):\n{}", name, ptx.data());

    // Get lowered name.

    const char* loweredName;
    JST_NVRTC_CHECK(nvrtcGetLoweredName(program, name.c_str(), &loweredName), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't get lowered name: {}", err);
    });

    // Create module.

    JST_CUDA_CHECK(cuModuleLoadData(&kernel.module, ptx.data()), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't load module: {}", err);
    });

    // Get function.

    JST_CUDA_CHECK(cuModuleGetFunction(&kernel.function, kernel.module, loweredName), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't get function: {}", err);
    });

    // Destroy program.

    JST_NVRTC_CHECK(nvrtcDestroyProgram(&program), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't destroy program: {}", err);
    });

    // Store kernel.

    pimpl->kernels[name] = kernel;

    return Result::SUCCESS;
}

Result NativeCudaRuntimeContext::createKernelFromPtx(const std::string& name,
                                                     const std::string& ptx,
                                                     const std::string& kernelName) {
    if (pimpl->kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Kernel name '{}' already exists.", name);
        return Result::ERROR;
    }

    Impl::KernelState kernel;

    // Create module.

    JST_CUDA_CHECK(cuModuleLoadData(&kernel.module, ptx.data()), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't load module: {}", err);
    });

    // Get function.

    JST_CUDA_CHECK(cuModuleGetFunction(&kernel.function, kernel.module, kernelName.c_str()), [&]{
        if (cuModuleUnload(kernel.module) != CUDA_SUCCESS) {
            JST_WARN("[RUNTIME_CONTEXT_NATIVE_CUDA] Failed to unload module for '{}'.", name);
        }
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't get function: {}", err);
    });

    // Store kernel.

    pimpl->kernels[name] = kernel;

    return Result::SUCCESS;
}

Result NativeCudaRuntimeContext::createKernelFromSamurai(const std::string& name,
                                                         const std::string& source,
                                                         const Samurai::SpecMap& specs) {
    Samurai::Artifact artifact;
    return createKernelFromSamurai(name, source, specs, artifact);
}

Result NativeCudaRuntimeContext::createKernelFromSamurai(const std::string& name,
                                                         const std::string& source,
                                                         const Samurai::SpecMap& specs,
                                                         Samurai::Artifact& artifact) {
    Samurai::Diagnostic diagnostic;
    return createKernelFromSamurai(name, source, specs, artifact, diagnostic);
}

Result NativeCudaRuntimeContext::createKernelFromSamurai(const std::string& name,
                                                         const std::string& source,
                                                         const Samurai::SpecMap& specs,
                                                         Samurai::Artifact& artifact,
                                                         Samurai::Diagnostic& diagnostic) {
    Samurai::Options options;
    options.target = Samurai::Target::PTX;
    options.arch = jst::fmt::format("sm_{}", Backend::State<DeviceType::CUDA>()->getComputeCapability());

    JST_CHECK(Samurai::Compile(source, specs, options, artifact, diagnostic));
    JST_CHECK(Backend::State<DeviceType::CUDA>()->activate());

    JST_TRACE("[RUNTIME_CONTEXT_NATIVE_CUDA] Generated Samurai PTX ({}):\n{}", name, artifact.ptx);

    return createKernelFromPtx(name, artifact.ptx, artifact.kernelName);
}

Result NativeCudaRuntimeContext::scheduleKernel(const std::string& name,
                                                const cudaStream_t& stream,
                                                const Extent3D<U64>& grid,
                                                const Extent3D<U64>& block,
                                                void** arguments) {
    if (!pimpl->kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Kernel name '{}' doesn't exist.", name);
        return Result::ERROR;
    }

    auto& kernel = pimpl->kernels[name];

    const auto result = cuLaunchKernel(kernel.function,
                                       grid.x,
                                       grid.y,
                                       grid.z,
                                       block.x,
                                       block.y,
                                       block.z,
                                       0,
                                       stream,
                                       arguments,
                                       nullptr);
    JST_CUDA_CHECK_RESULT(result, Result::DEVICE_ERROR, [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't launch kernel '{}': {}.", name, err);
    });

    return Result::SUCCESS;
}

Result NativeCudaRuntimeContext::destroyKernel(const std::string& name) {
    if (!pimpl->kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Kernel name '{}' doesn't exist.", name);
        return Result::ERROR;
    }

    auto& kernel = pimpl->kernels[name];

    JST_CUDA_CHECK(cuModuleUnload(kernel.module), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't unload module: {}", err);
    });

    pimpl->kernels.erase(name);

    return Result::SUCCESS;
}

Result NativeCudaRuntimeContext::computeInitialize() {
    return Result::SUCCESS;
}

Result NativeCudaRuntimeContext::computeSubmit(const cudaStream_t&) {
    return Result::SUCCESS;
}

Result NativeCudaRuntimeContext::submitPlan(const cudaStream_t&) {
    return Result::ERROR;
}

Result NativeCudaRuntimeContext::computeDeinitialize() {
    return Result::SUCCESS;
}

}  // namespace Jetstream
