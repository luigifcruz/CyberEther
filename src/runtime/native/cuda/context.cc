#include <jetstream/runtime_context_native_cuda.hh>
#include <jetstream/backend/base.hh>
#include <jetstream/backend/devices/cuda/helpers.hh>

#include <atomic>
#include <utility>

#include "context.hh"
#include "runtime/helpers.hh"

namespace Jetstream {

namespace {

std::atomic<U64> loadedModules = 0;

}  // namespace

U64 detail::LoadedCudaModuleCount() {
    return loadedModules.load(std::memory_order_relaxed);
}

struct NativeCudaRuntimeContext::Impl {
    struct KernelState {
        CUfunction function = nullptr;
        CUmodule module = nullptr;
        CUcontext context = nullptr;

        KernelState() = default;
        KernelState(KernelState&& other) noexcept
            : function(other.function), module(std::exchange(other.module, nullptr)), context(other.context) {}

        ~KernelState() {
            unload();
        }

        Result unload() {
            if (!module) {
                return Result::SUCCESS;
            }
            JST_CUDA_CHECK(cuCtxPushCurrent(context), [&]{
                JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't activate module context: {}.", err);
            });
            const auto result = cuModuleUnload(std::exchange(module, nullptr));
            if (result == CUDA_SUCCESS) {
                loadedModules.fetch_sub(1, std::memory_order_relaxed);
            }
            CUcontext popped = nullptr;
            JST_CUDA_CHECK(cuCtxPopCurrent(&popped), [&]{
                JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't pop module context: {}.", err);
            });
            if (popped != context) {
                JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Unexpected module context on pop.");
                return Result::ERROR;
            }
            JST_CUDA_CHECK(result, [&]{
                JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't unload module: {}.", err);
            });

            return Result::SUCCESS;
        }
    };

    std::unordered_map<std::string, KernelState> kernels;
};

NativeCudaRuntimeContext::NativeCudaRuntimeContext() {
    pimpl = std::make_unique<Impl>();
}

NativeCudaRuntimeContext::~NativeCudaRuntimeContext() = default;

Result NativeCudaRuntimeContext::createKernel(const std::string& name,
                                              const std::string& source,
                                              const std::unordered_map<std::string, std::string>& pieces,
                                              const std::vector<std::string>& headers) {
    if (pimpl->kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Kernel name '{}' already exists.", name);
        return Result::ERROR;
    }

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

    std::string ptx(ptxSize, '\0');
    JST_NVRTC_CHECK(nvrtcGetPTX(program, ptx.data()), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't get PTX: {}", err);
    });

    // Print PTX.

    JST_TRACE("[RUNTIME_CONTEXT_NATIVE_CUDA] Generated kernel PTX ({}):\n{}", name, ptx.data());

    // Get lowered name.

    const char* loweredName = nullptr;
    JST_NVRTC_CHECK(nvrtcGetLoweredName(program, name.c_str(), &loweredName), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't get lowered name: {}", err);
    });

    const std::string kernelName = loweredName ? loweredName : "";

    // Destroy program.

    JST_NVRTC_CHECK(nvrtcDestroyProgram(&program), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't destroy program: {}", err);
    });

    if (kernelName.empty()) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Missing lowered name for '{}'.", name);
        return Result::ERROR;
    }

    return createKernelFromPtx(name, ptx, kernelName);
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

    JST_CUDA_CHECK(cuCtxGetCurrent(&kernel.context), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't query module context: {}.", err);
    });
    if (!kernel.context) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] No current context for '{}'.", name);
        return Result::ERROR;
    }
    CUmodule module = nullptr;
    JST_CUDA_CHECK(cuModuleLoadData(&module, ptx.data()), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't load module: {}.", err);
    });
    if (!module) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Missing module for '{}'.", name);
        return Result::ERROR;
    }
    kernel.module = module;
    loadedModules.fetch_add(1, std::memory_order_relaxed);

    // Get function.

    JST_CUDA_CHECK(cuModuleGetFunction(&kernel.function, module, kernelName.c_str()), [&]{
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Can't get function: {}.", err);
    });
    if (!kernel.function) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Missing function for '{}'.", name);
        return Result::ERROR;
    }

    // Store kernel.

    pimpl->kernels.emplace(name, std::move(kernel));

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

    const auto& kernel = pimpl->kernels.at(name);
    if (!kernel.module) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Kernel '{}' is pending removal.", name);
        return Result::ERROR;
    }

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
    recordKernel(name);

    return Result::SUCCESS;
}

Result NativeCudaRuntimeContext::destroyKernel(const std::string& name) {
    if (!pimpl->kernels.contains(name)) {
        JST_ERROR("[RUNTIME_CONTEXT_NATIVE_CUDA] Kernel name '{}' doesn't exist.", name);
        return Result::ERROR;
    }

    JST_CHECK(pimpl->kernels.at(name).unload());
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
