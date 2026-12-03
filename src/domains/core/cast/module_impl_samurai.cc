#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <cstdint>
#include <limits>
#include <string>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kThreadsPerBlock = 256;
constexpr U64 kMaxGridSizeX = std::numeric_limits<I32>::max();
constexpr const char* kKernelName = "cast_kernel";

const char* SamuraiScalarType(const DataType& dtype) {
    switch (dtype) {
        case DataType::F32:
        case DataType::CF32:
            return "F32";
        case DataType::F64:
        case DataType::CF64:
            return "F64";
        case DataType::I8:
        case DataType::CI8:
            return "I8";
        case DataType::U8:
        case DataType::CU8:
            return "U8";
        case DataType::I16:
        case DataType::CI16:
            return "I16";
        case DataType::U16:
        case DataType::CU16:
            return "U16";
        case DataType::I32:
        case DataType::CI32:
            return "I32";
        case DataType::U32:
        case DataType::CU32:
            return "U32";
        case DataType::I64:
        case DataType::CI64:
            return "I64";
        case DataType::U64:
        case DataType::CU64:
            return "U64";
        default:
            return nullptr;
    }
}

bool NeedsDoubleWork(const DataType& dtype) {
    switch (dtype) {
        case DataType::F64:
        case DataType::CF64:
        case DataType::I32:
        case DataType::CI32:
        case DataType::U32:
        case DataType::CU32:
        case DataType::I64:
        case DataType::CI64:
        case DataType::U64:
        case DataType::CU64:
            return true;
        default:
            return false;
    }
}

std::string MakeFloatLiteral(const F64 value, const bool doublePrecision) {
    std::string literal = jst::fmt::format("{:.17g}", value);
    if (literal.find_first_of(".eE") == std::string::npos) {
        literal += ".0";
    }
    return doublePrecision ? literal : (literal + "f");
}

std::string EmitDecodeExpr(const std::string& valExpr, const CastImpl::Scale& inputScale) {
    if (inputScale.isUnsigned) {
        return jst::fmt::format(
            "(cast I64 (- (cast U64 {0}) (<< 1u64 {1}u64)))",
            valExpr, inputScale.bits - 1
        );
    }
    return jst::fmt::format("(cast I64 {0})", valExpr);
}

std::string EmitEncodeExpr(const std::string& valExpr,
                           const char* outScalar,
                           const CastImpl::Scale& outputScale) {
    if (outputScale.isUnsigned) {
        return jst::fmt::format(
            "(cast {0} (+ (cast U64 {1}) (<< 1u64 {2}u64)))",
            outScalar, valExpr, outputScale.bits - 1
        );
    }
    return jst::fmt::format("(cast {0} {1})", outScalar, valExpr);
}

std::string EmitConvertScalarBindings(const std::string& inVar,
                                      const std::string& outVar,
                                      const DataType& inputDtype,
                                      const DataType& outputDtype,
                                      const CastImpl::Scale& inputScale,
                                      const CastImpl::Scale& outputScale) {
    const char* outScalar = SamuraiScalarType(outputDtype);
    const bool doubleWork = NeedsDoubleWork(inputDtype) || NeedsDoubleWork(outputDtype);
    const bool doubleOut = (outputDtype == DataType::F64 || outputDtype == DataType::CF64);
    const char* workType = doubleWork ? "F64" : "F32";

    if (!inputScale.integer && !outputScale.integer) {
        return jst::fmt::format("({0} (cast {1} {2}))", outVar, outScalar, inVar);
    }

    if (!outputScale.integer) {
        const std::string invScale = MakeFloatLiteral(1.0 / inputScale.fullScale, doubleOut);
        return jst::fmt::format(
            "({0} (* (cast {1} {2}) {3}))",
            outVar, outScalar, EmitDecodeExpr(inVar, inputScale), invScale
        );
    }

    if (!inputScale.integer) {
        const I64 outputMax = std::numeric_limits<I64>::max() >> (64 - outputScale.bits);
        const std::string gain = MakeFloatLiteral(outputScale.fullScale, doubleWork);
        const std::string negGain = MakeFloatLiteral(-outputScale.fullScale, doubleWork);
        const std::string zero = doubleWork ? "0.0" : "0.0f";
        const std::string p = outVar;
        if (outputScale.bits == 64) {
            return jst::fmt::format(
                "({0}_raw (cast {1} {2}))\n"
                "            ({0}_lvl (select (!= {0}_raw {0}_raw) {3} {0}_raw))\n"
                "            ({0}_prod (* {0}_lvl {4}))\n"
                "            ({0}_hi (>= {0}_prod {4}))\n"
                "            ({0}_lo (<= {0}_prod {6}))\n"
                "            ({0}_satF (select {0}_hi 4611686018427387904.0 -4611686018427387904.0))\n"
                "            ({0}_satHalf (cast I64 {0}_satF))\n"
                "            ({0}_satVal (+ {0}_satHalf (select {0}_hi (- {0}_satHalf (cast I64 1)) {0}_satHalf)))\n"
                "            ({0}_inRange (and (not {0}_hi) (not {0}_lo)))\n"
                "            ({0}_scl (rint (select {0}_inRange {0}_prod {3})))\n"
                "            ({0}_q (select {0}_inRange (cast I64 {0}_scl) {0}_satVal))\n"
                "            ({0} {7})",
                p, workType, inVar, zero, gain, outputMax, negGain,
                EmitEncodeExpr(p + "_q", outScalar, outputScale)
            );
        }
        return jst::fmt::format(
            "({0}_raw (cast {1} {2}))\n"
            "            ({0}_lvl (select (!= {0}_raw {0}_raw) {3} {0}_raw))\n"
            "            ({0}_prod (* {0}_lvl {4}))\n"
            "            ({0}_inRange (and (< {0}_prod {4}) (> {0}_prod {6})))\n"
            "            ({0}_scl (rint (select {0}_inRange {0}_prod {3})))\n"
            "            ({0}_min (- (cast I64 -{5}) (cast I64 1)))\n"
            "            ({0}_q (select (or (>= {0}_prod {4}) (>= {0}_scl {4}))\n"
            "                     (cast I64 {5})\n"
            "                     (select (or (<= {0}_prod {6}) (< {0}_scl {6}))\n"
            "                       {0}_min\n"
            "                       (cast I64 {0}_scl))))\n"
            "            ({0} {7})",
            p, workType, inVar, zero, gain, outputMax, negGain,
            EmitEncodeExpr(p + "_q", outScalar, outputScale)
        );
    }

    const I64 shift = static_cast<I64>(outputScale.bits) - static_cast<I64>(inputScale.bits);
    const std::string p = outVar;
    if (shift >= 0) {
        return jst::fmt::format(
            "({0}_q (* {1} (cast I64 {2})))\n"
            "            ({0} {3})",
            p, EmitDecodeExpr(inVar, inputScale), I64{1} << shift,
            EmitEncodeExpr(p + "_q", outScalar, outputScale)
        );
    }

    const I64 outputMax = std::numeric_limits<I64>::max() >> (64 - outputScale.bits);
    const I64 rshift = -shift;
    return jst::fmt::format(
        "({0}_lvl {1})\n"
        "            ({0}_q0 (>> {0}_lvl (cast I64 {2})))\n"
        "            ({0}_rem (- {0}_lvl (* {0}_q0 (cast I64 {3}))))\n"
        "            ({0}_half (cast I64 {4}))\n"
        "            ({0}_up (or (> {0}_rem {0}_half)\n"
        "                        (and (== {0}_rem {0}_half)\n"
        "                             (!= (& {0}_q0 (cast I64 1)) (cast I64 0)))))\n"
        "            ({0}_q1 (select {0}_up (+ {0}_q0 (cast I64 1)) {0}_q0))\n"
        "            ({0}_q (select (< {0}_q1 (cast I64 {5})) {0}_q1 (cast I64 {5})))\n"
        "            ({0} {6})",
        p, EmitDecodeExpr(inVar, inputScale), rshift, I64{1} << rshift,
        I64{1} << (rshift - 1), outputMax,
        EmitEncodeExpr(p + "_q", outScalar, outputScale)
    );
}

std::string BuildCastSamuraiSource(const Tensor& input,
                                   const DataType& outputDtype,
                                   const CastImpl::Scale& inputScale,
                                   const CastImpl::Scale& outputScale) {
    const char* inScalar = SamuraiScalarType(input.dtype());
    const char* outScalar = SamuraiScalarType(outputDtype);
    const bool inputComplex = IsDataTypeComplex(input.dtype());
    const bool outputComplex = IsDataTypeComplex(outputDtype);

    std::string indexSetup;
    if (!input.contiguous()) {
        indexSetup += "        (let ((rem idx)\n"
                      "              (acc inputOffset))\n";
        for (Index ax = input.rank(); ax > 0; --ax) {
            const Index cur = ax - 1;
            indexSetup += jst::fmt::format(
                "          (let ((coord (% rem {0}u64)))\n"
                "            (set! rem (/ rem {0}u64))\n"
                "            (+= acc (* coord {1}u64)))\n",
                input.shape(cur), input.stride(cur)
            );
        }
        indexSetup += "          (set! srcIdx acc))\n";
    }

    std::string convertAndStore;
    if (inputComplex) {
        const std::string convRe = EmitConvertScalarBindings(
            "inRe", "outRe", input.dtype(), outputDtype, inputScale, outputScale);
        const std::string convIm = EmitConvertScalarBindings(
            "inIm", "outIm", input.dtype(), outputDtype, inputScale, outputScale);
        convertAndStore = jst::fmt::format(
            "        (let ((inRe (load input (* srcIdx 2u64)))\n"
            "              (inIm (load input (+ (* srcIdx 2u64) 1u64)))\n"
            "              {0}\n"
            "              {1})\n"
            "          (store output (* idx 2u64) outRe)\n"
            "          (store output (+ (* idx 2u64) 1u64) outIm))\n",
            convRe, convIm
        );
    } else if (outputComplex) {
        const std::string convRe = EmitConvertScalarBindings(
            "inVal", "outRe", input.dtype(), outputDtype, inputScale, outputScale);
        const std::string zeroIm = outputScale.integer
            ? EmitEncodeExpr("(cast I64 0)", outScalar, outputScale)
            : jst::fmt::format("(cast {0} 0.0f)", outScalar);
        convertAndStore = jst::fmt::format(
            "        (let ((inVal (load input srcIdx))\n"
            "              {0})\n"
            "          (store output (* idx 2u64) outRe)\n"
            "          (store output (+ (* idx 2u64) 1u64) {1}))\n",
            convRe, zeroIm
        );
    } else {
        const std::string convVal = EmitConvertScalarBindings(
            "inVal", "outVal", input.dtype(), outputDtype, inputScale, outputScale);
        convertAndStore = jst::fmt::format(
            "        (let ((inVal (load input srcIdx))\n"
            "              {0})\n"
            "          (store output idx outVal))\n",
            convVal
        );
    }

    return jst::fmt::format(
        "(kernel cast_kernel\n"
        "  (workgroup 256 1 1)\n"
        "  (params\n"
        "    (input       (Buf {0}))\n"
        "    (output      (MutBuf {1}))\n"
        "    (inputOffset U64))\n"
        "  (let ((idx gid.x))\n"
        "    (when (< idx {2}u64)\n"
        "      (let ((srcIdx (+ inputOffset idx)))\n"
        "{3}"
        "{4}"
        "      ))))\n",
        inScalar, outScalar, input.size(), indexSetup, convertAndStore
    );
}

}  // namespace

template<DeviceType D>
struct CastImplSamurai : public CastImpl,
                         public SamuraiRuntimeContext<D>,
                         public Scheduler::Context {
 public:
    using Handle = typename SamuraiRuntimeContext<D>::Handle;

    Result validate() final;
    Result create() final;
    Result computeInitialize() override;
    Result computeSubmit(const Handle& handle) override;
    Result computeDeinitialize() override;

 private:
    bool kernelCreated = false;
    std::string kernelSource;
};

template<DeviceType D>
Result CastImplSamurai<D>::validate() {
    JST_CHECK(CastImpl::validate());

    if (!inputs().contains("buffer")) {
        return Result::SUCCESS;
    }

    const Tensor& candidateInput = inputs().at("buffer").tensor;
    if (!candidateInput.validShape() || candidateInput.size() == 0) {
        return Result::SUCCESS;
    }

    if (validatedBypass) {
        return Result::SUCCESS;
    }

    const U64 blockCount = validatedOutputElementCount / kThreadsPerBlock +
                           (validatedOutputElementCount % kThreadsPerBlock != 0);
    if (blockCount > kMaxGridSizeX) {
        JST_ERROR("[MODULE_CAST_SAMURAI] Output size exceeds device grid limit.");
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result CastImplSamurai<D>::create() {
    JST_CHECK(CastImpl::create());

    if (bypass) {
        return Result::SUCCESS;
    }

    kernelSource = BuildCastSamuraiSource(input, outputDtype, inputScale, outputScale);
    return Result::SUCCESS;
}

template<DeviceType D>
Result CastImplSamurai<D>::computeInitialize() {
    if (bypass) {
        return Result::SUCCESS;
    }

    JST_CHECK(this->createKernel(kKernelName, kernelSource));
    kernelCreated = true;
    return Result::SUCCESS;
}

template<DeviceType D>
Result CastImplSamurai<D>::computeSubmit(const Handle& handle) {
    if (bypass || output.size() == 0) {
        return Result::SUCCESS;
    }

    const U64 inputOffset = input.offset();
    const Extent3D<U64> grid = {
        (output.size() + kThreadsPerBlock - 1) / kThreadsPerBlock,
        1,
        1,
    };
    return this->scheduleKernel(kKernelName, handle, grid, {&input, &output},
                                &inputOffset, sizeof(inputOffset));
}

template<DeviceType D>
Result CastImplSamurai<D>::computeDeinitialize() {
    if (kernelCreated) {
        JST_CHECK(this->destroyKernel(kKernelName));
    }
    kernelCreated = false;
    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(CastImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(CastImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
