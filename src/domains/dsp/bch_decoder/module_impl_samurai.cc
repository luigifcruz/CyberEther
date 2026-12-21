#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <array>
#include <limits>
#include <utility>

#include "module_impl.hh"

namespace Jetstream::Modules {

namespace {

constexpr U64 kRowThreads = 64;
constexpr U64 kChienThreads = 256;
constexpr U64 kMaxIndex = std::numeric_limits<U32>::max();
constexpr U64 kLocatorStride = 14;
constexpr U64 kWorkspaceStride = 105;

constexpr const char* kCheckKernelName = "bch_decoder_check_kernel";
constexpr const char* kCheckKernelSource = R"samurai(
(kernel bch_decoder_check_kernel
  (workgroup 64 1 1)
  (spec (CHECK_BITS U64) (FIELD_ORDER U64) (CORRECTION_LIMIT U64))
  (params
    (bits          (Buf U8))
    (checkTable    (Buf U32))
    (randomizer    (Buf U8))
    (exponent      (Buf U32))
    (logarithm     (Buf U32))
    (payload       (MutBuf U8))
    (valid         (MutBuf U8))
    (locators      (MutBuf U32))
    (errorCounts   (MutBuf U32))
    (workspace     (MutBuf U32))
    (batchCount    U32)
    (codewordBytes U32)
    (payloadBytes  U32)
    (activeCount   U32)
    (bitsOffset    U32)
    (usedCodeword  U32)
    (usedPayload   U32)
    (fits          U32))
  (let ((row (cast U32 (+ (* wid.x 64) lid.x)))
        (checkBits (cast U32 CHECK_BITS))
        (fieldOrder (cast U32 FIELD_ORDER))
        (correctionLimit (cast U32 CORRECTION_LIMIT))
        (syndromeCount (* 2u32 correctionLimit)))
    (when (< row batchCount)
      (let ((codewordBase (+ bitsOffset (* row codewordBytes)))
            (payloadBase (* row payloadBytes))
            (syndromes (* row 105u32))
            (locator (+ (* row 105u32) 24u32))
            (previous (+ (* row 105u32) 49u32))
            (snapshot (+ (* row 105u32) 74u32))
            (remainder (+ (* row 105u32) 99u32))
            (passed 0u32)
            (degree 0u32))
        (for (index 0u32 payloadBytes)
          (if (< index usedPayload)
            (store payload (+ payloadBase index)
                   (cast U8 (^ (cast U32 (load bits (+ codewordBase index)))
                               (cast U32 (load randomizer index)))))
            (store payload (+ payloadBase index) (cast U8 0u32))))
        (store errorCounts row 0u32)
        (when (and (< row activeCount) (== fits 1u32))
          (let ((w0 0u32) (w1 0u32) (w2 0u32) (w3 0u32) (w4 0u32) (w5 0u32))
            (for (index 0u32 usedCodeword)
              (let ((tableBase (* (^ (>> w0 24u32) (cast U32 (load bits (+ codewordBase index)))) 6u32))
                    (n0 (^ (| (<< w0 8u32) (>> w1 24u32)) (load checkTable tableBase)))
                    (n1 (^ (| (<< w1 8u32) (>> w2 24u32)) (load checkTable (+ tableBase 1u32))))
                    (n2 (^ (| (<< w2 8u32) (>> w3 24u32)) (load checkTable (+ tableBase 2u32))))
                    (n3 (^ (| (<< w3 8u32) (>> w4 24u32)) (load checkTable (+ tableBase 3u32))))
                    (n4 (^ (| (<< w4 8u32) (>> w5 24u32)) (load checkTable (+ tableBase 4u32))))
                    (n5 (^ (<< w5 8u32) (load checkTable (+ tableBase 5u32)))))
                (set! w0 n0)
                (set! w1 n1)
                (set! w2 n2)
                (set! w3 n3)
                (set! w4 n4)
                (set! w5 n5)))
            (if (== (| (| (| w0 w1) (| w2 w3)) (| w4 w5)) 0u32)
              (set! passed 1u32)
              (let ((shift 1u32)
                    (previousDiscrepancy 1u32))
                (store workspace remainder w0)
                (store workspace (+ remainder 1u32) w1)
                (store workspace (+ remainder 2u32) w2)
                (store workspace (+ remainder 3u32) w3)
                (store workspace (+ remainder 4u32) w4)
                (store workspace (+ remainder 5u32) w5)
                (for (index 0u32 syndromeCount)
                  (store workspace (+ syndromes index) 0u32))
                (for (bit 0u32 checkBits)
                  (when (!= (& (>> (load workspace (+ remainder (/ bit 32u32))) (- 31u32 (% bit 32u32))) 1u32) 0u32)
                    (let ((base (- (+ (- (- checkBits 1u32) bit) fieldOrder) checkBits)))
                      (for (index 0u32 syndromeCount)
                        (store workspace (+ syndromes index)
                               (^ (load workspace (+ syndromes index))
                                  (load exponent (% (* (+ index 1u32) base) fieldOrder))))))))
                (for (index 0u32 25u32)
                  (store workspace (+ locator index) 0u32)
                  (store workspace (+ previous index) 0u32))
                (store workspace locator 1u32)
                (store workspace previous 1u32)
                (for (step 0u32 syndromeCount)
                  (let ((discrepancy (load workspace (+ syndromes step))))
                    (for (index 1u32 (+ degree 1u32))
                      (let ((a (load workspace (+ locator index)))
                            (b (load workspace (+ syndromes (- step index)))))
                        (when (and (!= a 0u32) (!= b 0u32))
                          (set! discrepancy
                                (^ discrepancy
                                   (load exponent (+ (load logarithm a) (load logarithm b))))))))
                    (if (== discrepancy 0u32)
                      (set! shift (+ shift 1u32))
                      (let ((scale (load exponent (- (+ (load logarithm discrepancy) fieldOrder)
                                                     (load logarithm previousDiscrepancy)))))
                        (for (index 0u32 25u32)
                          (store workspace (+ snapshot index) (load workspace (+ locator index))))
                        (for (index shift 25u32)
                          (let ((b (load workspace (+ previous (- index shift)))))
                            (when (!= b 0u32)
                              (store workspace (+ locator index)
                                     (^ (load workspace (+ locator index))
                                        (load exponent (+ (load logarithm scale) (load logarithm b))))))))
                        (if (<= (* 2u32 degree) step)
                          (let ()
                            (set! degree (- (+ step 1u32) degree))
                            (for (index 0u32 25u32)
                              (store workspace (+ previous index) (load workspace (+ snapshot index))))
                            (set! previousDiscrepancy discrepancy)
                            (set! shift 1u32))
                          (set! shift (+ shift 1u32)))))))
                (when (> degree correctionLimit)
                  (set! degree 0u32))
                (for (index 1u32 13u32)
                  (let ((coefficient (load workspace (+ locator index))))
                    (store locators (+ (* row 14u32) index)
                           (select (== coefficient 0u32) fieldOrder (load logarithm coefficient)))))))))
        (store locators (* row 14u32) degree)
        (store valid row (cast U8 passed))))))
)samurai";

constexpr const char* kChienKernelName = "bch_decoder_chien_kernel";
constexpr const char* kChienKernelSource = R"samurai(
(kernel bch_decoder_chien_kernel
  (workgroup 256 1 1)
  (spec (FIELD_ORDER U64))
  (params
    (exponent     (Buf U32))
    (locators     (Buf U32))
    (errorCounts  (MutBuf U32))
    (positions    (MutBuf U32))
    (codewordBits U32))
  (let ((power (cast U32 (+ (* wid.x 256) lid.x)))
        (row (cast U32 wid.y)))
    (when (< power codewordBits)
      (let ((degree (load locators (* row 14u32))))
        (when (!= degree 0u32)
          (let ((value 1u32))
            (for (index 1u32 (+ degree 1u32))
              (let ((logValue (load locators (+ (* row 14u32) index))))
                (when (!= logValue (cast U32 FIELD_ORDER))
                  (set! value (^ value (load exponent (- (+ logValue (cast U32 FIELD_ORDER))
                                                         (% (* index power) (cast U32 FIELD_ORDER)))))))))
            (when (== value 0u32)
              (let ((slot (atomic-add errorCounts row 1u32)))
                (when (< slot 12u32)
                  (store positions (+ (* row 12u32) slot) (- (- codewordBits 1u32) power)))))))))))
)samurai";

constexpr const char* kCorrectKernelName = "bch_decoder_correct_kernel";
constexpr const char* kCorrectKernelSource = R"samurai(
(kernel bch_decoder_correct_kernel
  (workgroup 64 1 1)
  (params
    (locators     (Buf U32))
    (errorCounts  (Buf U32))
    (positions    (Buf U32))
    (payload      (MutBuf U8))
    (valid        (MutBuf U8))
    (batchCount   U32)
    (payloadBytes U32)
    (payloadBits  U32))
  (let ((row (cast U32 (+ (* wid.x 64) lid.x))))
    (when (< row batchCount)
      (let ((degree (load locators (* row 14u32))))
        (when (and (!= degree 0u32) (== (load errorCounts row) degree))
          (for (error 0u32 degree)
            (let ((bit (load positions (+ (* row 12u32) error))))
              (when (< bit payloadBits)
                (let ((address (+ (* row payloadBytes) (/ bit 8u32))))
                  (store payload address
                         (cast U8 (^ (cast U32 (load payload address))
                                     (>> 128u32 (% bit 8u32)))))))))
          (store valid row (cast U8 1u32)))))))
)samurai";

struct CheckScalars {
    U32 batchCount;
    U32 codewordBytes;
    U32 payloadBytes;
    U32 activeCount;
    U32 bitsOffset;
    U32 usedCodeword;
    U32 usedPayload;
    U32 fits;
};

struct ChienScalars {
    U32 codewordBits;
};

struct CorrectScalars {
    U32 batchCount;
    U32 payloadBytes;
    U32 payloadBits;
};

Result CreateSharedTable(Tensor& table, const Tensor& source, const DeviceType device) {
    Buffer::Config tableConfig{};
    tableConfig.residency = Residency::Shared;
    JST_CHECK(table.create(device, source.dtype(), source.shape(), tableConfig));

    return table.copyFrom(source);
}

}  // namespace

template<DeviceType D>
struct BchDecoderImplSamurai : public BchDecoderImpl,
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
    std::array<bool, 3> kernelCreated = {};
    Tensor checkTableTensor;
    Tensor randomizerTensor;
    Tensor exponentTensor;
    Tensor logarithmTensor;
    Tensor locatorsTensor;
    Tensor errorCountsTensor;
    Tensor positionsTensor;
    Tensor workspaceTensor;
    Samurai::SpecMap checkSpecs;
    Samurai::SpecMap chienSpecs;
};

template<DeviceType D>
Result BchDecoderImplSamurai<D>::validate() {
    JST_CHECK(BchDecoderImpl::validate());

    if (!inputs().contains("bits")) {
        return Result::SUCCESS;
    }

    const Tensor& bitsTensor = inputs().at("bits").tensor;
    if (!bitsTensor.validShape() || bitsTensor.size() == 0) {
        return Result::SUCCESS;
    }

    if (bitsTensor.dtype() != DataType::U8) {
        JST_ERROR("[MODULE_BCH_DECODER_SAMURAI] Unsupported 'bits' data type: {}.", bitsTensor.dtype());
        return Result::ERROR;
    }

    if (bitsTensor.offset() > kMaxIndex - bitsTensor.size()) {
        JST_ERROR("[MODULE_BCH_DECODER_SAMURAI] Input 'bits' exceeds the 32-bit index range.");
        return Result::ERROR;
    }

    const U64 rows = bitsTensor.size() / bitsTensor.shape(bitsTensor.rank() - 1);
    if ((rows + kRowThreads - 1) / kRowThreads > this->maxGridSize().x) {
        JST_ERROR("[MODULE_BCH_DECODER_SAMURAI] Codeword count ({}) exceeds the device grid limit.", rows);
        return Result::ERROR;
    }

    if (rows > this->maxGridSize().y) {
        JST_ERROR("[MODULE_BCH_DECODER_SAMURAI] Codeword count ({}) exceeds the device grid height.", rows);
        return Result::ERROR;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result BchDecoderImplSamurai<D>::create() {
    JST_CHECK(BchDecoderImpl::create());

    JST_CHECK(CreateSharedTable(checkTableTensor, checkTableCpu, device()));
    JST_CHECK(CreateSharedTable(randomizerTensor, randomizerCpu, device()));
    JST_CHECK(CreateSharedTable(exponentTensor, exponentCpu, device()));
    JST_CHECK(CreateSharedTable(logarithmTensor, logarithmCpu, device()));

    JST_CHECK(locatorsTensor.create(device(), DataType::U32, {batchCount, kLocatorStride}));
    JST_CHECK(errorCountsTensor.create(device(), DataType::U32, {batchCount}));
    JST_CHECK(positionsTensor.create(device(), DataType::U32, {batchCount, kCorrectableErrors}));
    JST_CHECK(workspaceTensor.create(device(), DataType::U32, {batchCount, kWorkspaceStride}));

    checkSpecs = {
        {"CHECK_BITS", static_cast<U64>(checkBits)},
        {"CORRECTION_LIMIT", checkBits / fieldBits},
        {"FIELD_ORDER", static_cast<U64>(fieldOrder)},
    };
    chienSpecs = {
        {"FIELD_ORDER", static_cast<U64>(fieldOrder)},
    };

    return Result::SUCCESS;
}

template<DeviceType D>
Result BchDecoderImplSamurai<D>::computeInitialize() {
    const std::array<std::pair<const char*, const char*>, 3> kernels = {{
        {kCheckKernelName, kCheckKernelSource},
        {kChienKernelName, kChienKernelSource},
        {kCorrectKernelName, kCorrectKernelSource},
    }};
    const std::array<const Samurai::SpecMap*, 3> specs = {&checkSpecs, &chienSpecs, nullptr};

    for (U64 index = 0; index < kernels.size(); ++index) {
        const Result result = this->createKernel(kernels[index].first, kernels[index].second,
                                                 specs[index] ? *specs[index] : Samurai::SpecMap{});
        if (result != Result::SUCCESS) {
            JST_CHECK(computeDeinitialize());
            return result;
        }
        kernelCreated[index] = true;
    }

    return Result::SUCCESS;
}

template<DeviceType D>
Result BchDecoderImplSamurai<D>::computeSubmit(const Handle& handle) {
    U64 activeCount = 0;
    JST_CHECK(readActiveCount(activeCount));
    FrameLength length;
    JST_CHECK(readFrameLength(length));

    const CheckScalars checkScalars{
        static_cast<U32>(batchCount),
        static_cast<U32>(codewordBytes),
        static_cast<U32>(payloadBytes),
        static_cast<U32>(activeCount),
        static_cast<U32>(input.offset()),
        static_cast<U32>(length.codewordBytes),
        static_cast<U32>(length.payloadBytes),
        length.fits ? 1u : 0u,
    };
    JST_CHECK(this->scheduleKernel(kCheckKernelName, handle, {(batchCount + kRowThreads - 1) / kRowThreads, 1, 1},
                                   {&input, &checkTableTensor, &randomizerTensor, &exponentTensor, &logarithmTensor,
                                    &payload, &valid, &locatorsTensor, &errorCountsTensor, &workspaceTensor},
                                   &checkScalars, sizeof(checkScalars)));

    if (!length.fits || length.codewordBytes == 0) {
        return Result::SUCCESS;
    }

    const U64 codewordBits = length.codewordBytes * 8;
    const ChienScalars chienScalars{static_cast<U32>(codewordBits)};
    JST_CHECK(this->scheduleKernel(kChienKernelName, handle,
                                   {(codewordBits + kChienThreads - 1) / kChienThreads, batchCount, 1},
                                   {&exponentTensor, &locatorsTensor, &errorCountsTensor, &positionsTensor},
                                   &chienScalars, sizeof(chienScalars)));

    const CorrectScalars correctScalars{
        static_cast<U32>(batchCount),
        static_cast<U32>(payloadBytes),
        static_cast<U32>(length.payloadBytes * 8),
    };
    return this->scheduleKernel(kCorrectKernelName, handle, {(batchCount + kRowThreads - 1) / kRowThreads, 1, 1},
                                {&locatorsTensor, &errorCountsTensor, &positionsTensor, &payload, &valid},
                                &correctScalars, sizeof(correctScalars));
}

template<DeviceType D>
Result BchDecoderImplSamurai<D>::computeDeinitialize() {
    const std::array<const char*, 3> names = {kCheckKernelName, kChienKernelName, kCorrectKernelName};
    for (U64 index = 0; index < names.size(); ++index) {
        if (kernelCreated[index]) {
            JST_CHECK(this->destroyKernel(names[index]));
        }
        kernelCreated[index] = false;
    }

    return Result::SUCCESS;
}

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
JST_REGISTER_MODULE(BchDecoderImplSamurai<DeviceType::CUDA>, DeviceType::CUDA, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
JST_REGISTER_MODULE(BchDecoderImplSamurai<DeviceType::Vulkan>, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");
#endif
#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
JST_REGISTER_MODULE(BchDecoderImplSamurai<DeviceType::Metal>, DeviceType::Metal, RuntimeType::NATIVE, "samurai");
#endif

}  // namespace Jetstream::Modules
