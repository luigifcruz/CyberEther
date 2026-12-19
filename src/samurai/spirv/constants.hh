#ifndef JETSTREAM_SAMURAI_SPIRV_CONSTANTS_HH
#define JETSTREAM_SAMURAI_SPIRV_CONSTANTS_HH

#include "jetstream/types.hh"

// SPIR-V opcodes, capabilities and enumerants used by the Samurai SPIR-V
// backend and by the Vulkan runtime when it inspects a module.
namespace Jetstream::detail::samurai::Spirv::spv {

inline constexpr U32 MagicNumber = 0x07230203u;
inline constexpr U32 Version15   = 0x00010500u;
inline constexpr U32 HeaderWordCount = 5;
inline constexpr U32 WordCountShift = 16;
inline constexpr U32 OpCodeMask = 0xFFFFu;

inline constexpr U16 OpExtension = 10;
inline constexpr U16 OpExtInstImport = 11;
inline constexpr U16 OpExtInst = 12;
inline constexpr U16 OpMemoryModel = 14;
inline constexpr U16 OpEntryPoint = 15;
inline constexpr U16 OpExecutionMode = 16;
inline constexpr U16 OpCapability = 17;
inline constexpr U16 OpTypeVoid = 19;
inline constexpr U16 OpTypeBool = 20;
inline constexpr U16 OpTypeInt = 21;
inline constexpr U16 OpTypeFloat = 22;
inline constexpr U16 OpTypeVector = 23;
inline constexpr U16 OpTypeArray = 28;
inline constexpr U16 OpTypeRuntimeArray = 29;
inline constexpr U16 OpTypeStruct = 30;
inline constexpr U16 OpTypePointer = 32;
inline constexpr U16 OpTypeFunction = 33;
inline constexpr U16 OpConstantTrue = 41;
inline constexpr U16 OpConstantFalse = 42;
inline constexpr U16 OpConstant = 43;
inline constexpr U16 OpFunction = 54;
inline constexpr U16 OpFunctionEnd = 56;
inline constexpr U16 OpVariable = 59;
inline constexpr U16 OpLoad = 61;
inline constexpr U16 OpStore = 62;
inline constexpr U16 OpAccessChain = 65;
inline constexpr U16 OpDecorate = 71;
inline constexpr U16 OpMemberDecorate = 72;
inline constexpr U16 OpCompositeConstruct = 80;
inline constexpr U16 OpCompositeExtract = 81;
inline constexpr U16 OpConvertFToU = 109;
inline constexpr U16 OpConvertFToS = 110;
inline constexpr U16 OpConvertSToF = 111;
inline constexpr U16 OpConvertUToF = 112;
inline constexpr U16 OpUConvert = 113;
inline constexpr U16 OpSConvert = 114;
inline constexpr U16 OpFConvert = 115;
inline constexpr U16 OpConvertUToPtr = 120;
inline constexpr U16 OpBitcast = 124;
inline constexpr U16 OpSNegate = 126;
inline constexpr U16 OpFNegate = 127;
inline constexpr U16 OpIAdd = 128;
inline constexpr U16 OpFAdd = 129;
inline constexpr U16 OpISub = 130;
inline constexpr U16 OpFSub = 131;
inline constexpr U16 OpIMul = 132;
inline constexpr U16 OpFMul = 133;
inline constexpr U16 OpUDiv = 134;
inline constexpr U16 OpSDiv = 135;
inline constexpr U16 OpFDiv = 136;
inline constexpr U16 OpUMod = 137;
inline constexpr U16 OpSRem = 138;
inline constexpr U16 OpSelect = 169;
inline constexpr U16 OpLogicalOr = 166;
inline constexpr U16 OpLogicalAnd = 167;
inline constexpr U16 OpLogicalNot = 168;
inline constexpr U16 OpIsNan = 156;
inline constexpr U16 OpIsInf = 157;
inline constexpr U16 OpIEqual = 170;
inline constexpr U16 OpINotEqual = 171;
inline constexpr U16 OpUGreaterThan = 172;
inline constexpr U16 OpSGreaterThan = 173;
inline constexpr U16 OpUGreaterThanEqual = 174;
inline constexpr U16 OpSGreaterThanEqual = 175;
inline constexpr U16 OpULessThan = 176;
inline constexpr U16 OpSLessThan = 177;
inline constexpr U16 OpULessThanEqual = 178;
inline constexpr U16 OpSLessThanEqual = 179;
inline constexpr U16 OpFOrdEqual = 180;
inline constexpr U16 OpFOrdNotEqual = 182;
inline constexpr U16 OpFUnordNotEqual = 183;
inline constexpr U16 OpFOrdLessThan = 184;
inline constexpr U16 OpFOrdGreaterThan = 186;
inline constexpr U16 OpFOrdLessThanEqual = 188;
inline constexpr U16 OpFOrdGreaterThanEqual = 190;
inline constexpr U16 OpShiftRightLogical = 194;
inline constexpr U16 OpShiftRightArithmetic = 195;
inline constexpr U16 OpShiftLeftLogical = 196;
inline constexpr U16 OpBitwiseOr = 197;
inline constexpr U16 OpBitwiseXor = 198;
inline constexpr U16 OpBitwiseAnd = 199;
inline constexpr U16 OpBitCount = 205;
inline constexpr U16 OpControlBarrier = 224;
inline constexpr U16 OpAtomicIAdd = 234;
inline constexpr U16 OpPhi = 245;
inline constexpr U16 OpLoopMerge = 246;
inline constexpr U16 OpSelectionMerge = 247;
inline constexpr U16 OpLabel = 248;
inline constexpr U16 OpBranch = 249;
inline constexpr U16 OpBranchConditional = 250;
inline constexpr U16 OpReturn = 253;
inline constexpr U16 OpUnreachable = 255;
inline constexpr U16 OpGroupNonUniformBallot = 339;
inline constexpr U16 OpGroupNonUniformShuffle = 345;
inline constexpr U16 OpGroupNonUniformShuffleXor = 346;
inline constexpr U16 OpGroupNonUniformIAdd = 349;
inline constexpr U16 OpGroupNonUniformFAdd = 350;
inline constexpr U16 OpGroupNonUniformSMin = 353;
inline constexpr U16 OpGroupNonUniformUMin = 354;
inline constexpr U16 OpGroupNonUniformFMin = 355;
inline constexpr U16 OpGroupNonUniformSMax = 356;
inline constexpr U16 OpGroupNonUniformUMax = 357;
inline constexpr U16 OpGroupNonUniformFMax = 358;
inline constexpr U16 OpSDot = 4450;

inline constexpr U32 CapShader = 1;
inline constexpr U32 CapFloat16 = 9;
inline constexpr U32 CapFloat64 = 10;
inline constexpr U32 CapInt64 = 11;
inline constexpr U32 CapInt16 = 22;
inline constexpr U32 CapInt8 = 39;
inline constexpr U32 CapGroupNonUniform = 61;
inline constexpr U32 CapGroupNonUniformArithmetic = 63;
inline constexpr U32 CapGroupNonUniformBallot = 64;
inline constexpr U32 CapGroupNonUniformShuffle = 65;
inline constexpr U32 CapStorageBuffer16BitAccess = 4433;
inline constexpr U32 CapStoragePushConstant16 = 4435;
inline constexpr U32 CapStorageBuffer8BitAccess = 4448;
inline constexpr U32 CapStoragePushConstant8 = 4450;
inline constexpr U32 CapDenormPreserve = 4464;
inline constexpr U32 CapRoundingModeRTE = 4467;
inline constexpr U32 CapPhysicalStorageBufferAddresses = 5347;
inline constexpr U32 CapDotProductInput4x8BitPacked = 6018;
inline constexpr U32 CapDotProduct = 6019;

inline constexpr U32 PackedVectorFormat4x8Bit = 0;

inline constexpr U32 AddrLogical = 0;
inline constexpr U32 AddrPhysicalStorageBuffer64 = 5348;
inline constexpr U32 MemGLSL450 = 1;

inline constexpr U32 ExecModelGLCompute = 5;
inline constexpr U32 ExecModeLocalSize = 17;
inline constexpr U32 ExecModeDenormPreserve = 4459;
inline constexpr U32 ExecModeRoundingModeRTE = 4462;
inline constexpr U32 Float16BitWidth = 16;

inline constexpr U32 SCInput = 1;
inline constexpr U32 SCWorkgroup = 4;
inline constexpr U32 SCFunction = 7;
inline constexpr U32 SCPushConstant = 9;
inline constexpr U32 SCStorageBuffer = 12;
inline constexpr U32 SCPhysicalStorageBuffer = 5349;

inline constexpr U32 DecBlock = 2;
inline constexpr U32 DecArrayStride = 6;
inline constexpr U32 DecBuiltIn = 11;
inline constexpr U32 DecNonWritable = 24;
inline constexpr U32 DecBinding = 33;
inline constexpr U32 DecDescriptorSet = 34;
inline constexpr U32 DecOffset = 35;
inline constexpr U32 DecNoContraction = 42;

inline constexpr U32 BIWorkgroupId = 26;
inline constexpr U32 BILocalInvocationId = 27;
inline constexpr U32 BIGlobalInvocationId = 28;

inline constexpr U32 GLSL_RoundEven = 2;
inline constexpr U32 GLSL_FAbs = 4;
inline constexpr U32 GLSL_SAbs = 5;
inline constexpr U32 GLSL_Sin  = 13;
inline constexpr U32 GLSL_Cos  = 14;
inline constexpr U32 GLSL_Tanh = 21;
inline constexpr U32 GLSL_Exp2 = 29;
inline constexpr U32 GLSL_Log2 = 30;
inline constexpr U32 GLSL_Sqrt = 31;
inline constexpr U32 GLSL_FMin = 37;
inline constexpr U32 GLSL_UMin = 38;
inline constexpr U32 GLSL_SMin = 39;
inline constexpr U32 GLSL_FMax = 40;
inline constexpr U32 GLSL_UMax = 41;
inline constexpr U32 GLSL_SMax = 42;
inline constexpr U32 GLSL_Fma = 50;

inline constexpr U32 MemAligned = 0x2;

inline constexpr U32 ScopeDevice = 1;
inline constexpr U32 ScopeWorkgroup = 2;
inline constexpr U32 ScopeSubgroup = 3;
inline constexpr U32 GroupOpReduce = 0;
inline constexpr U32 GroupOpInclusiveScan = 1;
inline constexpr U32 GroupOpExclusiveScan = 2;
inline constexpr U32 SemAcquireReleaseWorkgroup = 0x108;
inline constexpr U32 SemNone = 0;

}  // namespace Jetstream::detail::samurai::Spirv::spv

#endif  // JETSTREAM_SAMURAI_SPIRV_CONSTANTS_HH
