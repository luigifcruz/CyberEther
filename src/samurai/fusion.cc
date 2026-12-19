#include "samurai/fusion.hh"

#include <algorithm>
#include <limits>

#include "samurai/backend.hh"
#include "samurai/optimizer.hh"

namespace Jetstream::detail::samurai {

namespace {

constexpr U32 kMaxFusionValues = 2048;
constexpr U32 kMaxFusionScalars = 4096;

bool IsIndex(const Inst& instruction) {
    return instruction.op == OpCode::BuiltIn && instruction.builtIn == BuiltInKind::GidX;
}

struct Analysis {
    Kernel& program;
    std::vector<const Inst*> definitions;
    std::vector<U32> stores;
    std::vector<bool> indirect;
    bool indexOnly = true;

    bool inspect(const Block& block) {
        std::vector<const Inst*> locals;
        for (const auto& statement : block) {
            if (statement.kind != Stmt::Kind::Inst) {
                locals.clear();
                if (statement.kind == Stmt::Kind::While) {
                    indexOnly = false;
                }
                if (statement.kind == Stmt::Kind::Return ||
                    !inspect(statement.thenBlock) || !inspect(statement.elseBlock) ||
                    !inspect(statement.condBlock) || !inspect(statement.bodyBlock)) {
                    return false;
                }
                continue;
            }
            const auto& instruction = statement.inst;
            if (instruction.id != kInvalidValue) {
                definitions[instruction.id] = &instruction;
            }
            const U32 index = instruction.paramIndex;
            switch (instruction.op) {
                case OpCode::BuiltIn:
                    indexOnly &= IsIndex(instruction);
                    break;
                case OpCode::Cast:
                    if (IRTypeSize(program.ir.typeOf(instruction.args[0])) > IRTypeSize(instruction.type)) {
                        break;
                    }
                    [[fallthrough]];
                case OpCode::Add:
                case OpCode::Sub:
                case OpCode::Mul:
                case OpCode::Div:
                case OpCode::Mod:
                    // Folding a forwarded constant truncates to the IR width.
                    // PTX can retain the upper bits in a 32-bit register.
                    if (program.options.target == Samurai::Target::PTX &&
                        IsIRInt(instruction.type) && IRTypeSize(instruction.type) < sizeof(U32)) {
                        return false;
                    }
                    break;
                case OpCode::LocalStore:
                    if (locals.empty()) {
                        locals.resize(program.ir.localVars.size());
                    }
                    locals[index] = definitions[instruction.args[0]];
                    break;
                case OpCode::LocalLoad:
                    if (!locals.empty() && locals[index] && instruction.type == IRType::U64) {
                        definitions[instruction.id] = locals[index];
                    }
                    break;
                case OpCode::BufAtomicAdd:
                    return false;
                case OpCode::Barrier:
                    program.barrier = true;
                    break;
                case OpCode::BufStore:
                    ++stores[index];
                    break;
                case OpCode::BufLoad:
                case OpCode::BufLoadStreaming: {
                    auto& input = program.inputs[index];
                    if (instruction.type != program.ir.bufParams[index].elemType) {
                        indirect[index] = true;
                    }
                    const auto& address = *definitions[instruction.args[0]];
                    if (IsIndex(address)) {
                        input.pointwise = true;
                    } else if (address.op == OpCode::Add && address.type == IRType::U64) {
                        const auto& left = *definitions[address.args[0]];
                        const auto& right = *definitions[address.args[1]];
                        const auto& offset = IsIndex(left) ? right : left;
                        if ((IsIndex(left) || IsIndex(right)) && offset.op == OpCode::ScalarParam &&
                            offset.type == IRType::U64) {
                            input.pointwise = true;
                            input.zeroOffsets.push_back(program.ir.scalarParams[offset.paramIndex].pushOffset);
                        } else {
                            indirect[index] = true;
                        }
                    } else {
                        indirect[index] = true;
                    }
                    break;
                }
                default:
                    break;
            }
        }
        return true;
    }

    void findOutput() {
        const auto& body = program.ir.body;
        const auto* tail = &body.back();
        if (tail->kind == Stmt::Kind::If && tail->elseBlock.empty() && !tail->thenBlock.empty()) {
            // A shared bounds check must cover the entire consumer, including its loads.
            for (auto it = body.begin(); it != body.end() - 1; ++it) {
                if (it->kind != Stmt::Kind::Inst ||
                    (it->inst.op != OpCode::ConstInt && it->inst.op != OpCode::BuiltIn &&
                     it->inst.op != OpCode::Lt)) {
                    return;
                }
            }
            const auto& condition = *definitions[tail->cond];
            if (condition.op != OpCode::Lt || !IsIndex(*definitions[condition.args[0]])) {
                return;
            }
            const auto& limit = *definitions[condition.args[1]];
            if (limit.op != OpCode::ConstInt || limit.type != IRType::U64) {
                return;
            }
            program.bound = limit.immU64;
            tail = &tail->thenBlock.back();
        }
        const auto& store = tail->inst;
        if (tail->kind == Stmt::Kind::Inst && store.op == OpCode::BufStore &&
            stores[store.paramIndex] == 1 && IsIndex(*definitions[store.args[0]]) &&
            program.ir.typeOf(store.args[1]) == program.ir.bufParams[store.paramIndex].elemType &&
            !program.inputs[store.paramIndex].pointwise && !indirect[store.paramIndex]) {
            program.output = store.paramIndex;
        }
    }
};

// Prove a bounded permutation once, when compiling a variant. Only the integer
// address slice is evaluated. Data-dependent or conditional accesses fail closed.
// The caller checks that all scalar parameters of this dispatch are zero.
bool IsPermutation(const Fusion::Dispatch& dispatch, U32 binding, U64 count) {
    const auto& ir = dispatch.program->ir;
    const bool write = ir.bufParams[binding].isMut;
    if (!count || count > Fusion::MaxMappedElements) {
        return false;
    }
    std::vector<ValueId> addresses;
    std::vector<bool> needed(ir.nextValueId);
    for (const auto& statement : ir.body) {
        if (statement.kind != Stmt::Kind::Inst) {
            return false;
        }
        const auto& inst = statement.inst;
        if (inst.paramIndex != binding ||
            (inst.op != OpCode::BufLoad && inst.op != OpCode::BufLoadStreaming && inst.op != OpCode::BufStore)) {
            continue;
        }
        if ((inst.op == OpCode::BufStore) != write || ir.typeOf(inst.args[0]) != IRType::U64 ||
            (write ? ir.typeOf(inst.args[1]) : inst.type) != ir.bufParams[binding].elemType) {
            return false;
        }
        addresses.push_back(inst.args[0]);
        needed[inst.args[0]] = true;
    }
    const U64 threads = static_cast<U64>(dispatch.groups) * ir.wgX;
    if (threads > count || threads * addresses.size() != count) {
        return false;
    }
    std::vector<const Inst*> slice;
    for (auto it = ir.body.rbegin(); it != ir.body.rend(); ++it) {
        const auto& inst = it->inst;
        if (inst.id == kInvalidValue || !needed[inst.id]) {
            continue;
        }
        if (inst.type != IRType::U64 && inst.type != IRType::U32) {
            return false;
        }
        slice.push_back(&inst);
        for (const auto arg : inst.args) {
            needed[arg] = true;
        }
    }
    std::reverse(slice.begin(), slice.end());
    std::vector<U64> values(ir.nextValueId);
    std::vector<bool> visited(count);
    for (U64 thread = 0; thread < threads; ++thread) {
        for (const auto* inst : slice) {
            const auto& args = inst->args;
            const U64 a = args.empty() ? 0 : values[args[0]];
            const U64 b = args.size() < 2 ? 0 : values[args[1]];
            auto& value = values[inst->id];
            switch (inst->op) {
                case OpCode::BuiltIn:
                    switch (inst->builtIn) {
                        case BuiltInKind::GidX: value = thread; break;
                        case BuiltInKind::WidX: value = thread / ir.wgX; break;
                        case BuiltInKind::LidX: value = thread % ir.wgX; break;
                        case BuiltInKind::WdimX: value = ir.wgX; break;
                        default: return false;
                    }
                    break;
                case OpCode::ScalarParam: value = 0; break;
                case OpCode::ConstInt: value = inst->immU64; break;
                case OpCode::Cast: value = a; break;
                case OpCode::Add: value = a + b; break;
                case OpCode::Sub: value = a - b; break;
                case OpCode::Mul: value = a * b; break;
                case OpCode::Div:
                case OpCode::Mod:
                    if (!b) {
                        return false;
                    }
                    value = inst->op == OpCode::Div ? a / b : a % b;
                    break;
                case OpCode::BitAnd: value = a & b; break;
                case OpCode::BitOr: value = a | b; break;
                case OpCode::Shl:
                case OpCode::Shr:
                    if (b >= IRTypeSize(inst->type) * std::numeric_limits<U8>::digits) {
                        return false;
                    }
                    value = inst->op == OpCode::Shl ? a << b : a >> b;
                    break;
                default: return false;
            }
            if (inst->type == IRType::U32) {
                value = static_cast<U32>(value);
            }
        }
        for (const auto address : addresses) {
            const auto index = values[address];
            if (index >= count || visited[index]) {
                return false;
            }
            visited[index] = true;
        }
    }
    return true;
}

// Copy a stage into a fresh SSA namespace. Locals and workgroup storage are
// private to the stage even when both source kernels use identical names.
struct Stage {
    KernelIR& kernel;
    const KernelIR& source;
    std::vector<ValueId> values;
    U32 bufferBase = 0;
    U32 scalarBase = 0;
    U32 localBase = 0;
    U32 sharedBase = 0;
    std::optional<U32> input;
    std::optional<U32> output;
    ValueId forwarded = kInvalidValue;
    Stage* prologue = nullptr;
    Stage* epilogue = nullptr;
    ValueId element = kInvalidValue;

    Stage(KernelIR& kernel, const Fusion::Dispatch& dispatch) :
        kernel(kernel), source(dispatch.program->ir), values(source.nextValueId),
        input(dispatch.input), output(dispatch.output) {}

    // A proven permutation visits each element exactly once. Run the map at
    // the actual address, retaining its store for other readers of the tensor.
    ValueId map(Block& block, ValueId address, ValueId value = kInvalidValue) {
        element = address;
        forwarded = value;
        localBase = kernel.localVars.size();
        kernel.localVars.insert(kernel.localVars.end(), source.localVars.begin(), source.localVars.end());
        append(source.body, block);
        return block.back().inst.args[1];
    }

    void append(const Block& from, Block& to) {
        for (const auto& statement : from) {
            if (statement.kind == Stmt::Kind::If) {
                if (element != kInvalidValue && &statement == &source.body.back()) {
                    // The map's outer gid.x < N was checked against the exact permutation extent.
                    append(statement.thenBlock, to);
                    continue;
                }
                Stmt branch;
                branch.kind = Stmt::Kind::If;
                branch.cond = values[statement.cond];
                append(statement.thenBlock, branch.thenBlock);
                append(statement.elseBlock, branch.elseBlock);
                to.push_back(std::move(branch));
                continue;
            }
            if (statement.kind == Stmt::Kind::While) {
                Stmt loop;
                loop.kind = Stmt::Kind::While;
                append(statement.condBlock, loop.condBlock);
                loop.whileCond = values[statement.whileCond];
                append(statement.bodyBlock, loop.bodyBlock);
                to.push_back(std::move(loop));
                continue;
            }
            Inst instruction = statement.inst;
            for (auto& argument : instruction.args) {
                argument = values[argument];
            }
            auto& index = instruction.paramIndex;
            switch (instruction.op) {
                case OpCode::BufLoad:
                case OpCode::BufLoadStreaming:
                    if (input == index) {
                        values[instruction.id] = prologue ? prologue->map(to, instruction.args[0]) : forwarded;
                        continue;
                    }
                    [[fallthrough]];
                case OpCode::BufStore:
                    index += bufferBase;
                    if (input && statement.inst.paramIndex > *input) {
                        --index;
                    }
                    break;
                case OpCode::ScalarParam:
                    index += scalarBase;
                    break;
                case OpCode::LocalLoad:
                case OpCode::LocalStore:
                    index += localBase;
                    break;
                case OpCode::SharedLoad:
                case OpCode::SharedStore:
                    index += sharedBase;
                    break;
                case OpCode::BuiltIn:
                    if (element != kInvalidValue) {
                        values[instruction.id] = element;
                        continue;
                    } else if (source.wgX != kernel.wgX && instruction.builtIn == BuiltInKind::WdimX) {
                        instruction.op = OpCode::ConstInt;
                        instruction.immU64 = source.wgX;
                    } else if (source.wgX != kernel.wgX && instruction.builtIn == BuiltInKind::GidX) {
                        const auto group = builtIn(to, BuiltInKind::WidX);
                        const auto lane = builtIn(to, BuiltInKind::LidX);
                        const auto width = constant(to, source.wgX);
                        const auto base = kernel.emit(to, {kInvalidValue, OpCode::Mul, IRType::U64, {group, width}});
                        instruction.op = OpCode::Add;
                        instruction.args = {base, lane};
                    }
                    break;
                default:
                    break;
            }
            const auto id = kernel.emit(to, std::move(instruction));
            if (id != kInvalidValue) {
                values[statement.inst.id] = id;
            }
            if (epilogue && statement.inst.op == OpCode::BufStore && statement.inst.paramIndex == output) {
                const auto& store = to.back().inst;
                epilogue->map(to, store.args[0], store.args[1]);
            }
        }
    }

    ValueId builtIn(Block& block, BuiltInKind kind) {
        return kernel.emit(block, {.op = OpCode::BuiltIn, .type = IRType::U64, .builtIn = kind});
    }

    ValueId constant(Block& block, U64 value) {
        return kernel.emit(block, {.op = OpCode::ConstInt, .type = IRType::U64, .immU64 = value});
    }

    void bind(U32 scalarOffset) {
        bufferBase = kernel.bufParams.size();
        scalarBase = kernel.scalarParams.size();
        localBase = kernel.localVars.size();
        sharedBase = kernel.sharedVars.size();
        for (auto buffer : source.bufParams) {
            if (buffer.binding == input) {
                continue;
            }
            buffer.binding = kernel.bufParams.size();
            buffer.cudaArgIndex = kernel.totalCudaArgs++;
            kernel.bufParams.push_back(std::move(buffer));
        }
        for (auto scalar : source.scalarParams) {
            scalar.pushOffset += scalarOffset;
            scalar.cudaArgIndex = kernel.totalCudaArgs++;
            kernel.scalarParams.push_back(std::move(scalar));
        }
        kernel.pushConstantBytes = scalarOffset + source.pushConstantBytes;
        kernel.sharedVars.insert(kernel.sharedVars.end(), source.sharedVars.begin(), source.sharedVars.end());
        kernel.usesInt8 |= source.usesInt8;
        kernel.usesInt16 |= source.usesInt16;
        kernel.usesInt64 |= source.usesInt64;
        kernel.usesFloat16 |= source.usesFloat16;
        kernel.usesFloat64 |= source.usesFloat64;
    }

    void emit(Block& block, U32 groups, U32 grid, U32 scalarOffset) {
        bind(scalarOffset);
        kernel.localVars.insert(kernel.localVars.end(), source.localVars.begin(), source.localVars.end());
        // The smaller dispatch runs only its original workgroups and lanes.
        Stmt guard;
        guard.kind = Stmt::Kind::If;
        if (groups < grid) {
            const auto group = builtIn(block, BuiltInKind::WidX);
            const auto limit = constant(block, groups);
            guard.cond = kernel.emit(block, {kInvalidValue, OpCode::Lt, IRType::Bool, {group, limit}});
        }
        if (source.wgX < kernel.wgX) {
            const auto lane = builtIn(block, BuiltInKind::LidX);
            const auto limit = constant(block, source.wgX);
            const auto active = kernel.emit(block, {kInvalidValue, OpCode::Lt, IRType::Bool, {lane, limit}});
            guard.cond = guard.cond == kInvalidValue ? active :
                kernel.emit(block, {kInvalidValue, OpCode::LogAnd, IRType::Bool, {guard.cond, active}});
        }
        if (guard.cond == kInvalidValue) {
            append(source.body, block);
        } else {
            append(source.body, guard.thenBlock);
            block.push_back(std::move(guard));
        }
    }
};

bool CanForward(const Fusion::Dispatch& from, const Fusion::Dispatch& to) {
    const auto& producer = *from.program;
    const auto& consumer = *to.program;
    if (!from.output || !to.input || *from.output >= producer.ir.bufParams.size() ||
        *to.input >= consumer.ir.bufParams.size()) {
        return false;
    }
    const auto& output = producer.ir.bufParams[*from.output];
    const auto& input = consumer.ir.bufParams[*to.input];
    if (!output.isMut || input.isMut || output.elemType != input.elemType ||
        output.originalDataType != input.originalDataType ||
        (!producer.barrier && producer.output != from.output) ||
        (!consumer.barrier && !consumer.inputs[*to.input].pointwise)) {
        return false;
    }
    if (producer.barrier || consumer.barrier) {
        // A narrow store/load may truncate its value before forwarding.
        if (IRTypeSize(output.elemType) < sizeof(U32)) {
            return false;
        }
        if (producer.barrier) {
            return consumer.elementwise && IsPermutation(from, *from.output, *consumer.bound);
        }
        return producer.elementwise && IsPermutation(to, *to.input, *producer.bound);
    }

    return producer.ir.wgX == consumer.ir.wgX && from.groups == to.groups &&
           (!producer.bound || producer.bound == consumer.bound);
}

}  // namespace

std::shared_ptr<const Kernel> PrepareFusion(const KernelIR& ir, const Samurai::Options& options) {
    if (ir.body.empty() || ir.usesPtrMemory || ir.usesBallot || ir.usesShfl || ir.usesSubgroupArith ||
        !ir.wgX || ir.wgY != 1 || ir.wgZ != 1 || ir.nextValueId > kMaxFusionValues ||
        ir.pushConstantBytes > kMaxFusionScalars || ir.bufParams.size() > Fusion::MaxBuffers) {
        return {};
    }
    auto program = std::make_shared<Kernel>();
    program->ir = ir;
    program->options = options;
    for (const auto& scalar : ir.scalarParams) {
        program->scalarAlignment = std::max(program->scalarAlignment, IRTypeAlign(scalar.type));
    }
    const auto count = ir.bufParams.size();
    program->inputs.resize(count);
    Analysis analysis{*program,
                      std::vector<const Inst*>(ir.nextValueId),
                      std::vector<U32>(count),
                      std::vector<bool>(count)};
    if (!analysis.inspect(program->ir.body)) {
        return {};
    }
    analysis.findOutput();
    program->elementwise = analysis.indexOnly && program->bound && program->output &&
                           !program->barrier && ir.sharedVars.empty() &&
                           std::count_if(ir.bufParams.begin(),
                                         ir.bufParams.end(),
                                         [](const auto& param) { return param.isMut; }) == 1;
    for (U32 index = 0; index < count; ++index) {
        if (analysis.indirect[index] || ir.bufParams[index].isMut) {
            program->inputs[index].pointwise = false;
        }
    }

    return program;
}

U32 ScalarBase(U32 bytes, const Kernel& program) {
    return AlignScalarOffset(bytes, program.scalarAlignment);
}

Result CompileFusion(const Fusion& fusion, Samurai::Artifact& artifact) {
    const auto& dispatches = fusion.dispatches;
    if (dispatches.size() < 2 || dispatches.front().input || dispatches.back().output ||
        !dispatches.front().program) {
        return Result::SKIP;
    }
    const auto& options = dispatches.front().program->options;
    const bool independent = !dispatches.front().output;
    KernelIR ir;
    ir.name = "samurai_fused";
    ir.wgX = 1;
    U32 groups = 0;
    U32 scalarBytes = 0;
    U64 buffers = 0;
    bool shared = false;
    std::optional<U64> permutation;
    for (U64 i = 0; i < dispatches.size(); ++i) {
        const auto& dispatch = dispatches[i];
        if (!dispatch.program || !dispatch.groups) {
            return Result::SKIP;
        }
        const auto& program = *dispatch.program;
        ir.wgX = std::max(ir.wgX, program.ir.wgX);
        groups = std::max(groups, dispatch.groups);
        buffers += program.ir.bufParams.size();
        scalarBytes = ScalarBase(scalarBytes, program) + program.ir.pushConstantBytes;
        if (program.options.target != options.target || program.options.arch != options.arch ||
            program.options.preserveFloat16Denorms != options.preserveFloat16Denorms ||
            program.options.shaderIntegerDotProduct != options.shaderIntegerDotProduct ||
            buffers > Fusion::MaxBuffers || scalarBytes > kMaxFusionScalars ||
            (shared && !program.ir.sharedVars.empty())) {
            return Result::SKIP;
        }
        shared |= !program.ir.sharedVars.empty();
        if (independent) {
            if (dispatch.input || dispatch.output) {
                return Result::SKIP;
            }
        } else {
            if (program.barrier) {
                if (permutation || i > 1) {
                    return Result::SKIP;
                }
                permutation = i;
            }
            if (i && !CanForward(dispatches[i - 1], dispatch)) {
                return Result::SKIP;
            }
        }
    }
    if (groups > std::numeric_limits<U32>::max() / ir.wgX) {
        return Result::SKIP;
    }
    if (permutation) {
        // Inline maps at the proven addresses. The permutation supplies the grid.
        std::vector<Stage> stages;
        stages.reserve(dispatches.size());
        for (const auto& dispatch : dispatches) {
            const auto& program = *dispatch.program;
            if (!program.barrier && (!program.elementwise ||
                static_cast<U64>(dispatch.groups) * program.ir.wgX < *program.bound ||
                IRTypeSize(program.ir.bufParams[*program.output].elemType) < sizeof(U32))) {
                return Result::SKIP;
            }
            stages.emplace_back(ir, dispatch).bind(ScalarBase(ir.pushConstantBytes, program));
        }
        auto& pass = stages[*permutation];
        ir.wgX = pass.source.wgX;
        ir.localVars = pass.source.localVars;
        if (*permutation) {
            pass.prologue = &stages.front();
        }
        for (U64 i = *permutation + 1; i < stages.size(); ++i) {
            stages[i - 1].epilogue = &stages[i];
        }
        pass.append(pass.source.body, ir.body);
    } else {
        Block* body = &ir.body;
        for (const auto& dispatch : dispatches) {
            const auto& program = *dispatch.program;
            if (program.barrier && program.ir.wgX != ir.wgX) {
                return Result::SKIP;
            }
            Stage stage{ir, dispatch};
            if (dispatch.input) {
                // Retain the producer store and forward its SSA value. PTX holds
                // narrow integers in 32-bit registers; reproduce truncation.
                auto& value = stage.forwarded;
                value = body->back().inst.args[1];
                const auto type = ir.typeOf(value);
                if (IsIRInt(type) && IRTypeSize(type) < sizeof(U32)) {
                    const auto wide = IsIRSigned(type) ? IRType::I32 : IRType::U32;
                    const auto extended = ir.emit(*body, {kInvalidValue, OpCode::Cast, wide, {value}});
                    value = ir.emit(*body, {kInvalidValue, OpCode::Cast, type, {extended}});
                }
            }
            stage.emit(*body, dispatch.groups, groups, ScalarBase(ir.pushConstantBytes, program));
            if (dispatch.output && program.bound) {
                body = &body->back().thenBlock;
            }
        }
    }
    JST_CHECK(OptimizeIR(ir));
    artifact = {};

    return LowerIR(ir, options, artifact);
}

}  // namespace Jetstream::detail::samurai
