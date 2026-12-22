#include "timing_plan.hh"

#include "jetstream/render/tools/icons_lucide.hh"
#include "tools/text.hh"

#include <algorithm>
#include <cctype>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <utility>

namespace Jetstream {
namespace {

using Stage = Runtime::Timing::Stage;
using Stages = std::span<const Stage>;
using Tree = Sakura::NodeTree;

bool SameModule(const Stage& a, const Stage& b) {
    return a.block == b.block && a.module == b.module;
}

bool SameLaunch(Stages a, Stages b) {
    return a.front().launch && b.front().launch && std::ranges::equal(a, b, [](const auto& left, const auto& right) {
        return SameModule(left, right) && left.kernel == right.kernel;
    });
}

struct Part {
    U64 first;
    U64 end;
    U64 period;

    U64 repetitions() const {
        return (end - first) / period;
    }
};

Part Pattern(const std::vector<Stages>& launches, U64 first, U64 end) {
    Part best{first, first + 1, 1};
    for (U64 period = 1; first + 2 * period <= end; ++period) {
        U64 next = first + period;
        while (next < end && SameLaunch(launches[next - period], launches[next])) {
            ++next;
        }
        const U64 count = (next - first) / period;
        const U64 limit = first + count * period;
        if (count > 1 && limit > best.end) {
            best = {first, limit, period};
            if (limit == end) {
                break;
            }
        }
    }
    return best;
}

std::string KernelLabel(std::string_view kernel, std::string_view prefix) {
    constexpr std::string_view suffix = "_kernel";
    if (kernel.starts_with(prefix) && kernel.size() > prefix.size()) {
        kernel.remove_prefix(prefix.size());
    }
    if (kernel.ends_with(suffix) && kernel.size() > suffix.size()) {
        kernel.remove_suffix(suffix.size());
    }
    std::string name(kernel);
    std::ranges::replace(name, '_', ' ');
    if (!name.empty()) {
        name.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(name.front())));
    }
    return name;
}

std::string_view CommonPrefix(Stages stages) {
    std::string_view prefix = stages.front().kernel;
    bool distinct = false;
    for (const auto& stage : stages.subspan(1)) {
        distinct |= stage.kernel != stages.front().kernel;
        const auto mismatch = std::ranges::mismatch(prefix, stage.kernel);
        prefix = prefix.substr(0, mismatch.in1 - prefix.begin());
    }
    return distinct ? prefix.substr(0, prefix.rfind('_') + 1) : std::string_view{};
}

std::vector<Tree::Detail> Details(const Stage& stage) {
    std::vector<Tree::Detail> details;
    if (!stage.block.empty()) {
        details.push_back({ICON_LC_BOX " Block", stage.block});
    }
    details.push_back({ICON_LC_LAYERS " Module", stage.module});
    return details;
}

struct Builder {
    FlowgraphTimingPlan& plan;
    std::vector<Stages> launches;
    std::set<std::pair<std::string, std::string>> modules;
    std::set<std::pair<std::string, std::string>> located;
    Tree::Rows rows;

    void add(Tree::Row row, const std::string& name) {
        plan.names.push_back(Text::ToLower(name));
        rows.push_back(std::move(row));
    }

    void module(const Stage& stage, U64 depth, bool collapsed) {
        const auto prefix = stage.block.empty() ? "" : stage.block + ":";
        const auto name = prefix + stage.module;
        const bool locate = !stage.block.empty() && located.emplace(stage.block, stage.module).second;
        const bool alone = modules.size() == 1 && !stage.block.empty();
        add({.depth = depth, .label = alone ? stage.block : stage.module, .prefix = alone ? "" : prefix, .details = Details(stage),
             .target = locate ? stage.block : "", .collapsed = collapsed}, name);
    }

    void kernel(const Stage& stage, U64 depth, std::string_view prefix) {
        if (stage.kernel.empty()) {
            return;
        }
        const auto name = stage.block.empty() ? stage.module : stage.block + ":" + stage.module;
        const auto label = KernelLabel(stage.kernel, prefix);
        auto details = Details(stage);
        details.push_back({ICON_LC_CPU " Kernel", stage.kernel});
        add({.depth = depth, .label = label, .details = std::move(details)}, name + ":" + stage.kernel + "\n" + label);
    }

    Stages members(U64 first, U64 end) const {
        const auto last = launches[end - 1];
        return {launches[first].data(), last.data() + last.size()};
    }

    const Stage* owner(const Part& part) const {
        const auto stages = members(part.first, part.first + part.period);
        for (const auto& stage : stages.subspan(1)) {
            if (!SameModule(stages.front(), stage)) {
                return nullptr;
            }
        }
        return &stages.front();
    }

    void launch(Stages stages, U64 depth, const Stage* parent, std::string_view prefix) {
        if (stages.size() > 1 && launches.size() > 1) {
            add({.depth = depth, .label = "Fused launch"}, "Fused launch");
            ++depth;
        }
        if (parent) {
            for (const auto& stage : stages) {
                kernel(stage, depth, prefix);
            }
            return;
        }
        while (!stages.empty()) {
            U64 count = 1;
            while (count < stages.size() && SameModule(stages.front(), stages[count])) {
                ++count;
            }
            const auto group = stages.first(count);
            module(group.front(), depth, count == 1);
            const auto common = CommonPrefix(group);
            for (const auto& stage : group) {
                kernel(stage, depth + 1, common);
            }
            stages = stages.subspan(count);
        }
    }

    void append(U64 first, U64 end, U64 depth, const Stage* parent = nullptr, std::string_view prefix = {}) {
        std::vector<Part> parts;
        for (U64 i = first; i < end; i = parts.back().end) {
            parts.push_back(Pattern(launches, i, end));
        }
        for (U64 i = 0; i < parts.size();) {
            const auto* stage = parent ? parent : owner(parts[i]);
            U64 next = i + 1;
            if (stage && !parent) {
                while (next < parts.size()) {
                    const auto* candidate = owner(parts[next]);
                    if (!candidate || !SameModule(*stage, *candidate) || !candidate->launch || !stage->launch) {
                        break;
                    }
                    ++next;
                }
                const auto group = members(parts[i].first, parts[next - 1].end);
                module(*stage, depth, group.size() == 1);
                prefix = CommonPrefix(group);
            }
            const auto level = stage && !parent ? depth + 1 : depth;
            for (; i < next; ++i) {
                const auto& part = parts[i];
                if (part.repetitions() > 1) {
                    add({.depth = level, .label = "Sequence", .value = "x" + std::to_string(part.repetitions()),
                         .collapsed = true}, "Sequence");
                    append(part.first, part.first + part.period, level + 1, stage, prefix);
                } else {
                    launch(launches[part.first], level, stage, prefix);
                }
            }
        }
    }

    void build() {
        const Stages stages(plan.stages);
        for (U64 i = 0; i < stages.size();) {
            const auto first = i++;
            const auto launch = stages[first].launch;
            while (launch && i < stages.size() && stages[i].launch == launch) {
                ++i;
            }
            launches.push_back(stages.subspan(first, i - first));
        }
        for (const auto& stage : stages) {
            modules.emplace(stage.block, stage.module);
        }
        if (!stages.empty()) {
            plan.title = stages.front().module;
            if (modules.size() > 1) {
                plan.title += " +" + std::to_string(modules.size() - 1);
            }
        }
        append(0, launches.size(), 0);
        plan.rows = std::make_shared<const Tree::Rows>(std::move(rows));
    }
};

}  // namespace

void FlowgraphTimingPlan::update(const std::vector<Runtime::Timing::Stage>& stages) {
    if (rows && stages == this->stages) {
        return;
    }
    this->stages = stages;
    names.clear();
    title.clear();
    Builder{*this}.build();
}

Sakura::NodeTree::Config FlowgraphTimingPlan::tree(const std::string& filter) const {
    Tree::Config config{.rows = rows};
    if (!filter.empty()) {
        std::optional<U64> matched;
        for (U64 i = 0; i < names.size(); ++i) {
            const auto depth = (*rows)[i].depth;
            if (matched && depth > *matched) {
                continue;
            }
            matched.reset();
            if (names[i].find(filter) != std::string::npos) {
                config.matches.push_back(i);
                matched = depth;
            }
        }
    }
    return config;
}

}  // namespace Jetstream
