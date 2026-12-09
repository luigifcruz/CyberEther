#include "table.hh"

namespace Jetstream {

namespace {

constexpr U64 kVisibleRows = 12;

}  // namespace

void FlowgraphMetricTable::update(Config config) {
    this->config = std::move(config);
    parseValue();
    help.update(this->config.id, this->config.help);
    frame.update({
        .id = this->config.id,
        .label = this->config.label,
        .tooltip = help.overlay(),
        .background = false,
        .content = errorText.empty() ? static_cast<Sakura::Component*>(&table) : &error.component(),
    });
    table.update({
        .id = this->config.id + "Table",
        .columns = columns,
        .rows = rows,
        .showHeaders = true,
        .visibleRows = kVisibleRows,
    });
    error.update({
        .id = this->config.id + "Error",
        .str = errorText,
    });
}

Sakura::Component& FlowgraphMetricTable::component() {
    return frame;
}

void FlowgraphMetricTable::parseValue() {
    if (!config.value.has_value()) {
        errorText = "No metric.";
        columns.clear();
        rows.clear();
        parsedValue.reset();
        return;
    }

    const auto* value = std::any_cast<Parser::Map>(&config.value);
    if (!value) {
        errorText = "Invalid metric type.";
        columns.clear();
        rows.clear();
        parsedValue.reset();
        return;
    }

    if (parsedValue && *value == *parsedValue) {
        return;
    }

    parsedValue = *value;
    errorText.clear();
    columns.clear();
    rows.clear();
    if (Parser::Deserialize(*value, "columns", columns) != Result::SUCCESS ||
        Parser::Deserialize(*value, "rows", rows) != Result::SUCCESS) {
        errorText = "Invalid table data.";
        return;
    }
    if (std::any_of(rows.begin(), rows.end(), [&](const auto& row) { return row.size() != columns.size(); })) {
        errorText = "Invalid table row size.";
        return;
    }

    if (columns.empty()) {
        errorText = "No data.";
    }
}

}  // namespace Jetstream
