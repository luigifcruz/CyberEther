#ifndef JETSTREAM_TOOLS_JSON_HH
#define JETSTREAM_TOOLS_JSON_HH

#include "jetstream/parser.hh"

#include <any>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace Jetstream::Value {

JETSTREAM_API Result ToJson(const Parser::Map& data, nlohmann::json& json);
JETSTREAM_API Result ToJson(const std::any& value, nlohmann::json& json);
JETSTREAM_API bool TryToJson(const std::any& value, nlohmann::json& json);
JETSTREAM_API std::string StringField(const nlohmann::json& object, const char* name);
JETSTREAM_API std::vector<std::string> StringList(const nlohmann::json& object, const char* name);
JETSTREAM_API Result FromJson(const nlohmann::json& json, Parser::Map& data);

}  // namespace Jetstream::Value

#endif  // JETSTREAM_TOOLS_JSON_HH
