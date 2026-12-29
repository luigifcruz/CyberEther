#ifndef JETSTREAM_TOOLS_ATTRIBUTE_JSON_HH
#define JETSTREAM_TOOLS_ATTRIBUTE_JSON_HH

#include "jetstream/macros.hh"
#include "jetstream/parser.hh"
#include "tools/vector_types.hh"

#include <algorithm>
#include <any>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace Jetstream::Value {

namespace AttributeJson {

inline constexpr U8 kUtf8AsciiMax = 0x7F;
inline constexpr U8 kUtf8ContinuationMin = 0x80;
inline constexpr U8 kUtf8ContinuationMax = 0xBF;
inline constexpr U8 kUtf8TwoByteMin = 0xC2;
inline constexpr U8 kUtf8TwoByteMax = 0xDF;
inline constexpr U8 kUtf8ThreeByteMin = 0xE0;
inline constexpr U8 kUtf8ThreeByteMax = 0xEF;
inline constexpr U8 kUtf8ThreeByteOverlongLead = 0xE0;
inline constexpr U8 kUtf8ThreeByteOverlongSecondMin = 0xA0;
inline constexpr U8 kUtf8SurrogateLead = 0xED;
inline constexpr U8 kUtf8SurrogateSecondMax = 0x9F;
inline constexpr U8 kUtf8FourByteMin = 0xF0;
inline constexpr U8 kUtf8FourByteMax = 0xF4;
inline constexpr U8 kUtf8FourByteOverlongLead = 0xF0;
inline constexpr U8 kUtf8FourByteOverlongSecondMin = 0x90;
inline constexpr U8 kUtf8FourByteMaxLead = 0xF4;
inline constexpr U8 kUtf8FourByteMaxSecondMax = 0x8F;
inline constexpr U64 kUtf8TwoByteLength = 2;
inline constexpr U64 kUtf8ThreeByteLength = 3;
inline constexpr U64 kUtf8FourByteLength = 4;

inline bool ValidUtf8(std::string_view text) {
    U64 index = 0;
    while (index < text.size()) {
        const U8 byte = static_cast<U8>(text[index]);
        if (byte <= kUtf8AsciiMax) {
            ++index;
            continue;
        }
        if (byte >= kUtf8TwoByteMin && byte <= kUtf8TwoByteMax) {
            if (index + 1 >= text.size()) {
                return false;
            }
            const U8 second = static_cast<U8>(text[index + 1]);
            if (second < kUtf8ContinuationMin || second > kUtf8ContinuationMax) {
                return false;
            }
            index += kUtf8TwoByteLength;
            continue;
        }
        if (byte >= kUtf8ThreeByteMin && byte <= kUtf8ThreeByteMax) {
            if (index + 2 >= text.size()) {
                return false;
            }
            const U8 second = static_cast<U8>(text[index + 1]);
            const U8 third = static_cast<U8>(text[index + 2]);
            const U8 secondMin = byte == kUtf8ThreeByteOverlongLead ? kUtf8ThreeByteOverlongSecondMin
                                                                    : kUtf8ContinuationMin;
            const U8 secondMax = byte == kUtf8SurrogateLead ? kUtf8SurrogateSecondMax : kUtf8ContinuationMax;
            if (second < secondMin || second > secondMax ||
                third < kUtf8ContinuationMin || third > kUtf8ContinuationMax) {
                return false;
            }
            index += kUtf8ThreeByteLength;
            continue;
        }
        if (byte >= kUtf8FourByteMin && byte <= kUtf8FourByteMax) {
            if (index + 3 >= text.size()) {
                return false;
            }
            const U8 second = static_cast<U8>(text[index + 1]);
            const U8 third = static_cast<U8>(text[index + 2]);
            const U8 fourth = static_cast<U8>(text[index + 3]);
            const U8 secondMin = byte == kUtf8FourByteOverlongLead ? kUtf8FourByteOverlongSecondMin
                                                                   : kUtf8ContinuationMin;
            const U8 secondMax = byte == kUtf8FourByteMaxLead ? kUtf8FourByteMaxSecondMax : kUtf8ContinuationMax;
            if (second < secondMin || second > secondMax ||
                third < kUtf8ContinuationMin || third > kUtf8ContinuationMax ||
                fourth < kUtf8ContinuationMin || fourth > kUtf8ContinuationMax) {
                return false;
            }
            index += kUtf8FourByteLength;
            continue;
        }
        return false;
    }
    return true;
}

template<typename Visitor>
bool Visit(Visitor&& visit) {
    const auto scalars = [&]<typename... Types>() {
        return (visit.template operator()<Types>(VectorTypes::Name<Types>()) || ...);
    };
    return scalars.template operator()<bool, std::string, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, CF32, CF64>() ||
           visit.template operator()<std::vector<I64>>("vector<I64>") ||
           visit.template operator()<std::vector<U64>>("vector<U64>") ||
           visit.template operator()<std::vector<F32>>("vector<F32>") ||
           visit.template operator()<std::vector<F64>>("vector<F64>");
}

template<typename T>
bool Valid(const nlohmann::json& data) {
    if constexpr (std::is_same_v<T, bool>) {
        return data.is_boolean();
    } else if constexpr (std::is_same_v<T, std::string>) {
        return data.is_string() && ValidUtf8(data.get_ref<const std::string&>());
    } else if constexpr (std::is_integral_v<T>) {
        if (data.is_number_unsigned()) {
            return std::in_range<T>(data.get<U64>());
        }
        return data.is_number_integer() && std::in_range<T>(data.get<I64>());
    } else if constexpr (std::is_floating_point_v<T>) {
        return data.is_number() && std::abs(data.get<F64>()) <= std::numeric_limits<T>::max();
    } else {
        return data.is_array() && (!VectorTypes::IsComplex<T> || data.size() == 2) &&
               std::all_of(data.begin(), data.end(), Valid<typename T::value_type>);
    }
}

}  // namespace AttributeJson

inline Result EncodeAttribute(const std::any& value,
                              nlohmann::json& entry,
                              const U64 remainingDepth = 0,
                              std::string_view* error = nullptr) {
    const auto* map = std::any_cast<Parser::Map>(&value);
    const auto* sequence = std::any_cast<Parser::Sequence>(&value);
    if (!remainingDepth && (map || sequence)) {
        if (error) {
            *error = "exceeds the nesting limit";
        }
        return Result::ERROR;
    }
    if (map) {
        nlohmann::json encoded = {{"type", "map"}, {"value", nlohmann::json::object()}};
        auto& data = encoded.at("value");
        for (const auto& field : *map) {
            if (!AttributeJson::ValidUtf8(field.key)) {
                if (error) {
                    *error = "contains invalid UTF-8";
                }
                return Result::ERROR;
            }
            nlohmann::json child;
            JST_CHECK(EncodeAttribute(field.value, child, remainingDepth - 1, error));
            data[field.key] = std::move(child);
        }
        entry = std::move(encoded);

        return Result::SUCCESS;
    }
    if (sequence) {
        nlohmann::json encoded = {{"type", "sequence"}, {"value", nlohmann::json::array()}};
        auto& data = encoded.at("value");
        for (const auto& item : *sequence) {
            nlohmann::json child;
            JST_CHECK(EncodeAttribute(item, child, remainingDepth - 1, error));
            data.push_back(std::move(child));
        }
        entry = std::move(encoded);

        return Result::SUCCESS;
    }

    Result result = Result::SKIP;
    AttributeJson::Visit([&]<typename T>(const std::string_view type) {
        const auto* typed = std::any_cast<T>(&value);
        if (!typed) {
            return false;
        }
        nlohmann::json encoded;
        if constexpr (VectorTypes::IsComplex<T>) {
            encoded = {{"type", type}, {"value", {typed->real(), typed->imag()}}};
        } else {
            encoded = {{"type", type}, {"value", *typed}};
        }

        if (AttributeJson::Valid<T>(encoded.at("value"))) {
            entry = std::move(encoded);
            result = Result::SUCCESS;
        } else {
            result = Result::ERROR;
            if (error) {
                *error = std::is_same_v<T, std::string> ? "contains invalid UTF-8"
                                                        : "contains a non-finite number";
            }
        }
        return true;
    });

    return result;
}

inline bool DecodeAttribute(const nlohmann::json& entry, std::any& value, const U64 remainingDepth = 0) {
    if (!entry.is_object() || !entry.contains("type") || !entry.at("type").is_string() || !entry.contains("value")) {
        return false;
    }
    const auto& name = entry.at("type").get_ref<const std::string&>();
    const auto& data = entry.at("value");
    if (remainingDepth && name == "map" && data.is_object()) {
        Parser::Map map;
        for (const auto& [key, field] : data.items()) {
            std::any decoded;
            if (!AttributeJson::ValidUtf8(key) || !DecodeAttribute(field, decoded, remainingDepth - 1)) {
                return false;
            }
            map[key] = std::move(decoded);
        }
        value = std::move(map);
        return true;
    }
    if (remainingDepth && name == "sequence" && data.is_array()) {
        Parser::Sequence sequence;
        sequence.reserve(data.size());
        for (const auto& item : data) {
            std::any decoded;
            if (!DecodeAttribute(item, decoded, remainingDepth - 1)) {
                return false;
            }
            sequence.push_back(std::move(decoded));
        }
        value = std::move(sequence);
        return true;
    }

    return AttributeJson::Visit([&]<typename T>(const std::string_view type) {
        if (name != type || !AttributeJson::Valid<T>(data)) {
            return false;
        }
        if constexpr (VectorTypes::IsComplex<T>) {
            using Scalar = typename T::value_type;
            value = T(data[0].get<Scalar>(), data[1].get<Scalar>());
        } else {
            value = data.get<T>();
        }

        return true;
    });
}

}  // namespace Jetstream::Value

#endif  // JETSTREAM_TOOLS_ATTRIBUTE_JSON_HH
