#pragma once

#include <simdjson.h>

#include <string>
#include <string_view>
#include <vector>

namespace grphx::json
{

// Reads one value into `out`; returns an error message, empty on success.
inline std::string read(simdjson::dom::element value, std::string &out)
{
    std::string_view text;
    if (value.get_string().get(text))
        return "expected a string";
    out = text;
    return {};
}

inline std::string read(simdjson::dom::element value, bool &out)
{
    if (value.get_bool().get(out))
        return "expected true or false";
    return {};
}

inline std::string read(simdjson::dom::element value, float &out)
{
    double number = 0.0;
    if (value.get_double().get(number))
        return "expected a number";
    out = static_cast<float>(number);
    return {};
}

// The elements of an array (empty when the value is not one).
inline std::vector<simdjson::dom::element>
items(simdjson::simdjson_result<simdjson::dom::element> value)
{
    simdjson::dom::array array;
    if (value.get_array().get(array))
        return {};
    return {array.begin(), array.end()};
}

// A string value, or `fallback` when the value is not a string.
inline std::string_view
text(simdjson::simdjson_result<simdjson::dom::element> value, std::string_view fallback = "")
{
    std::string_view result;
    if (value.get_string().get(result))
        return fallback;
    return result;
}

} // namespace grphx::json
