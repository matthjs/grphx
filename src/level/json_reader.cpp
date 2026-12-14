#include "level/json_reader.hpp"

#include <format>

namespace grphx
{

JsonReader::JsonReader(simdjson::dom::element element, std::string &error) :
    d_error(&error)
{
    if (element.get_object().get(d_object) and d_error->empty())
        *d_error = "expected an object";
}

bool JsonReader::has(std::string_view key) const
{
    simdjson::dom::element value;
    return not d_object[key].get(value);
}

bool JsonReader::object(std::string_view key, simdjson::dom::element &out) const
{
    if (d_object[key].get(out))
        return false;
    if (out.is_object())
        return true;
    fail(key, "an object");
    return false;
}

std::vector<simdjson::dom::element> JsonReader::array(std::string_view key) const
{
    simdjson::dom::element value;
    if (d_object[key].get(value))
        return {};
    simdjson::dom::array items;
    if (value.get_array().get(items))
    {
        fail(key, "an array");
        return {};
    }
    return {items.begin(), items.end()};
}

void JsonReader::read(std::string_view key, std::string &out) const
{
    simdjson::dom::element value;
    if (d_object[key].get(value))
        return;
    std::string_view text;
    if (value.get_string().get(text))
        return fail(key, "a string");
    out = text;
}

void JsonReader::read(std::string_view key, float &out) const
{
    simdjson::dom::element value;
    if (d_object[key].get(value))
        return;
    double number = 0.0;
    if (value.get_double().get(number))
        return fail(key, "a number");
    out = static_cast<float>(number);
}

void JsonReader::read(std::string_view key, size_t &out) const
{
    simdjson::dom::element value;
    if (d_object[key].get(value))
        return;
    uint64_t number = 0;
    if (value.get_uint64().get(number))
        return fail(key, "a whole number");
    out = static_cast<size_t>(number);
}

void JsonReader::read(std::string_view key, uint32_t &out) const
{
    size_t number = out;
    read(key, number);
    out = static_cast<uint32_t>(number);
}

void JsonReader::read(std::string_view key, bool &out) const
{
    simdjson::dom::element value;
    if (d_object[key].get(value))
        return;
    if (value.get_bool().get(out))
        fail(key, "true or false");
}

void JsonReader::read(std::string_view key, glm::vec2 &out) const
{
    numbers(key, std::span(&out.x, 2));
}

void JsonReader::read(std::string_view key, glm::vec3 &out) const
{
    numbers(key, std::span(&out.x, 3));
}

void JsonReader::read(std::string_view key, glm::quat &out) const
{
    glm::vec4 xyzw(out.x, out.y, out.z, out.w);
    if (numbers(key, std::span(&xyzw.x, 4)))
        out = glm::quat(xyzw.w, xyzw.x, xyzw.y, xyzw.z);
}

void JsonReader::read(std::string_view key, std::vector<float> &out) const
{
    if (not has(key))
        return;
    std::vector<float> values;
    for (simdjson::dom::element const item : array(key))
    {
        double number = 0.0;
        if (item.get_double().get(number))
            return fail(key, "an array of numbers");
        values.push_back(static_cast<float>(number));
    }
    out = std::move(values);
}

void JsonReader::fail(std::string_view key, std::string_view expected) const
{
    if (d_error->empty())
        *d_error = std::format("\"{}\": expected {}", key, expected);
}

bool JsonReader::numbers(std::string_view key, std::span<float> out) const
{
    if (not has(key))
        return false;
    std::vector<simdjson::dom::element> const items = array(key);
    if (items.size() != out.size())
    {
        fail(key, std::format("{} numbers", out.size()));
        return false;
    }
    for (size_t idx = 0; idx != items.size(); ++idx)
    {
        double number = 0.0;
        if (items[idx].get_double().get(number))
        {
            fail(key, std::format("{} numbers", out.size()));
            return false;
        }
        out[idx] = static_cast<float>(number);
    }
    return true;
}

} // namespace grphx
