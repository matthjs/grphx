#include "level/json_writer.hpp"

#include <array>
#include <charconv>
#include <format>
#include <span>

namespace grphx
{

void JsonWriter::beginObject(std::string_view key)
{
    if (not d_empty.empty())
        member(key);
    d_text += '{';
    d_empty.push_back(true);
}

void JsonWriter::endObject()
{
    bool const empty = d_empty.back();
    d_empty.pop_back();
    if (not empty)
        d_text += '\n' + std::string(4 * d_empty.size(), ' ');
    d_text += '}';
}

void JsonWriter::beginArray(std::string_view key)
{
    member(key);
    d_text += '[';
    d_empty.push_back(true);
}

void JsonWriter::endArray()
{
    bool const empty = d_empty.back();
    d_empty.pop_back();
    if (not empty)
        d_text += '\n' + std::string(4 * d_empty.size(), ' ');
    d_text += ']';
}

void JsonWriter::value(std::string_view key, std::string_view text)
{
    member(key);
    appendQuoted(d_text, text);
}

void JsonWriter::value(std::string_view key, float number)
{
    member(key);
    appendNumber(d_text, number);
}

void JsonWriter::value(std::string_view key, size_t number)
{
    member(key);
    d_text += std::to_string(number);
}

void JsonWriter::value(std::string_view key, bool flag)
{
    member(key);
    d_text += flag ? "true" : "false";
}

void JsonWriter::value(std::string_view key, glm::vec2 v)
{
    numbers(key, &v.x, 2);
}

void JsonWriter::value(std::string_view key, glm::vec3 v)
{
    numbers(key, &v.x, 3);
}

void JsonWriter::value(std::string_view key, glm::vec4 v)
{
    numbers(key, &v.x, 4);
}

void JsonWriter::value(std::string_view key, std::vector<float> const &values)
{
    numbers(key, values.data(), values.size());
}

void JsonWriter::member(std::string_view key)
{
    if (not d_empty.back())
        d_text += ',';
    d_empty.back() = false;
    d_text += '\n' + std::string(4 * d_empty.size(), ' ');
    if (key.empty())
        return;
    appendQuoted(d_text, key);
    d_text += ": ";
}

void JsonWriter::numbers(std::string_view key, float const *values, size_t count)
{
    member(key);
    d_text += '[';
    bool first = true;
    for (float const number : std::span(values, count))
    {
        if (not first)
            d_text += ", ";
        first = false;
        appendNumber(d_text, number);
    }
    d_text += ']';
}

void JsonWriter::appendQuoted(std::string &out, std::string_view text)
{
    out += '"';
    for (char const c : text)
    {
        if (c == '"' or c == '\\')
            out += '\\';
        if (static_cast<unsigned char>(c) < 0x20)
        {
            out += std::format("\\u{:04x}", static_cast<unsigned>(c));
            continue;
        }
        out += c;
    }
    out += '"';
}

void JsonWriter::appendNumber(std::string &out, float value)
{
    if (value == 0.0f)
        value = 0.0f; // no "-0"
    std::array<char, 32> buffer{};
    auto const result = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    out.append(buffer.data(), result.ptr);
}

} // namespace grphx
