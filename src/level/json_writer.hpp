#pragma once

#include <glm/glm.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace grphx
{

// Writes JSON with a fixed layout, so that saved files diff cleanly: one key per line, numbers in
// their shortest form that reads back to the same float, vectors on one line.
class JsonWriter
{
    std::string       d_text;
    std::vector<bool> d_empty; // per open object or array: nothing written in it yet

    public:
        // An object: in an array without a key, in an object with one.
        void beginObject(std::string_view key = {});
        void endObject();
        // An array of objects, one per line.
        void beginArray(std::string_view key);
        void endArray();

        void value(std::string_view key, std::string_view text);
        void value(std::string_view key, float number);
        void value(std::string_view key, size_t number);
        void value(std::string_view key, bool flag);
        void value(std::string_view key, glm::vec2 v);
        void value(std::string_view key, glm::vec3 v);
        void value(std::string_view key, glm::vec4 v);
        void value(std::string_view key, std::vector<float> const &numbers);

        // The document, ending in a newline.
        std::string text() const { return d_text + '\n'; }

    private:
        // Starts the next member: a comma after the previous one, a new line, its key.
        void member(std::string_view key);
        void numbers(std::string_view key, float const *values, size_t count);
        static void appendQuoted(std::string &out, std::string_view text);
        static void appendNumber(std::string &out, float value);
};

} // namespace grphx
