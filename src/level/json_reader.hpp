#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <simdjson.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace grphx
{

// Reads the members of one JSON object into variables. A missing member leaves its variable as it
// is (its default); a member of the wrong type records an error, and the first error is kept.
class JsonReader
{
    simdjson::dom::object  d_object;
    std::string           *d_error;

    public:
        // `error` receives the first error; it must outlive the reader.
        JsonReader(simdjson::dom::element element, std::string &error);

        bool valid() const { return d_error->empty(); }
        bool has(std::string_view key) const;
        // The member, if present; records an error when it is not an object.
        bool object(std::string_view key, simdjson::dom::element &out) const;
        // The elements of an array member (empty when missing).
        std::vector<simdjson::dom::element> array(std::string_view key) const;

        void read(std::string_view key, std::string &out) const;
        void read(std::string_view key, float &out) const;
        void read(std::string_view key, size_t &out) const;
        void read(std::string_view key, uint32_t &out) const;
        void read(std::string_view key, bool &out) const;
        void read(std::string_view key, glm::vec2 &out) const;
        void read(std::string_view key, glm::vec3 &out) const;
        // A quaternion written as [x, y, z, w].
        void read(std::string_view key, glm::quat &out) const;
        void read(std::string_view key, std::vector<float> &out) const;

    private:
        void fail(std::string_view key, std::string_view expected) const;
        // Reads an array of exactly `count` numbers; false (and an error) otherwise.
        bool numbers(std::string_view key, std::span<float> out) const;
};

} // namespace grphx
