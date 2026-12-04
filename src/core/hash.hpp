#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace grphx
{

// 64-bit FNV-1a over everything added: a fingerprint of data for cache keys (not for security).
class Hash
{
    uint64_t d_value = 0xcbf29ce484222325;

    public:
        void add(std::span<std::byte const> bytes);
        void add(std::string_view text);
        void add(uint64_t value);

        uint64_t value() const { return d_value; }
};

} // namespace grphx
