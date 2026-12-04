#include "core/hash.hpp"

namespace grphx
{

void Hash::add(std::span<std::byte const> bytes)
{
    constexpr uint64_t kPrime = 0x100000001b3;
    for (std::byte const byte : bytes)
        d_value = (d_value ^ static_cast<uint64_t>(byte)) * kPrime;
}

void Hash::add(std::string_view text)
{
    add(std::as_bytes(std::span(text)));
    add(uint64_t{text.size()}); // "ab" + "c" differs from "a" + "bc"
}

void Hash::add(uint64_t value)
{
    add(std::as_bytes(std::span(&value, 1)));
}

} // namespace grphx
