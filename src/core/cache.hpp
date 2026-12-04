#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace grphx::cache
{

// Derived data kept between runs (paths::cacheDirectory()), one file per entry; `name` is
// relative to the cache folder. A file is replaced whole, so a reader never sees half of one.
std::optional<std::vector<std::byte>> read(std::filesystem::path const &name);
void write(std::filesystem::path const &name, std::span<std::byte const> data);

// Reads plain values back from a cache file in the order they were appended.
class Reader
{
    std::span<std::byte const> d_data;

    public:
        explicit Reader(std::span<std::byte const> data) :
            d_data(data)
        {
        }

        // False, and nothing read, if fewer than `out.size()` bytes are left.
        bool read(std::span<std::byte> out);
        template <typename T> bool read(T &value)
        {
            return read(std::as_writable_bytes(std::span(&value, 1)));
        }
        bool atEnd() const { return d_data.empty(); }
};

// Appends plain values (their bytes as in memory: the cache is only read on this machine).
template <typename T> void append(std::vector<std::byte> &out, T const &value)
{
    auto const bytes = std::as_bytes(std::span(&value, 1));
    out.insert(out.end(), bytes.begin(), bytes.end());
}

} // namespace grphx::cache
