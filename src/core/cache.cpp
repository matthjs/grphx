#include "core/cache.hpp"

#include "core/log.hpp"
#include "core/paths.hpp"

#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <thread>

namespace grphx::cache
{

std::optional<std::vector<std::byte>> read(std::filesystem::path const &name)
{
    std::ifstream file(paths::cacheDirectory() / name, std::ios::binary | std::ios::ate);
    if (not file)
        return std::nullopt;
    std::streamsize const size = file.tellg();
    if (size < 0)
        return std::nullopt;
    std::vector<std::byte> data(static_cast<size_t>(size));
    file.seekg(0);
    if (not file.read(reinterpret_cast<char *>(data.data()), size))
        return std::nullopt;
    return data;
}

void write(std::filesystem::path const &name, std::span<std::byte const> data)
{
    std::filesystem::path const path = paths::cacheDirectory() / name;
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    // Written beside it first, then moved over it in one step. The thread's id keeps two
    // writers of the same entry apart.
    std::filesystem::path temporary = path;
    temporary += std::format(".{}.tmp", std::hash<std::thread::id>{}(std::this_thread::get_id()));
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        file.write(
            reinterpret_cast<char const *>(data.data()), static_cast<std::streamsize>(data.size()));
        if (not file)
        {
            log::warn("Cannot write the cache file {}", path.string());
            return;
        }
    }
    std::filesystem::rename(temporary, path, error);
    if (error)
    {
        std::filesystem::remove(temporary, error);
        log::warn("Cannot write the cache file {}", path.string());
    }
}

bool Reader::read(std::span<std::byte> out)
{
    if (d_data.size() < out.size())
        return false;
    std::memcpy(out.data(), d_data.data(), out.size());
    d_data = d_data.subspan(out.size());
    return true;
}

} // namespace grphx::cache
