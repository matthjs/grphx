#include "anim/glb.hpp"

#include <cstddef>
#include <cstring>
#include <fstream>
#include <iterator>

namespace grphx
{

std::optional<GlbFile> readGlb(std::filesystem::path const &path)
{
    std::ifstream stream(path, std::ios::binary);
    std::vector<uint8_t> const bytes{std::istreambuf_iterator<char>(stream), {}};
    if (bytes.size() < 20)
        return std::nullopt;
    if (std::memcmp(bytes.data(), "glTF", 4) != 0)
        return GlbFile{.json = std::string(bytes.begin(), bytes.end()), .binary = {}};
    auto const word = [&](size_t offset)
    {
        uint32_t value = 0;
        std::memcpy(&value, bytes.data() + offset, 4);
        return value;
    };
    GlbFile file;
    size_t offset = 12;
    while (offset + 8 <= bytes.size())
    {
        uint32_t const length = word(offset);
        uint32_t const type = word(offset + 4);
        if (offset + 8 + length > bytes.size())
            break;
        auto const begin = bytes.begin() + static_cast<std::ptrdiff_t>(offset + 8);
        if (type == 0x4E4F534A) // "JSON"
            file.json.assign(begin, begin + length);
        else if (type == 0x004E4942) // "BIN"
            file.binary.assign(begin, begin + length);
        offset += 8 + length;
    }
    return file;
}

} // namespace grphx
