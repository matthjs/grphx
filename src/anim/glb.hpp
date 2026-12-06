#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace grphx
{

// A .glb's JSON and binary chunks; a plain .gltf file is all JSON.
struct GlbFile
{
    std::string          json;
    std::vector<uint8_t> binary;
};

std::optional<GlbFile> readGlb(std::filesystem::path const &path);

} // namespace grphx
