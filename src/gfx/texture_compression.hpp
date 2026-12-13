#pragma once

#include "gfx/mesh.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace grphx::gfx
{

// The bytes of a BC7 mip chain: 16 per block of 4x4 texels, partial blocks rounded up.
size_t bc7Size(uint32_t width, uint32_t height, uint32_t mipLevels);

// The texture whose encoded file (PNG, JPEG) is `source`, as a BC7 mip chain: about a quarter
// of the memory of RGBA8 with its mips. `linear` marks data (normals, roughness) rather than
// colour: its mips are averaged without the sRGB transfer functions and it is stored as BC7
// UNORM. Compressing takes a while, so the result is cached on disk, keyed by `source` and
// `linear`; `decode` is called only when it isn't there. Nothing if that fails.
std::optional<ImageData> compressedTexture(
    std::span<std::byte const> source,
    bool linear,
    std::function<std::optional<ImageData>()> const &decode);

} // namespace grphx::gfx
