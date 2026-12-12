#pragma once

#include <cstdint>
#include <vector>

namespace grphx::gfx
{

// Tileable 3D noise for volumetric clouds, size^3 texels of RGBA8, stored as `size` slices of
// size x size (z-major). RG hold the Worley shape and detail fields. BA repeat the next
// slice's RG, wrapping at the end so clouds.slang can interpolate z with one sample.
std::vector<uint8_t> generateCloudNoise(uint32_t size);

} // namespace grphx::gfx
