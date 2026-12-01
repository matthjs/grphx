#pragma once

#include <cstdint>
#include <vector>

namespace grphx::gfx
{

// Tileable 3D noise for volumetric clouds, size^3 texels of RGBA8, stored as `size` slices of
// size x size (z-major). Channels are layered Worley noise ("billowy" cells) at rising frequency:
// R = cloud shapes, G = medium detail, B = fine detail.
std::vector<uint8_t> generateCloudNoise(uint32_t size);

} // namespace grphx::gfx
