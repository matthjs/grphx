#include "gfx/cloud_noise.hpp"

#include "core/parallel.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>

namespace grphx::gfx
{

namespace
{

uint32_t hash(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Feature point inside a grid cell, in [0, 1)^3.
glm::vec3 featurePoint(glm::ivec3 cell, uint32_t salt)
{
    uint32_t const seed = hash(
        static_cast<uint32_t>(cell.x) * 73856093u ^ static_cast<uint32_t>(cell.y) * 19349663u ^
        static_cast<uint32_t>(cell.z) * 83492791u ^ salt * 2654435761u);
    return {
        static_cast<float>(seed & 1023u) / 1024.0f,
        static_cast<float>((seed >> 10) & 1023u) / 1024.0f,
        static_cast<float>((seed >> 20) & 1023u) / 1024.0f};
}

// Distance to the nearest feature point on a periodic grid of `cells` per side (tiles in [0, 1)).
float worley(glm::vec3 position, int cells, uint32_t salt)
{
    glm::vec3 const grid = position * static_cast<float>(cells);
    glm::ivec3 const base = glm::ivec3(glm::floor(grid));
    float nearest = 1e9f;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                glm::ivec3 const cell = base + glm::ivec3(dx, dy, dz);
                glm::ivec3 const wrapped = ((cell % cells) + cells) % cells;
                glm::vec3 const feature = glm::vec3(cell) + featurePoint(wrapped, salt);
                glm::vec3 const offset = grid - feature;
                nearest = std::min(nearest, glm::dot(offset, offset));
            }
    return std::min(std::sqrt(nearest), 1.0f);
}

// Inverted Worley in three octaves: round, billowy blobs.
float billows(glm::vec3 position, int cells, uint32_t salt)
{
    float const value = worley(position, cells, salt) * 0.625f +
        worley(position, cells * 2, salt + 1) * 0.25f +
        worley(position, cells * 4, salt + 2) * 0.125f;
    return std::clamp(1.0f - value, 0.0f, 1.0f);
}

uint8_t toByte(float value)
{
    return static_cast<uint8_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
}

} // namespace

std::vector<uint8_t> generateCloudNoise(uint32_t size)
{
    std::vector<uint8_t> texels(static_cast<size_t>(size) * size * size * 4);
    parallelFor(
        size,
        [&](size_t firstSlice, size_t endSlice)
        {
            for (size_t z = firstSlice; z != endSlice; ++z)
                for (size_t y = 0; y != size; ++y)
                    for (size_t x = 0; x != size; ++x)
                    {
                        glm::vec3 const position =
                            (glm::vec3(x, y, z) + 0.5f) / static_cast<float>(size);
                        size_t const texel = ((z * size + y) * size + x) * 4;
                        texels[texel + 0] = toByte(billows(position, 4, 0));
                        texels[texel + 1] = toByte(billows(position, 8, 10));
                    }
        });
    // After all workers finish, pair each slice with its successor for one filtered fetch.
    size_t const stride = static_cast<size_t>(size) * size * 4;
    for (size_t texel = 0; texel < texels.size(); texel += 4)
    {
        size_t const next =
            texel + stride < texels.size() ? texel + stride : texel + stride - texels.size();
        texels[texel + 2] = texels[next];
        texels[texel + 3] = texels[next + 1];
    }
    return texels;
}

} // namespace grphx::gfx
