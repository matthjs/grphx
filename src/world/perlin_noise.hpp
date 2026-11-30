#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace grphx
{

// Ken Perlin's improved gradient noise, seeded. Returns values roughly in [-1, 1].
class PerlinNoise
{
    std::array<int, 512> d_perm{};

    public:
        explicit PerlinNoise(uint32_t seed);

        float noise(float x, float y, float z = 0.0f) const;
        // Fractal Brownian motion: octaves of noise at rising frequency and falling amplitude.
        float
        fbm(float x, float y, size_t octaves, float lacunarity = 2.0f, float gain = 0.5f) const;
};

} // namespace grphx
