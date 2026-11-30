#include "world/perlin_noise.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace grphx
{

namespace
{

float fade(float t)
{
    return t * t * t * (t * (t * 6 - 15) + 10);
}

float lerp(float t, float a, float b)
{
    return a + t * (b - a);
}

// Dot product of (x, y, z) with one of 12 gradient directions picked by the hash.
float grad(int hash, float x, float y, float z)
{
    int const h = hash & 15;
    float const u = h < 8 ? x : y;
    float const v = h < 4 ? y : (h == 12 or h == 14 ? x : z);
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}

} // namespace

PerlinNoise::PerlinNoise(uint32_t seed)
{
    std::array<uint8_t, 256> shuffled{};
    std::ranges::iota(shuffled, uint8_t{0});
    std::ranges::shuffle(shuffled, std::mt19937{seed});
    for (size_t idx = 0; idx != d_perm.size(); ++idx)
        d_perm[idx] = shuffled[idx & 255];
}

float PerlinNoise::noise(float x, float y, float z) const
{
    int const xi = static_cast<int>(std::floor(x)) & 255;
    int const yi = static_cast<int>(std::floor(y)) & 255;
    int const zi = static_cast<int>(std::floor(z)) & 255;
    x -= std::floor(x);
    y -= std::floor(y);
    z -= std::floor(z);
    float const u = fade(x);
    float const v = fade(y);
    float const w = fade(z);

    int const a = d_perm[xi] + yi;
    int const aa = d_perm[a] + zi;
    int const ab = d_perm[a + 1] + zi;
    int const b = d_perm[xi + 1] + yi;
    int const ba = d_perm[b] + zi;
    int const bb = d_perm[b + 1] + zi;

    float const front = lerp(
        v,
        lerp(u, grad(d_perm[aa], x, y, z), grad(d_perm[ba], x - 1, y, z)),
        lerp(u, grad(d_perm[ab], x, y - 1, z), grad(d_perm[bb], x - 1, y - 1, z)));
    float const back = lerp(
        v,
        lerp(u, grad(d_perm[aa + 1], x, y, z - 1), grad(d_perm[ba + 1], x - 1, y, z - 1)),
        lerp(u, grad(d_perm[ab + 1], x, y - 1, z - 1), grad(d_perm[bb + 1], x - 1, y - 1, z - 1)));
    return lerp(w, front, back);
}

float PerlinNoise::fbm(float x, float y, size_t octaves, float lacunarity, float gain) const
{
    float sum = 0.0f;
    float amplitude = 1.0f;
    float norm = 0.0f;
    for (size_t octave = 0; octave < octaves; ++octave)
    {
        sum += amplitude * noise(x, y, static_cast<float>(octave) * 17.3f);
        norm += amplitude;
        x *= lacunarity;
        y *= lacunarity;
        amplitude *= gain;
    }
    return sum / norm;
}

} // namespace grphx
