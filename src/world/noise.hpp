#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>

namespace grphx {

// Ken Perlin's improved gradient noise, seeded. Returns values roughly in [-1, 1].
class PerlinNoise {
public:
    explicit PerlinNoise(uint32_t seed) {
        std::array<uint8_t, 256> p{};
        std::iota(p.begin(), p.end(), uint8_t{0});
        std::shuffle(p.begin(), p.end(), std::mt19937{seed});
        for (int i = 0; i < 512; ++i)
            perm_[i] = p[i & 255];
    }

    float noise(float x, float y, float z = 0.0f) const {
        const int xi = static_cast<int>(std::floor(x)) & 255;
        const int yi = static_cast<int>(std::floor(y)) & 255;
        const int zi = static_cast<int>(std::floor(z)) & 255;
        x -= std::floor(x);
        y -= std::floor(y);
        z -= std::floor(z);
        const float u = fade(x), v = fade(y), w = fade(z);

        const int a = perm_[xi] + yi, aa = perm_[a] + zi, ab = perm_[a + 1] + zi;
        const int b = perm_[xi + 1] + yi, ba = perm_[b] + zi, bb = perm_[b + 1] + zi;

        return lerp(w,
                    lerp(v, lerp(u, grad(perm_[aa], x, y, z), grad(perm_[ba], x - 1, y, z)),
                         lerp(u, grad(perm_[ab], x, y - 1, z), grad(perm_[bb], x - 1, y - 1, z))),
                    lerp(v, lerp(u, grad(perm_[aa + 1], x, y, z - 1), grad(perm_[ba + 1], x - 1, y, z - 1)),
                         lerp(u, grad(perm_[ab + 1], x, y - 1, z - 1), grad(perm_[bb + 1], x - 1, y - 1, z - 1))));
    }

    // Fractal Brownian motion: several octaves of noise at increasing frequency and decreasing amplitude.
    float fbm(float x, float y, int octaves, float lacunarity = 2.0f, float gain = 0.5f) const {
        float sum = 0.0f, amplitude = 1.0f, norm = 0.0f;
        for (int i = 0; i < octaves; ++i) {
            sum += amplitude * noise(x, y, static_cast<float>(i) * 17.3f);
            norm += amplitude;
            x *= lacunarity;
            y *= lacunarity;
            amplitude *= gain;
        }
        return sum / norm;
    }

private:
    static float fade(float t) { return t * t * t * (t * (t * 6 - 15) + 10); }
    static float lerp(float t, float a, float b) { return a + t * (b - a); }
    static float grad(int hash, float x, float y, float z) {
        const int h = hash & 15;
        const float u = h < 8 ? x : y;
        const float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
        return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
    }

    std::array<int, 512> perm_{};
};

} // namespace grphx
