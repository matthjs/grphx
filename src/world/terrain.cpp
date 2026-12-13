#include "world/terrain.hpp"

#include "core/parallel.hpp"
#include "world/perlin_noise.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace grphx
{

namespace
{

constexpr float kGroundRoughness = 0.9f; // PBR shading: grassy soil has no visible sheen
constexpr float kShoreWobble = 0.22f;    // how far the shore wanders, as a share of the lake radius
constexpr float kBankSlope = 0.35f;      // rise of the ground beyond the shore, metres per metre

// Smooth minimum: like min(a, b), but blends over a range of `k` so the carved lake bed meets the
// hills without a crease.
float smoothMin(float a, float b, float k)
{
    float const h = std::max(k - std::abs(a - b), 0.0f) / k;
    return std::min(a, b) - h * h * k * 0.25f;
}

} // namespace

Terrain::Terrain(TerrainSettings const &settings) :
    d_settings(settings)
{
    PerlinNoise const noise(settings.seed);

    uint32_t const n = settings.samples;
    float const half = halfSize();
    glm::vec3 const center = settings.center;
    d_origin = {center.x - half, 0.0f, center.z - half}; // heights hold center.y
    d_heights.resize(static_cast<size_t>(n) * n);

    // Every height is independent: rows are spread over the CPU cores.
    parallelFor(
        n,
        [&](size_t firstRow, size_t endRow)
        {
            for (auto z = static_cast<uint32_t>(firstRow); z != endRow; ++z)
            {
                for (uint32_t x = 0; x < n; ++x)
                {
                    // From the middle: the shape doesn't depend on where the terrain lies.
                    float const wx = static_cast<float>(x) * settings.spacing - half;
                    float const wz = static_cast<float>(z) * settings.spacing - half;

                    // Broad rolling hills plus a little small-scale variation.
                    float const hills =
                        noise.fbm(wx / settings.hillScale, wz / settings.hillScale, 4) *
                        settings.hillHeight;
                    float const detail = noise.fbm(wx / 23.0f + 100.0f, wz / 23.0f, 2) * 0.4f;

                    // The tea hill in the middle: a flat top (for the table), smooth slopes all
                    // around. The surrounding hills stay lower near it so it stands out.
                    float const fromCenter = std::sqrt(wx * wx + wz * wz);
                    float const fromPlateau = std::max(fromCenter - settings.teaHillPlateau, 0.0f);
                    float const teaHill = settings.teaHillHeight *
                        std::exp(-std::pow(fromPlateau / settings.teaHillRadius, 2.0f));
                    float const surroundings =
                        0.35f + 0.65f * std::clamp((fromCenter - 30.0f) / 90.0f, 0.0f, 1.0f);

                    // Hills rise towards the edge of the world, enclosing the meadow in a round
                    // bowl.
                    float const edge = std::sqrt(wx * wx + wz * wz) / half;
                    float rim = std::pow(std::clamp((edge - 0.75f) / 0.3f, 0.0f, 1.0f), 2.0f) *
                        settings.rimHeight;
                    if (settings.rimRidges > 0.0f) // ridged noise: sharp crests, broad valleys
                    {
                        float const ridge =
                            1.0f - std::abs(noise.fbm(wx / 120.0f + 40.0f, wz / 120.0f, 3));
                        rim *= glm::mix(1.0f, 0.4f + 1.1f * ridge, settings.rimRidges);
                    }

                    d_heights[static_cast<size_t>(z) * n + x] =
                        center.y + teaHill + (hills + detail) * surroundings + rim;
                }
            }
        });
    carveLake(noise);
}

// Distance from the lake centre to its shore in the direction of `offset`.
float Terrain::shoreRadius(PerlinNoise const &noise, glm::vec2 offset) const
{
    float const angle = std::atan2(offset.y, offset.x);
    float const wobble = std::clamp(
        noise.noise(std::cos(angle) * 1.4f + 7.3f, std::sin(angle) * 1.4f + 3.1f, 0.5f) * 1.6f,
        -1.0f,
        1.0f);
    return d_settings.lakeRadius * (1.0f + kShoreWobble * wobble);
}

// Digs a bowl for the lake and picks its water level just below the lowest ground around it, so
// the water never spills: every point of the water's square that lies outside the shore stays
// above the surface.
void Terrain::carveLake(PerlinNoise const &noise)
{
    glm::vec2 const center = lakeCenter();
    float lowest = std::numeric_limits<float>::max();
    constexpr size_t kAngles = 180;
    for (size_t idx = 0; idx != kAngles; ++idx)
    {
        float const angle = glm::two_pi<float>() * static_cast<float>(idx) / kAngles;
        glm::vec2 const direction{std::cos(angle), std::sin(angle)};
        float const shore = shoreRadius(noise, direction);
        // From the shore out to the corners of the square the water surface covers (2.4 shores).
        for (size_t step = 0; step <= 14; ++step)
        {
            float const t = 1.0f + 0.1f * static_cast<float>(step);
            glm::vec2 const p = center + direction * shore * t;
            lowest = std::min(lowest, heightAt(p.x, p.y));
        }
    }
    d_waterLevel = lowest - 0.35f;

    uint32_t const n = d_settings.samples;
    float const reach = d_settings.lakeRadius * 3.0f;
    for (uint32_t z = 0; z < n; ++z)
    {
        for (uint32_t x = 0; x < n; ++x)
        {
            glm::vec2 const offset = glm::vec2(d_origin.x, d_origin.z) +
                glm::vec2(static_cast<float>(x), static_cast<float>(z)) * d_settings.spacing -
                center;
            float const distance = glm::length(offset);
            if (distance > reach)
                continue;
            // t: 0 in the middle, 1 at the shore. A round bowl below the water, a gentle bank
            // above.
            float const t = distance / shoreRadius(noise, offset);
            float const target = t < 1.0f
                ? d_waterLevel - d_settings.lakeDepth * (1.0f - t * t)
                : d_waterLevel + (t - 1.0f) * d_settings.lakeRadius * kBankSlope;
            float &height = d_heights[static_cast<size_t>(z) * n + x];
            height = smoothMin(height, target, 0.8f);
        }
    }
}

glm::vec2 Terrain::lakeCenter() const
{
    return glm::vec2(d_settings.center.x, d_settings.center.z) + d_settings.lakeCenter;
}

float Terrain::halfSize() const
{
    return 0.5f * static_cast<float>(d_settings.samples - 1) * d_settings.spacing;
}

float Terrain::sample(int x, int z) const
{
    int const n = static_cast<int>(d_settings.samples);
    x = std::clamp(x, 0, n - 1);
    z = std::clamp(z, 0, n - 1);
    return d_heights[static_cast<size_t>(z) * n + x];
}

float Terrain::heightAt(float x, float z) const
{
    float const gx = (x - d_origin.x) / d_settings.spacing;
    float const gz = (z - d_origin.z) / d_settings.spacing;
    int const x0 = static_cast<int>(std::floor(gx));
    int const z0 = static_cast<int>(std::floor(gz));
    float const fx = gx - static_cast<float>(x0);
    float const fz = gz - static_cast<float>(z0);
    float const h00 = sample(x0, z0);
    float const h10 = sample(x0 + 1, z0);
    float const h01 = sample(x0, z0 + 1);
    float const h11 = sample(x0 + 1, z0 + 1);
    return glm::mix(glm::mix(h00, h10, fx), glm::mix(h01, h11, fx), fz);
}

glm::vec3 Terrain::normalAt(float x, float z) const
{
    float const e = d_settings.spacing;
    float const dx = heightAt(x + e, z) - heightAt(x - e, z);
    float const dz = heightAt(x, z + e) - heightAt(x, z - e);
    return glm::normalize(glm::vec3(-dx, 2.0f * e, -dz));
}

gfx::MeshData Terrain::buildChunk(uint32_t chunkX, uint32_t chunkZ, uint32_t chunkQuads) const
{
    uint32_t const n = d_settings.samples;
    uint32_t const x0 = chunkX * chunkQuads;
    uint32_t const z0 = chunkZ * chunkQuads;
    uint32_t const x1 = std::min(x0 + chunkQuads, n - 1); // last sample, inclusive
    uint32_t const z1 = std::min(z0 + chunkQuads, n - 1);
    uint32_t const width = x1 - x0 + 1;
    gfx::MeshData mesh;

    for (uint32_t z = z0; z <= z1; ++z)
    {
        for (uint32_t x = x0; x <= x1; ++x)
        {
            float const wx = d_origin.x + static_cast<float>(x) * d_settings.spacing;
            float const wz = d_origin.z + static_cast<float>(z) * d_settings.spacing;
            float const h = sample(static_cast<int>(x), static_cast<int>(z));
            glm::vec3 const normal = normalAt(wx, wz);

            // Alpha 0: meadow ground, coloured in the shader (meadow.slang); red = bare dirt on
            // steep slopes.
            float const steep = std::clamp((1.0f - normal.y - 0.3f) * 3.0f, 0.0f, 0.7f);
            glm::vec4 const color(steep, 0.0f, 0.0f, 0.0f);

            mesh.vertices.push_back(
                {glm::vec4(wx, h, wz, 0.0f), glm::vec4(normal, kGroundRoughness), color});
        }
    }

    for (uint32_t z = 0; z + 1 < z1 - z0 + 1; ++z)
    {
        for (uint32_t x = 0; x + 1 < width; ++x)
        {
            uint32_t const i = z * width + x;
            mesh.indices.insert(
                mesh.indices.end(), {i, i + width, i + 1, i + 1, i + width, i + width + 1});
        }
    }
    return mesh;
}

} // namespace grphx
