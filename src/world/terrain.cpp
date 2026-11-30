#include "world/terrain.hpp"

#include "core/parallel.hpp"
#include "world/perlin_noise.hpp"

#include <algorithm>

namespace grphx
{

Terrain::Terrain(TerrainSettings const &settings) :
    d_settings(settings)
{
    PerlinNoise const noise(settings.seed);

    uint32_t const n = settings.samples;
    float const half = halfSize();
    d_origin = {-half, 0.0f, -half};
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
                    float const wx = d_origin.x + static_cast<float>(x) * settings.spacing;
                    float const wz = d_origin.z + static_cast<float>(z) * settings.spacing;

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
                    float const rim =
                        std::pow(std::clamp((edge - 0.75f) / 0.3f, 0.0f, 1.0f), 2.0f) *
                        settings.rimHeight;

                    d_heights[static_cast<size_t>(z) * n + x] =
                        teaHill + (hills + detail) * surroundings + rim;
                }
            }
        });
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
    PerlinNoise const colorNoise(d_settings.seed + 7);
    uint32_t const n = d_settings.samples;
    uint32_t const x0 = chunkX * chunkQuads;
    uint32_t const z0 = chunkZ * chunkQuads;
    uint32_t const x1 = std::min(x0 + chunkQuads, n - 1); // last sample, inclusive
    uint32_t const z1 = std::min(z0 + chunkQuads, n - 1);
    uint32_t const width = x1 - x0 + 1;
    gfx::MeshData mesh;

    glm::vec3 const lushGrass(0.08f, 0.26f, 0.03f);
    glm::vec3 const brightGrass(0.14f, 0.32f, 0.05f);
    glm::vec3 const dryGrass(0.18f, 0.30f, 0.06f);
    glm::vec3 const dirt(0.22f, 0.20f, 0.11f);

    for (uint32_t z = z0; z <= z1; ++z)
    {
        for (uint32_t x = x0; x <= x1; ++x)
        {
            float const wx = d_origin.x + static_cast<float>(x) * d_settings.spacing;
            float const wz = d_origin.z + static_cast<float>(z) * d_settings.spacing;
            float const h = sample(static_cast<int>(x), static_cast<int>(z));
            glm::vec3 const normal = normalAt(wx, wz);

            // Grass color varies in patches; steep slopes show dirt.
            float const patch = colorNoise.fbm(wx / 40.0f, wz / 40.0f, 3) * 0.5f + 0.5f;
            float const dry =
                std::clamp(colorNoise.fbm(wx / 90.0f + 50.0f, wz / 90.0f, 2) * 1.5f, 0.0f, 1.0f);
            glm::vec3 color =
                glm::mix(lushGrass, brightGrass, std::clamp(patch * 1.4f - 0.2f, 0.0f, 1.0f));
            color = glm::mix(color, dryGrass, dry * 0.6f);
            float const steep = std::clamp((1.0f - normal.y - 0.3f) * 3.0f, 0.0f, 0.7f);
            color = glm::mix(color, dirt, steep);

            mesh.vertices.push_back(
                {glm::vec4(wx, h, wz, 1.0f), glm::vec4(normal, 0.0f), glm::vec4(color, 1.0f)});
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
