#include "world/terrain.hpp"

#include "world/noise.hpp"

#include <algorithm>

namespace grphx {

Terrain::Terrain(const TerrainSettings& settings) : settings_(settings) {
    const PerlinNoise noise(settings.seed);

    const uint32_t n = settings.samples;
    const float half = halfSize();
    origin_ = {-half, 0.0f, -half};
    heights_.resize(static_cast<size_t>(n) * n);

    for (uint32_t z = 0; z < n; ++z) {
        for (uint32_t x = 0; x < n; ++x) {
            const float wx = origin_.x + static_cast<float>(x) * settings.spacing;
            const float wz = origin_.z + static_cast<float>(z) * settings.spacing;

            // Broad rolling hills plus a little small-scale variation.
            const float hills = noise.fbm(wx / settings.hillScale, wz / settings.hillScale, 4) * settings.hillHeight;
            const float detail = noise.fbm(wx / 23.0f + 100.0f, wz / 23.0f, 2) * 1.2f;

            // Keep the spawn area gentle.
            const float fromCenter = std::sqrt(wx * wx + wz * wz);
            const float spawnFlatten = std::clamp((fromCenter - 10.0f) / 40.0f, 0.25f, 1.0f);

            // Hills rise towards the edge of the world, enclosing the meadow.
            const float edge = std::max(std::abs(wx), std::abs(wz)) / half;
            const float rim = std::pow(std::clamp((edge - 0.72f) / 0.28f, 0.0f, 1.0f), 2.0f) * settings.rimHeight;

            heights_[static_cast<size_t>(z) * n + x] = (hills + detail) * spawnFlatten + rim;
        }
    }
}

float Terrain::sample(int x, int z) const {
    const int n = static_cast<int>(settings_.samples);
    x = std::clamp(x, 0, n - 1);
    z = std::clamp(z, 0, n - 1);
    return heights_[static_cast<size_t>(z) * n + x];
}

float Terrain::heightAt(float x, float z) const {
    const float gx = (x - origin_.x) / settings_.spacing;
    const float gz = (z - origin_.z) / settings_.spacing;
    const int x0 = static_cast<int>(std::floor(gx)), z0 = static_cast<int>(std::floor(gz));
    const float fx = gx - static_cast<float>(x0), fz = gz - static_cast<float>(z0);
    const float h00 = sample(x0, z0), h10 = sample(x0 + 1, z0);
    const float h01 = sample(x0, z0 + 1), h11 = sample(x0 + 1, z0 + 1);
    return glm::mix(glm::mix(h00, h10, fx), glm::mix(h01, h11, fx), fz);
}

glm::vec3 Terrain::normalAt(float x, float z) const {
    const float e = settings_.spacing;
    const float dx = heightAt(x + e, z) - heightAt(x - e, z);
    const float dz = heightAt(x, z + e) - heightAt(x, z - e);
    return glm::normalize(glm::vec3(-dx, 2.0f * e, -dz));
}

gfx::MeshData Terrain::buildMesh() const {
    const PerlinNoise colorNoise(settings_.seed + 7);
    const uint32_t n = settings_.samples;
    gfx::MeshData mesh;
    mesh.vertices.reserve(static_cast<size_t>(n) * n);

    const glm::vec3 lushGrass(0.20f, 0.50f, 0.13f);
    const glm::vec3 brightGrass(0.42f, 0.66f, 0.20f);
    const glm::vec3 dryGrass(0.58f, 0.62f, 0.28f);
    const glm::vec3 dirt(0.42f, 0.34f, 0.24f);

    for (uint32_t z = 0; z < n; ++z) {
        for (uint32_t x = 0; x < n; ++x) {
            const float wx = origin_.x + static_cast<float>(x) * settings_.spacing;
            const float wz = origin_.z + static_cast<float>(z) * settings_.spacing;
            const float h = sample(static_cast<int>(x), static_cast<int>(z));
            const glm::vec3 normal = normalAt(wx, wz);

            // Grass color varies in patches; steep slopes show dirt.
            const float patch = colorNoise.fbm(wx / 40.0f, wz / 40.0f, 3) * 0.5f + 0.5f;
            const float dry = std::clamp(colorNoise.fbm(wx / 90.0f + 50.0f, wz / 90.0f, 2) * 1.5f, 0.0f, 1.0f);
            glm::vec3 color = glm::mix(lushGrass, brightGrass, std::clamp(patch * 1.4f - 0.2f, 0.0f, 1.0f));
            color = glm::mix(color, dryGrass, dry * 0.6f);
            const float steep = std::clamp((1.0f - normal.y - 0.18f) * 4.0f, 0.0f, 1.0f);
            color = glm::mix(color, dirt, steep);

            mesh.vertices.push_back(
                {glm::vec4(wx, h, wz, 1.0f), glm::vec4(normal, 0.0f), glm::vec4(color, 1.0f)});
        }
    }

    mesh.indices.reserve(static_cast<size_t>(n - 1) * (n - 1) * 6);
    for (uint32_t z = 0; z + 1 < n; ++z) {
        for (uint32_t x = 0; x + 1 < n; ++x) {
            const uint32_t i = z * n + x;
            mesh.indices.insert(mesh.indices.end(), {i, i + n, i + 1, i + 1, i + n, i + n + 1});
        }
    }
    return mesh;
}

} // namespace grphx
