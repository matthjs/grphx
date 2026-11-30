#pragma once

#include "gfx/mesh.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

namespace grphx {

struct TerrainSettings {
    uint32_t samples = 256;   // grid resolution per side (power of 2 for the physics heightfield)
    float spacing = 2.0f;     // metres between samples
    float hillHeight = 26.0f; // amplitude of the rolling hills
    float hillScale = 170.0f; // metres per noise period: larger = broader hills
    float rimHeight = 45.0f;  // hills rising at the world edge
    uint32_t seed = 1337;
};

// Heightmap terrain centred on the origin. The same height samples feed the mesh and the physics heightfield.
class Terrain {
public:
    explicit Terrain(const TerrainSettings& settings);

    float heightAt(float x, float z) const; // bilinear, world space
    glm::vec3 normalAt(float x, float z) const;
    gfx::MeshData buildMesh() const;

    const std::vector<float>& heights() const { return heights_; }
    uint32_t samples() const { return settings_.samples; }
    float spacing() const { return settings_.spacing; }
    glm::vec3 origin() const { return origin_; } // world position of sample (0, 0)
    float halfSize() const { return 0.5f * static_cast<float>(settings_.samples - 1) * settings_.spacing; }

private:
    float sample(int x, int z) const;

    TerrainSettings settings_;
    glm::vec3 origin_{};
    std::vector<float> heights_;
};

} // namespace grphx
