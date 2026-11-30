#pragma once

#include "gfx/mesh.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

namespace grphx
{

struct TerrainSettings
{
    uint32_t samples = 256; // grid resolution per side (power of 2 for the physics heightfield)
    float    spacing = 2.0f; // metres between samples
    float    hillHeight = 18.0f; // amplitude of the rolling hills
    float    hillScale = 260.0f; // metres per noise period: larger = broader hills
    float    rimHeight = 32.0f; // hills rising at the world edge
    float    teaHillHeight = 16.0f; // the hill in the middle, with the tea table on top
    float    teaHillRadius = 40.0f; // how far its slopes reach
    float    teaHillPlateau = 7.0f; // radius of its flat top
    uint32_t seed = 1337;
};

// Heightmap terrain centred on the origin. The same height samples feed the mesh and the physics
// heightfield.
class Terrain
{
    TerrainSettings    d_settings;
    glm::vec3          d_origin{};
    std::vector<float> d_heights;

    public:
        explicit Terrain(TerrainSettings const &settings);

        float heightAt(float x, float z) const; // bilinear, world space
        glm::vec3 normalAt(float x, float z) const;
        // One square chunk of the terrain mesh; chunks are `chunkQuads` quads per side, so the
        // renderer can skip the ones out of view.
        gfx::MeshData buildChunk(uint32_t chunkX, uint32_t chunkZ, uint32_t chunkQuads) const;

        std::vector<float> const &heights() const { return d_heights; }
        uint32_t samples() const { return d_settings.samples; }
        float spacing() const { return d_settings.spacing; }
        glm::vec3 origin() const { return d_origin; } // world position of sample (0, 0)
        float halfSize() const;

    private:
        float sample(int x, int z) const;
};

} // namespace grphx
