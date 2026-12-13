#pragma once

#include "gfx/mesh.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

namespace grphx
{

class PerlinNoise;

struct TerrainSettings
{
    uint32_t  samples = 256; // grid resolution per side (power of 2 for the physics heightfield)
    float     spacing = 2.0f; // metres between samples
    float     hillHeight = 18.0f; // amplitude of the rolling hills
    float     hillScale = 260.0f; // metres per noise period: larger = broader hills
    float     rimHeight = 32.0f; // hills rising at the world edge
    float     rimRidges = 0.0f; // 0: a smooth bowl; 1: craggy mountains along the rim
    float     teaHillHeight = 16.0f; // the hill in the middle, with the tea table on top
    float     teaHillRadius = 40.0f; // how far its slopes reach
    float     teaHillPlateau = 7.0f; // radius of its flat top
    glm::vec3 center{0.0f}; // world position of the middle (and of height 0)
    glm::vec2 lakeCenter{-30.0f, 85.0f}; // from the middle: north of the tea hill (x, z)
    float     lakeRadius = 24.0f; // average; the shore wanders in and out around it
    float     lakeDepth = 3.0f; // metres below the surface in the middle
    uint32_t  seed = 1337;
};

// Heightmap terrain around `TerrainSettings::center`, with a lake carved into it. The same height
// samples feed the mesh and the physics heightfield.
class Terrain
{
    TerrainSettings    d_settings;
    glm::vec3          d_origin{};
    std::vector<float> d_heights;
    float              d_waterLevel = 0.0f;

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
        float waterLevel() const { return d_waterLevel; } // height of the lake's still surface
        glm::vec2 lakeCenter() const;                     // world x, z
        // Half the side of a square around the lake centre that holds all of its water.
        float lakeHalfSize() const { return d_settings.lakeRadius * 1.3f; }

    private:
        float sample(int x, int z) const;
        void carveLake(PerlinNoise const &noise);
        float shoreRadius(PerlinNoise const &noise, glm::vec2 offset) const;
};

} // namespace grphx
