#pragma once

#include "anim/body_colliders.hpp"
#include "anim/vrm.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace grphx
{

struct SkinnedModel;

// A distance constraint between two cloth particles.
struct ClothLink
{
    uint32_t a = 0;
    uint32_t b = 0;
    float    rest = 0.0f; // bind-pose distance, in mesh units
};

// One render vertex keeps its authored skin and follows a particle.
struct ClothBinding
{
    glm::uvec4 joints;
    glm::vec4  weights;
    uint32_t   particle = 0;
};

// An outer particle that hangs close outside an under-layer triangle keeps its rest offset, so
// the coat cannot cut through the dress. The under-layer itself is not simulated.
struct LayerContact
{
    uint32_t   particle = 0;
    glm::uvec3 triangle{0};
    glm::vec3  barycentric{1.0f, 0.0f, 0.0f};
    float      offset = 0.0f; // mesh units along the layer's outward normal
};

// A garment mesh simulated as cloth, built once per model from welded garment vertices.
struct ClothMesh
{
    std::vector<glm::vec3> bindPositions; // mesh space
    std::vector<glm::vec3> bindNormals;
    // One-ring particle neighbours: self-collision skips triangles touching the particle.
    std::vector<std::vector<uint32_t>> neighbours;
    // the garment's own skinning: where the animation puts it
    std::vector<glm::uvec4> joints;
    std::vector<glm::vec4>  weights;
    // from the animated position, mesh units; 0 = pinned
    std::vector<float>        maxDistance;
    std::vector<LayerContact> layerContacts;
    std::vector<glm::uvec3>   triangles;
    std::vector<ClothLink>    edges; // keep the fabric from stretching
    // across neighbouring triangles: keep folds soft but present
    std::vector<ClothLink>      bends;
    std::vector<ClothLink>      tethers; // to the nearest waistband point: the hem cannot sag away
    std::vector<SpringCollider> colliders;
    std::vector<ClothBinding>   bindings;
    // Per particle and collider: how close the rest pose already sits (a waistband inside the
    // hip collider). The cloth may keep that overlap; it is only pushed beyond it.
    std::vector<float> restGaps;
    uint32_t           paletteBase = 0; // first render binding

    bool empty() const { return bindings.empty(); }
};

// Bind the garment after its skin weights and morph shapes are built, before mesh upload.
void buildMeshCloth(SkinnedModel &model);

// Per-character cloth state: XPBD with small substeps, after Macklin et al., "Small Steps in
// Physics Simulation" (2019). Stretch is stiff; bending is compliant; long-range tethers and a
// maximum distance from the animated garment keep it on the body, and the leg and hip colliders
// push it clear.
class ClothSimulation
{
    std::vector<glm::vec3> d_positions; // world space
    std::vector<glm::vec3> d_velocities;
    std::vector<glm::vec3> d_targets;   // animated target positions this frame
    std::vector<glm::vec3> d_targetNormals;
    std::vector<glm::vec3> d_lastTargets;
    std::vector<glm::vec3> d_lastTargetNormals;
    std::vector<glm::mat4> d_skins;     // each particle's animated skinning, in model space
    std::vector<Capsule>   d_previousColliders;
    std::vector<Capsule>   d_colliders;
    std::vector<Capsule>   d_swept;
    std::vector<glm::vec4> d_bounds;
    std::vector<float>     d_inverseMass;
    std::vector<glm::vec3> d_start;
    std::vector<glm::vec3> d_contacts;  // the normal of each particle's body push this substep

    public:
        void reset();
        // Advances the cloth by dt and writes its palette entries. `palette` holds the animated
        // skinning matrices; `blend` fades the simulated result into the animated garment.
        void update(
            std::vector<glm::mat4> &palette,
            SkinnedModel const &model,
            std::span<glm::mat4 const> nodes,
            glm::mat4 const &toWorld,
            float dt,
            float blend,
            float settleSeconds = 0.0f);

    private:
        void solve(
            SkinnedModel const &model,
            std::span<glm::mat4 const> nodes,
            glm::mat4 const &toWorld,
            float dt);
};

} // namespace grphx
