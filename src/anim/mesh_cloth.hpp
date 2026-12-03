#pragma once

#include "anim/body_colliders.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

namespace grphx
{

struct SkinnedModel;
struct NodePose;

// A distance constraint between two cloth particles.
struct ClothLink
{
        uint32_t a = 0;
        uint32_t b = 0;
        float rest = 0.0f; // bind-pose distance, in mesh units
};

// An open garment edge held where it rests on other fabric (a seam, an overlap).
struct ClothAttachment
{
        uint32_t particle = 0;
        glm::uvec3 triangle{0};
        glm::vec3 barycentric{1.0f, 0.0f, 0.0f};
        float rest = 0.0f; // bind-pose distance, in mesh units
};

// A garment mesh simulated as cloth (a skirt), built once per model. Particles are the welded
// garment vertices; each has its own joint palette entry, which the simulation overwrites with a
// matrix that moves the vertex to its simulated position.
struct ClothMesh
{
        std::vector<glm::vec3> bindPositions; // mesh space
        std::vector<glm::vec3> bindNormals;
        std::vector<glm::vec3> vertexNormals; // a render vertex's normal, for orienting faces
        // A linked particle per particle: with the normal it fixes the particle's whole
        // orientation, which carries the vertices bound to it (twist about the normal included).
        std::vector<uint32_t> frameNeighbour;
        std::vector<glm::uvec4> joints; // the garment's own skinning: where the animation puts it
        std::vector<glm::vec4> weights;
        std::vector<float> maxDistance; // from the animated position, mesh units; 0 = pinned
        std::vector<glm::uvec3> triangles;
        std::vector<ClothLink> edges; // keep the fabric from stretching
        // across neighbouring triangles: keep folds soft but present
        std::vector<ClothLink> bends;
        std::vector<ClothLink> tethers; // to the nearest waistband point: the hem cannot sag away
        std::vector<ClothAttachment> attachments; // open edges resting on other fabric
        std::vector<size_t> colliders;            // indices into VrmRig::colliders
        // Per particle and collider: how close the rest pose already sits (a waistband inside the
        // hip collider). The cloth may keep that overlap; elsewhere it is pushed fully clear.
        std::vector<float> restGaps;
        uint32_t paletteBase = 0; // palette entry of particle 0

        bool empty() const { return bindPositions.empty(); }
        // Palette entry of particle 0 for the layers bound under the garment.
        uint32_t layerPaletteBase() const
        {
            return paletteBase + static_cast<uint32_t>(bindPositions.size());
        }
};

// Turns the mesh of every VRM skirt chain into cloth: adds a palette entry per particle and points
// those vertices at it. Call before the mesh is uploaded.
void buildMeshCloth(SkinnedModel &model);

// Per-character cloth state: XPBD with small substeps, after Macklin et al., "Small Steps in
// Physics Simulation" (2019). Stretch is stiff; bending is compliant; long-range tethers and a
// maximum distance from the animated garment keep it on the body, and the leg and hip colliders
// push it clear.
class ClothSimulation
{
        std::vector<glm::vec3> d_positions; // world space
        std::vector<glm::vec3> d_velocities;
        std::vector<glm::vec3> d_targets; // animated positions this frame
        std::vector<glm::vec3> d_targetNormals;
        std::vector<glm::vec3> d_lastTargets;
        std::vector<glm::vec3> d_lastTargetNormals;
        std::vector<glm::vec3> d_animatedNormals; // face normals of the animated garment
        std::vector<glm::mat4> d_skins; // each particle's animated skinning, to world space
        std::vector<glm::vec3> d_normals;
        std::vector<glm::vec3> d_colliderEnds; // each collider's two ends at the last step
        std::vector<glm::mat4> d_nodes;        // scratch for each step, kept to avoid allocating
        std::vector<Capsule> d_colliders;
        std::vector<Capsule> d_swept;
        std::vector<glm::vec4> d_bounds;
        std::vector<uint8_t> d_nearby;
        std::vector<uint32_t> d_firstNearby;
        std::vector<float> d_inverseMass;
        std::vector<glm::vec3> d_start;

    public:
        void reset();
        // Advances the cloth by dt and writes its palette entries. `palette` holds the animated
        // skinning matrices; `freedom` scales how far the cloth may leave the animated garment.
        void update(
            std::vector<glm::mat4> &palette,
            SkinnedModel const &model,
            std::vector<NodePose> const &pose,
            glm::mat4 const &toWorld,
            float dt,
            float freedom);

    private:
        void solve(
            SkinnedModel const &model,
            std::vector<NodePose> const &pose,
            glm::mat4 const &toWorld,
            float dt,
            float freedom);
};

} // namespace grphx
