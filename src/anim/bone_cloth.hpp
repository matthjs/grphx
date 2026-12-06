#pragma once

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"
#include "anim/bone_cloth_rig.hpp"

#include <glm/glm.hpp>

#include <cstddef>
#include <span>
#include <vector>

namespace grphx
{

// Diagnostics: how many cloth points are inside the body colliders and the deepest one, metres.
struct ClothPenetration
{
    size_t points = 0;
    float  deepest = 0.0f;
};

// One character's garment cloth (see BoneClothRig): simulated with XPBD in small substeps
// (Macklin et al. 2016, 2019) in the world, then each garment bone is turned so it points at the
// next point and keeps its twist towards the neighbouring strand. The mesh is skinned to those
// bones with its own weights.
class BoneCloth
{
    std::vector<glm::vec3> d_world; // the points, in the world
    std::vector<glm::vec3> d_velocity;
    // Last step's animated points and body capsules: substeps move between those and this
    // frame's. Empty until the first step, and after a reset.
    std::vector<glm::vec3> d_goal;
    std::vector<Capsule>   d_capsules;

    public:
        void reset();
        // Simulates the garment for `pose` (animated, after the spring bones) and turns its bones
        // in `pose`. `toWorld` places the skeleton in the world (the character's model matrix;
        // the checks pass the root fix). With `dt` zero, the points take the animated shape,
        // pushed out of the body and the ground (a static fit).
        void update(Pose &pose, SkinnedModel const &model, glm::mat4 const &toWorld, float dt);
        // Starts over in `pose` held still for `seconds`: the garment hangs at rest there (a cut).
        void settle(
            Pose const &pose, SkinnedModel const &model, glm::mat4 const &toWorld, float seconds);
        // The points inside the body's colliders, after the last update (for the checks).
        ClothPenetration penetration(SkinnedModel const &model) const;
        std::span<glm::vec3 const> points() const { return d_world; }

    private:
        void fit(BoneClothRig const &rig, glm::vec3 const &up, float ground);
        void simulate(
            BoneClothRig const &rig,
            std::span<glm::vec3 const> goal,
            std::span<Capsule const> capsules,
            glm::vec3 const &up,
            float ground,
            float dt);
        void turnBones(
            Pose &pose,
            SkinnedModel const &model,
            glm::mat4 const &toWorld,
            std::span<glm::mat4 const> animated,
            std::span<glm::vec3 const> goal) const;
};

} // namespace grphx
