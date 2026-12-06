#pragma once

#include "anim/animation.hpp"
#include "anim/bone_cloth.hpp"
#include "anim/mesh_cloth.hpp"
#include "anim/spring_bones.hpp"

#include <glm/glm.hpp>

#include <vector>

namespace grphx
{

// Runs the same secondary animation in the game and the CPU checks. Pose simulation can
// advance without skinning when a diagnostic samples the rendered mesh less often.
class SecondaryAnimation
{
    SpringBones            d_springs;
    BoneCloth              d_boneCloth;
    ClothSimulation        d_meshCloth;
    std::vector<glm::mat4> d_nodes;

    public:
        void reset();
        void resetCloth();
        void advance(
            Pose &pose,
            SkinnedModel const &model,
            glm::mat4 const &toWorld,
            float dt,
            GarmentMotion garments,
            SecondaryMotionStrength const &strength = {},
            float settleSeconds = 0.0f);
        void skin(
            std::vector<glm::mat4> &palette,
            SkinnedModel const &model,
            Pose const &pose,
            glm::mat4 const &toWorld,
            float dt,
            GarmentMotion garments,
            float clothBlend = 1.0f,
            float settleSeconds = 0.0f);
        ClothPenetration penetration(SkinnedModel const &model) const;
};

} // namespace grphx
