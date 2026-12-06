#pragma once

#include "anim/animation.hpp"

#include <glm/glm.hpp>

#include <vector>

namespace grphx
{

struct SecondaryMotionStrength
{
    float upperBody = 1.0f;
    float lowerBody = 1.0f;
    float hair = 1.0f;
    float other = 1.0f;
    bool  stylizedTissue = false; // softer, bouncier and less damped than realistic
};

// Soft tissue as a point mass on a damped spring, offset from where the body carries it.
struct TissueMass
{
    glm::vec3 offset{0.0f};
    glm::vec3 velocity{0.0f};
    glm::vec3 anchor{0.0f};     // rest position of the mass at the last step
    glm::vec3 anchorStep{0.0f}; // and how far it moved in that step
    bool      valid = false;
};

// Measures how far each spring joint keeps from its colliders in the rest pose (see
// SpringChain::restClearance). Call once the colliders are final.
void measureRestClearance(SkinnedModel &model);

// Per-character state for the authored VRM hair and garment springs.
class SpringBones
{
    struct Tail
    {
        glm::vec3 previous{0.0f};
        glm::vec3 current{0.0f};
        bool      valid = false;
    };

    std::vector<Tail>       d_tails;
    std::vector<TissueMass> d_masses; // per spring chain; used by soft tissue
    float                   d_remainder = 0.0f;
    Pose                    d_lastPose;
    glm::mat4               d_lastWorld{1.0f};
    glm::vec3               d_lastOrigin{0.0f};
    glm::vec3               d_airVelocity{0.0f};
    std::vector<glm::quat>  d_previousDelta;
    std::vector<glm::quat>  d_currentDelta;
    GarmentMotion           d_garments = GarmentMotion::Springs;

    public:
        void reset();
        void update(
            Pose &pose,
            SkinnedModel const &model,
            glm::mat4 const &toWorld,
            float dt,
            SecondaryMotionStrength const &strength = {},
            GarmentMotion garments = GarmentMotion::Springs);

    private:
        bool drives(SkinnedModel const &model, size_t chain) const;
        void simulate(
            Pose const &base,
            SkinnedModel const &model,
            glm::mat4 const &toWorld,
            SecondaryMotionStrength const &strength);
};

} // namespace grphx
