#pragma once

#include "anim/animation.hpp"
#include "anim/body_colliders.hpp"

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

    // One simulated joint and the chain it belongs to, rebuilt every step.
    struct DrivenJoint
    {
        SpringJoint const *joint = nullptr;
        SpringChain const *chain = nullptr;
        size_t             chainIndex = 0;
        size_t             jointIndex = 0;
        float              lengthFromRoot = 0.0f;
        float              freedom = 0.0f; // share of the tilt the joint hangs by
    };

    // How far the bone a chain hangs from is tipped from upright, and the point it turns about.
    struct Tilt
    {
        glm::quat turn{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 pivot{0.0f};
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
    // Scratch the step reuses, so simulating does not allocate every frame.
    std::vector<glm::mat4>   d_animated;
    std::vector<glm::mat4>   d_world;
    std::vector<DrivenJoint> d_driven;
    std::vector<glm::quat>   d_swings;
    std::vector<Tilt>        d_tilts;
    std::vector<Capsule>     d_colliders;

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
        Tilt tiltOf(
            SkinnedModel const &model,
            std::vector<glm::mat4> const &animated,
            glm::mat4 const &toWorld,
            glm::vec3 up,
            int node) const;
        void simulate(
            Pose const &base,
            SkinnedModel const &model,
            glm::mat4 const &toWorld,
            SecondaryMotionStrength const &strength);
};

} // namespace grphx
