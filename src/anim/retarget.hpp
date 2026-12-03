#pragma once

#include "anim/animation.hpp"

#include <glm/gtc/quaternion.hpp>

#include <array>
#include <expected>
#include <string>
#include <vector>

namespace grphx
{

// Plays poses made for one humanoid skeleton (the source, e.g. the mannequin) on another (the
// target, e.g. a VRM character). Each humanoid bone takes over the source bone's rotation relative
// to its rest pose, measured in model space, so the skeletons may differ in proportions, rest pose
// (A-pose, T-pose), bone orientation and facing direction. The target's rest pose is first bent
// into the source's (T-pose arms are lowered), so both start from the same stance.
class Retarget
{
    struct Link
    {
        int source = 0; // node in the source model
        int target = 0; // node in the target model
        // The target's rest rotation (source space), aligned to the source bone.
        glm::quat restOffset{};
    };

    struct FingerRest
    {
        size_t    node;
        glm::quat rotation;
    };

    std::vector<FingerRest> d_fingers;

    struct Arm
    {
        int upper;
        int lower;
        int hand;
    };

    std::vector<Link>      d_links;
    std::vector<int>       d_linkOfTarget;       // target node -> index in d_links, -1 if unmapped
    std::vector<glm::quat> d_sourceRest;         // source rest rotations, model space, per node
    glm::quat              d_facing{};           // target model space -> source model space
    int                    d_sourceHips = -1;
    int                    d_targetHips = -1;
    float                  d_hipsScale = 1.0f;   // target hips height / source hips height
    glm::mat3              d_toHipsParent{1.0f}; // source-space offset -> target hips' parent
    glm::mat4              d_inverseHipsRest{1.0f};
    glm::vec3              d_outfitCenter{0.0f};
    struct SurfaceSample
    {
        glm::vec4  position;
        glm::uvec4 joints;
        glm::vec4  weights;
    };
    std::vector<SurfaceSample> d_outfitSamples;
    float                      d_clearanceMargin = 0.0f;
    std::array<Arm, 2>         d_arms{};
    std::array<int, 2>         d_eyes{-1, -1};

    public:
        // Fails when either model lacks the humanoid bones needed (hips, spine, limbs, head).
        static std::expected<Retarget, std::string>
        create(SkinnedModel const &source, SkinnedModel const &target);

        // The target's pose matching `sourcePose`.
        Pose apply(
            SkinnedModel const &source,
            SkinnedModel const &target,
            Pose const &sourcePose,
            float outfitClearance,
            float gazeYaw) const;

        void clearOutfit(Pose &pose, SkinnedModel const &target, float weight) const;

    private:
        void configureClearance(SkinnedModel const &target);
};

} // namespace grphx
