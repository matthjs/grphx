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
                // Share of the source bone's rotation this target takes (1 = the whole change).
                // Spreading one source spine over a target's chest chain keeps clothes from
                // shearing at one hinge.
                float weight = 1.0f;
        };

        struct FingerRest
        {
                size_t node;
                glm::quat rotation;
        };

        std::vector<FingerRest> d_fingers;

        struct Arm
        {
                int upper;
                int lower;
                int hand;
        };

        std::vector<Link> d_links;
        std::vector<int> d_linkOfTarget; // target node -> index in d_links, -1 if unmapped
        std::vector<glm::quat>
            d_sourceRest;     // source rotations motion is measured from (model space)
        glm::quat d_facing{}; // target model space -> source model space
        int d_sourceHips = -1;
        int d_targetHips = -1;
        float d_hipsScale = 1.0f;       // target hips height / source hips height
        glm::mat3 d_toHipsParent{1.0f}; // source hips' parent frame -> target hips' parent
        glm::mat4 d_inverseHipsRest{1.0f};
        glm::vec3 d_outfitCenter{0.0f};
        struct SurfaceSample
        {
                glm::vec4 position;
                glm::uvec4 joints;
                glm::vec4 weights;
        };
        std::vector<SurfaceSample> d_outfitSamples;
        float d_clearanceMargin = 0.0f;
        std::array<Arm, 2> d_arms{};
        std::array<int, 2> d_eyes{-1, -1};

        // How far each arm hangs away from the body differs with the body's build: the source's
        // relaxed arms clear its own torso and hips. Each target arm is turned towards or away from
        // the body by the difference. Arms that hang behind the torso are turned forward as well.
        struct ArmHang
        {
                int target = -1; // the target's upper arm
                int sourceUpper = -1;
                int sourceLower = -1;
                int sourceParent = -1; // the torso frame the hang is measured in
                float side = 1.0f;     // +1 for the left arm (+x in source space), -1 for the right
                float correction = 0.0f; // radians away from the body (negative: towards it)
                float forward = 0.0f;    // radians forward, about the torso's sideways axis
        };
        std::array<ArmHang, 2> d_hang{};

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
        void configureArmHang(SkinnedModel const &source, SkinnedModel const &target);
};

} // namespace grphx
