#pragma once

#include "anim/animation.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <array>
#include <optional>
#include <string_view>
#include <vector>

namespace grphx
{

// Contact IK shared by emotes (hands on the body, limbs on the ground) and traversal (hands on a
// ledge): two-bone reaches, and limbs rested on the ground by their skin.

// The nodes of a humanoid arm or leg (upper, lower, end), or -1s. `limb` names its end or the
// segment that rests on something: leftHand, leftForearm, leftFoot, leftShin (and right...).
std::array<int, 3> limbChain(SkinnedModel const &model, std::string_view limb);

// A node's rotation in the skeleton's space (its transform without scale).
glm::quat rotationOf(glm::mat4 const &transform);
// The shortest rotation turning direction `from` into direction `to`.
glm::quat arc(glm::vec3 from, glm::vec3 to);
// Turns `node` by `turn` (a rotation in the skeleton's space), blended by `weight`.
void turnNode(
    Pose &pose, std::vector<glm::mat4> const &nodes, int node, glm::quat turn, float weight);

// Bends limb `chain` so its end reaches `goal` (in the skeleton's space). It bends towards `pole`
// if given, otherwise in the plane it bends in now. Out of reach, it points straight at the goal.
// With `softness` (a share of the limb's length), the last of the reach is approached gradually
// (soft IK), so a goal moving out of reach doesn't snap the middle joint straight.
void reachLimb(
    Pose &pose,
    SkinnedModel const &model,
    std::array<int, 3> const &chain,
    glm::vec3 goal,
    std::optional<glm::vec3> pole,
    float weight,
    float softness = 0.0f);

// The surface around each bone of a character at rest (its skin and the clothing close over it),
// carried rigidly by the bone. A limb touches the ground where this is lowest, whatever its
// thickness and wherever the rig puts the joint inside it (near the front of the knee, say).
class LimbSurface
{
    // A surface point, skinned by the bones that move it: fingers and toes turn on their own,
    // so their vertices don't ride rigidly on the hand or foot.
    struct Point
    {
        glm::vec3                position{0.0f}; // at rest, in model space
        std::array<glm::vec3, 4> local{};        // in each influencing bone's frame
        std::array<uint32_t, 4>  nodes{};        // the node each influence moves with
        glm::vec4                weights{0.0f};
    };

    std::vector<std::vector<Point>> d_points; // per node

    public:
        LimbSurface() = default;
        explicit LimbSurface(SkinnedModel const &model);

        // How far the surface around `node` reaches from its joint in `direction` (in the space
        // of `nodes`); 0 when no surface is there.
        float extent(
            SkinnedModel const &model,
            std::vector<glm::mat4> const &nodes,
            int node,
            glm::vec3 direction) const;

        // The lowest point (metres, after the root fix) of `node`'s surface between `from` and
        // `to` along the bone towards node `end` (0 at the node, 1 at `end`); nothing if no
        // surface is there.
        std::optional<glm::vec3> lowestPoint(
            SkinnedModel const &model,
            std::vector<glm::mat4> const &nodes,
            int node,
            int end,
            float from,
            float to) const;

    private:
        // At most kPointsPerBone of `points`, for speed (see the definition).
        static std::vector<Point> keepExtremes(std::vector<Point> points);
        // A point in the skeleton's space, skinned by the nodes' current transforms.
        static glm::vec3 posed(Point const &point, std::vector<glm::mat4> const &nodes);
};

// Rests limb `chain` (an arm on its forearm, a leg on its shin) on the ground at height `ground`
// (metres, after the root fix): the middle joint goes down or up until the skin around it
// touches, then the lower segment until the skin by its end does, each keeping its heading. The
// end (hand, foot) then turns about its joint until it touches too, towards `tip` (a finger, the
// toes; -1 to leave it).
void restOnGround(
    Pose &pose,
    SkinnedModel const &model,
    LimbSurface const &surface,
    std::array<int, 3> const &chain,
    int tip,
    float ground,
    float weight);

// How far the skin around the knee (or elbow) of `chain` is above the ground at height `ground`,
// in metres; nothing without surface there.
std::optional<float> jointGap(
    SkinnedModel const &model,
    LimbSurface const &surface,
    std::vector<glm::mat4> const &nodes,
    std::array<int, 3> const &chain,
    float ground);

// Turns a hand or foot (`node`) about its joint until its skin out to `tip` (fingers, toes)
// no longer goes below `ground`; one that is above it is left alone.
void turnToGround(
    Pose &pose,
    SkinnedModel const &model,
    LimbSurface const &surface,
    int node,
    int tip,
    float ground);

// Moves the hips down by `drop` metres (up below 0), keeping everything else's pose.
void lowerHips(Pose &pose, SkinnedModel const &model, float drop);
// Moves the hips by `offset` metres (after the root fix), keeping everything else's pose.
void moveHips(Pose &pose, SkinnedModel const &model, glm::vec3 const &offset);

} // namespace grphx
