#pragma once

#include "anim/animation.hpp"
#include "anim/emote_manifest.hpp"
#include "anim/limb_ik.hpp"

#include <glm/glm.hpp>

#include <array>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace grphx
{

// A contact of the emote playing now, with how strongly it holds (it fades in and out).
struct ActiveContact
{
    EmoteContact const *contact = nullptr;
    float               weight = 0.0f;
};

// The contacts of `emote` at `fraction` (0 to 1) of its length, each scaled by `weight`.
std::vector<ActiveContact> activeContacts(Emote const &emote, float fraction, float weight);

// Every node's position in a pose, in metres (after the model's root fix).
std::vector<glm::vec3> jointPositions(SkinnedModel const &model, Pose const &pose);

// Axes at a body part: along it, to the body's left, and to its front. Built the same way on
// every body, so coordinates in it carry over from one body to another.
struct PartFrame
{
    glm::vec3 origin{0.0f};
    glm::vec3 along{0.0f, 1.0f, 0.0f};
    glm::vec3 side{1.0f, 0.0f, 0.0f};
    glm::vec3 front{0.0f, 0.0f, 1.0f};
    float     length = 1.0f;
};

// The shape of a model's body at each contact target (kContactTargets): where the part runs and
// how thick the body is there to the side and to the front, measured in the rest pose.
// Its map and vectors allocate while a model loads; nothing here is on the frame path.
// NOLINTNEXTLINE(bugprone-exception-escape)
class BodyShape
{
    struct Part
    {
        int   node = -1;
        int   end = -1;      // the next bone; -1 for the head, which runs up to the crown
        float length = 0.0f; // the head's
        float side = 0.1f;   // half the thickness, metres
        float front = 0.1f;
    };

    std::map<std::string, Part, std::less<>> d_parts;
    std::array<float, 2>                     d_ankles{}; // rest heights, left and right
    float                                    d_height = 1.0f;

    public:
        BodyShape() = default;
        explicit BodyShape(SkinnedModel const &model);

        float height() const { return d_height; }
        float ankle(size_t side) const { return d_ankles[side]; }
        float radius(std::string_view name) const;
        // The humanoid bones part `name` runs from and to (-1: up to the crown), or -1s.
        std::pair<int, int> bones(std::string_view name) const;

        // Part `name` in a pose with these joint positions; nothing if the model lacks it.
        std::optional<PartFrame> frame(
            SkinnedModel const &model,
            std::vector<glm::vec3> const &joints,
            std::string_view name) const;
        // `point` in the part's coordinates: along it (0 at its bone, 1 at its end), and to the
        // side and front in units of its thickness (1 on the surface).
        glm::vec3 toPart(PartFrame const &frame, std::string_view name, glm::vec3 point) const;
        glm::vec3 fromPart(PartFrame const &frame, std::string_view name, glm::vec3 place) const;
        // How far `point` is outside the part's surface, in metres (below 0: inside).
        float clearance(PartFrame const &frame, std::string_view name, glm::vec3 point) const;

    private:
        Part const *part(std::string_view name) const;
        void measurePart(
            SkinnedModel const &model,
            std::vector<glm::vec3> const &joints,
            std::vector<glm::vec3> const &surface,
            std::vector<int> const &bones,
            std::string_view name);
};

// Fits an emote made on the mannequin to a character of another build. It applies the
// character's tweaks for the emote, then bends hands and feet so that each contact lands where it
// does on the mannequin: at the same place on the touched body part, measured along the part and
// around it, scaled to the character's part. Forearms and shins on the ground rest on their skin
// (see limb_ik.hpp), the hips lowered or raised so the knees reach.
// Built once from the models while a character loads; its containers may allocate there.
// NOLINTNEXTLINE(bugprone-exception-escape)
class EmoteFit
{
    BodyShape   d_source;
    BodyShape   d_target;
    LimbSurface d_surface; // the target's, for limbs resting on the ground

    public:
        EmoteFit() = default;
        EmoteFit(SkinnedModel const &source, SkinnedModel const &target);

        // Changes the target's `pose`, retargeted from `sourcePose`, for `emote` played at
        // `weight` with its `contacts` active now. With `bodyReach` the hips and spine move for
        // contacts a limb cannot reach; without, only the limbs bend to them.
        void apply(
            Pose &pose,
            SkinnedModel const &target,
            SkinnedModel const &source,
            Pose const &sourcePose,
            Emote const &emote,
            std::span<ActiveContact const> contacts,
            float weight,
            bool bodyReach = true) const;

    private:
        void kneel(
            Pose &pose, SkinnedModel const &target, std::span<ActiveContact const> contacts) const;
        // Turns the upper arms away from the head when a deep pose crowds them together;
        // true when it turned one.
        bool separateHeadAndArms(Pose &pose, SkinnedModel const &target, float weight) const;
        // Bends a limb to its contact; returns the goal its hand or foot was sent to (metres after
        // the root fix), or nothing for a limb rested on the ground by its own surface.
        std::optional<glm::vec3> touch(
            Pose &pose,
            SkinnedModel const &target,
            SkinnedModel const &source,
            std::vector<glm::vec3> const &sourceJoints,
            ActiveContact const &active) const;
        // Moves the hips and bends the spine towards the contacts the limbs fell short of,
        // then places the limbs again: the body helps a limb reach (full-body IK).
        void reachWithBody(
            Pose &pose,
            SkinnedModel const &target,
            SkinnedModel const &source,
            std::vector<glm::vec3> const &sourceJoints,
            std::span<ActiveContact const> contacts) const;
        glm::vec3 handsTogether(
            SkinnedModel const &target,
            std::vector<glm::vec3> const &targetJoints,
            SkinnedModel const &source,
            std::vector<glm::vec3> const &sourceJoints,
            bool left) const;
};

} // namespace grphx
