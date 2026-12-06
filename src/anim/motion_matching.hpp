#pragma once

#include "anim/animation.hpp"
#include "anim/inertializer.hpp"

#include <array>
#include <vector>

namespace grphx
{

// Motion matching over the gait cycles (and standing): every tenth of a second it searches all
// their frames for the one whose feet and desired path best continue the current motion, and
// switches to it with a short transition. Velocities are in world units per second:
// x to the character's left, y forward.
class MotionMatching
{
    using Feet = std::array<glm::vec3, 2>;

    // One frame's features: feet positions and velocities, and the velocity the path asks for
    // now, in a quarter second and in half a second (the trajectory).
    static constexpr size_t kFeatures = 2 * 3 + 2 * 3 + 3 * 2;
    using Features = std::array<float, kFeatures>;

    struct Frame
    {
        int       clip;
        float     time;
        glm::vec2 travel; // velocity at which the clip's feet keep their grip
        Features  features;
    };

    std::array<size_t, 2>  d_ankles{};
    std::vector<Frame>     d_frames;
    Features               d_scale{}; // per feature: 1 / (spread over the frames x its weight)
    std::vector<glm::mat4> d_transforms;
    Feet                   d_previousFeet{};
    Inertializer           d_inertializer;
    Pose                   d_outgoing;
    float                  d_crossfade = 1.0f;
    int                    d_clip = -1;
    float                  d_time = 0.0f;
    float                  d_searchTime = 0.0f;
    float                  d_clipSpeed = 0.0f; // the playing clip's own speed
    bool                   d_history = false;

    public:
        explicit MotionMatching(SkinnedModel const &model);
        void update(
            Pose &gait,
            SkinnedModel const &model,
            Pose const &previous,
            glm::vec2 travel,
            glm::vec2 intent,
            float dt,
            bool active,
            bool inertialized);

    private:
        Feet feet(SkinnedModel const &model, Pose const &pose);
        // Weights each feature by how much it should count, divided by its spread in the data,
        // so feet, speeds and the path compare on the same footing whatever the build.
        void normalize();
        static Features features(
            Feet const &feet, Feet const &velocity, glm::vec2 now, glm::vec2 soon, glm::vec2 later);
};

} // namespace grphx
