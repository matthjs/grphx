#pragma once

#include "anim/animation.hpp"

#include <array>
#include <vector>

namespace grphx
{

// Searches the shared gait cycles for a pose compatible with the feet and requested travel.
// Velocities are in world units per second: x to the character's left, y forward.
class MotionMatching
{
    using Feet = std::array<glm::vec3, 2>;
    struct Frame
    {
        int       clip;
        float     time;
        glm::vec2 travel; // velocity at which the clip's feet keep their grip
        Feet      feet;
        Feet      velocity;
    };

    std::array<size_t, 2>  d_ankles{};
    std::vector<Frame>     d_frames;
    std::vector<glm::mat4> d_transforms;
    Feet                   d_previousFeet{};
    Pose                   d_outgoing;
    int                    d_clip = -1;
    float                  d_time = 0.0f;
    float                  d_transition = 0.0f;
    float                  d_searchTime = 0.0f;
    float                  d_clipSpeed = 0.0f; // the playing clip's own speed
    float                  d_reference = 1.0f; // the fastest gait's speed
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
            bool active);

    private:
        Feet feet(SkinnedModel const &model, Pose const &pose);
};

} // namespace grphx
