#pragma once

#include "anim/animation.hpp"

#include <array>
#include <vector>

namespace grphx
{

// Searches the shared gait cycles for a pose compatible with the feet and requested travel.
class MotionMatching
{
    using Feet = std::array<glm::vec3, 2>;
    struct Frame
    {
        int       clip;
        float     time;
        glm::vec2 travel; // lateral and forward travel at the clip's nominal gameplay speed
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
