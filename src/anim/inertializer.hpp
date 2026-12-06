#pragma once

#include "anim/animation.hpp"

#include <glm/glm.hpp>

#include <vector>

namespace grphx
{

// Smooths a switch between two animations without blending them: at a transition it records
// how far each node's last shown pose is from the new pose, and how fast it was moving, then
// decays that offset with a critically damped spring. The new animation plays at full weight
// from the first frame, and the switch keeps the old motion's momentum (inertialization).
class Inertializer
{
    struct Offset
    {
        glm::vec3 rotation{0.0f}; // scaled angle-axis, in the node's parent space
        glm::vec3 spin{0.0f};     // its rate of change, radians per second
        glm::vec3 translation{0.0f};
        glm::vec3 velocity{0.0f};
    };

    std::vector<Offset>    d_offsets;
    Pose                   d_last;              // the pose shown last frame
    std::vector<glm::vec3> d_lastSpin;          // and each node's rotation rate then
    std::vector<glm::vec3> d_lastVelocity;      // and translation rate
    Pose                   d_entered;           // the new animation's pose at the transition
    float                  d_halfLife = 0.12f;
    float                  d_remaining = 0.0f;  // seconds the offset still matters
    bool                   d_pending = false;
    bool                   d_measuring = false; // the new animation's rate is still to be taken

    public:
        // The pose next passed to apply() is a new animation: start from the last one shown.
        void transition(float halfLife);
        // Applies the decaying offset to `pose` (the new animation's pose this frame).
        void apply(Pose &pose, float dt);
        void reset();
        // No offset is left to decay.
        bool settled() const { return d_remaining <= 0.0f and not d_pending; }

    private:
        void start(Pose const &pose, float dt);
        // Takes the new animation's rate out of the offset's, one frame after the transition.
        void measure(Pose const &pose, float dt);
        void remember(Pose const &pose, float dt);
};

} // namespace grphx
