#include "anim/secondary_animation.hpp"

#include <cmath>

namespace grphx
{

void SecondaryAnimation::reset()
{
    d_springs.reset();
}

void SecondaryAnimation::advance(
    Pose &pose,
    SkinnedModel const &model,
    glm::mat4 const &toWorld,
    float dt,
    GarmentMotion,
    SecondaryMotionStrength const &strength,
    float settleSeconds)
{
    // Settling holds the pose still while the springs come to rest; the cloth methods that
    // used to hook in here were removed, so the garment modes all use the springs.
    if (settleSeconds > 0.0f)
    {
        Pose const held = pose;
        d_springs.reset();
        constexpr float kStep = 1.0f / 60.0f;
        auto const steps = static_cast<size_t>(std::ceil(settleSeconds / kStep));
        for (size_t step = 0; step < steps; ++step)
        {
            pose = held;
            d_springs.update(pose, model, toWorld, kStep, strength);
        }
    }
    else
        d_springs.update(pose, model, toWorld, dt, strength);
}

void SecondaryAnimation::skin(
    std::vector<glm::mat4> &palette,
    SkinnedModel const &model,
    Pose const &pose,
    glm::mat4 const &,
    float,
    GarmentMotion,
    float,
    float)
{
    computeNodeTransforms(model, pose, d_nodes);
    paletteFromNodes(palette, model, d_nodes);
}

} // namespace grphx
