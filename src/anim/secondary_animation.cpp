#include "anim/secondary_animation.hpp"

#include <cmath>

namespace grphx
{

void SecondaryAnimation::reset()
{
    d_springs.reset();
    resetCloth();
}

void SecondaryAnimation::resetCloth()
{
    d_boneCloth.reset();
    d_meshCloth.reset();
}

void SecondaryAnimation::advance(
    Pose &pose,
    SkinnedModel const &model,
    glm::mat4 const &toWorld,
    float dt,
    GarmentMotion garments,
    SecondaryMotionStrength const &strength,
    float settleSeconds)
{
    if (settleSeconds > 0.0f)
    {
        Pose const held = pose;
        d_springs.reset();
        constexpr float kStep = 1.0f / 60.0f;
        auto const steps = static_cast<size_t>(std::ceil(settleSeconds / kStep));
        for (size_t step = 0; step < steps; ++step)
        {
            pose = held;
            d_springs.update(pose, model, toWorld, kStep, strength, garments);
        }
    }
    else
        d_springs.update(pose, model, toWorld, dt, strength, garments);

    if (garments != GarmentMotion::BoneCloth)
        return;
    if (settleSeconds > 0.0f)
        d_boneCloth.settle(pose, model, toWorld, settleSeconds);
    d_boneCloth.update(pose, model, toWorld, dt);
}

void SecondaryAnimation::skin(
    std::vector<glm::mat4> &palette,
    SkinnedModel const &model,
    Pose const &pose,
    glm::mat4 const &toWorld,
    float dt,
    GarmentMotion garments,
    float clothBlend,
    float settleSeconds)
{
    computeNodeTransforms(model, pose, d_nodes);
    paletteFromNodes(palette, model, d_nodes);
    if (garments != GarmentMotion::MeshCloth or model.meshCloth.empty())
        return;
    if (clothBlend > 0.0f)
        d_meshCloth.update(palette, model, d_nodes, toWorld, dt, clothBlend, settleSeconds);
    else
        d_meshCloth.reset();
}

ClothPenetration SecondaryAnimation::penetration(SkinnedModel const &model) const
{
    return d_boneCloth.penetration(model);
}

} // namespace grphx
