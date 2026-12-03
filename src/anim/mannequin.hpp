#pragma once

#include "anim/animation.hpp"

namespace grphx
{

// Shared animation source and capsule preview. Faces +Z, feet on y = 0.
SkinnedModel buildMannequin(float height);

// Styles the selected gait on the shared rig before it is retargeted to a character.
void applyRelaxedGait(
    Pose &pose, Pose &scratch, Pose const &rest, float time, float gait, float weight);

} // namespace grphx
