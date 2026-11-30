#pragma once

#include "anim/animation.hpp"

namespace grphx
{

// An abstract humanoid figure made of smooth capsules, with procedurally generated "Idle",
// "Walking", "Running" and "Jump" clips. Faces +Z, feet on y = 0.
SkinnedModel buildMannequin(float height);

} // namespace grphx
