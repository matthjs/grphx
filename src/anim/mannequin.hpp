#pragma once

#include "anim/animation.hpp"

#include <string>
#include <vector>

namespace grphx
{

// The mannequin plus the private emotes baked into it. Private animations come from the
// .private. files in assets/motion/ (git-ignored, never published).
struct Mannequin
{
    SkinnedModel             model;
    std::vector<std::string> privateEmotes; // clip names of the private emotes
};

// Shared animation source and capsule preview. Faces +Z, feet on y = 0.
Mannequin buildMannequin(float height);

} // namespace grphx
