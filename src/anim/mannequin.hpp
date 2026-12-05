#pragma once

#include "anim/animation.hpp"
#include "anim/emote_manifest.hpp"

#include <vector>

namespace grphx
{

// The mannequin plus the emotes baked into it, from the emote manifests in assets/motion/ and
// the private (.private., git-ignored) motion files there.
struct Mannequin
{
    SkinnedModel       model;
    std::vector<Emote> emotes; // each plays the mannequin clip named after it
};

// Shared animation source and capsule preview. Faces +Z, feet on y = 0.
Mannequin buildMannequin(float height);

} // namespace grphx
