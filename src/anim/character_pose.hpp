#pragma once

#include "anim/animation.hpp"

namespace grphx
{

class EmoteFit;
class Retarget;
struct Emote;

// An emote being played: which, how far through it (0 to 1), and how strongly it shows.
struct EmotePlay
{
    Emote const *emote = nullptr;
    float        fraction = 0.0f;
    float        weight = 0.0f;
    bool         bodyReach = true; // see EmoteFit::apply
};

// The pose a character shows for a pose of the mannequin: retargeted to its proportions, then
// fitted to its build for the emote playing (its tweaks and contacts). The game and the checks
// pose characters with it, so the checks see what the game shows. `outfitClearance` pushes the
// arms off the outfit before the emote's contacts are fitted, so a hand resting on something
// stays put. Without a fit (the mannequin) the pose is only retargeted.
Pose poseCharacter(
    SkinnedModel const &mannequin,
    SkinnedModel const &model,
    Retarget const &retarget,
    EmoteFit const *fit,
    Pose const &source,
    EmotePlay const &play,
    float gazeYaw = 0.0f,
    float outfitClearance = 0.0f);

} // namespace grphx
