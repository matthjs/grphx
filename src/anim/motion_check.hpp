#pragma once

#include "anim/animation.hpp"
#include "anim/emote_manifest.hpp"

#include <string>
#include <vector>

namespace grphx
{

// What a check of one clip found: a way to judge an animation from numbers, without watching it.
struct MotionReport
{
    std::vector<std::string> problems; // what looks wrong, and when
    std::vector<std::string> notes;    // measurements that help judge the rest
};

// Checks a clip baked onto the mannequin (fitted to its height, so in metres): feet that slide
// or sink, limbs in the ground or through the body, knees that bend backwards, a balance that
// would topple, and bones that snap, including where a loop restarts. `glides`: the emote moves
// the body backwards at the clip's speed, so planted feet move forwards with it.
MotionReport
checkMotion(SkinnedModel const &mannequin, AnimationClip const &clip, bool loops, bool glides);

// Where a clip on the mannequin has a hand touch the body or the other hand, or a foot stay on
// the ground while crouching: the contacts an emote using it could list.
std::vector<EmoteContact> suggestContacts(SkinnedModel const &mannequin, AnimationClip const &clip);

// Checks every emote whose name starts with `name` (all of them for "all"), printing a report
// for each. Returns the number of problems found, or -1 if no emote matched.
int checkEmotes(std::string const &name);

} // namespace grphx
