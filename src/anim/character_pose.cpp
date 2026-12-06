#include "anim/character_pose.hpp"

#include "anim/emote_fit.hpp"
#include "anim/retarget.hpp"

#include <vector>

namespace grphx
{

Pose poseCharacter(
    SkinnedModel const &mannequin,
    SkinnedModel const &model,
    Retarget const &retarget,
    EmoteFit const *fit,
    Pose const &source,
    EmotePlay const &play,
    float gazeYaw,
    float outfitClearance)
{
    Pose pose = retarget.apply(mannequin, model, source, outfitClearance, gazeYaw);
    if (not fit or not play.emote or play.weight <= 0.0f)
        return pose;
    std::vector<ActiveContact> const contacts =
        activeContacts(*play.emote, play.fraction, play.weight);
    fit->apply(pose, model, mannequin, source, *play.emote, contacts, play.weight, play.bodyReach);
    return pose;
}

} // namespace grphx
