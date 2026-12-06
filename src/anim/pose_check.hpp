#pragma once

#include "anim/vrm.hpp"

#include <filesystem>
#include <optional>
#include <string>

namespace grphx
{

struct PoseCheckOptions
{
    GarmentMotion                        garments = GarmentMotion::Springs;
    std::string                          emote;     // the start of its name
    std::string                          character; // the start of a model file's name
    std::optional<float>                 time;      // seconds into the emote; default its middle
    std::optional<std::filesystem::path> save;      // where to write the measurements (JSON)
    std::optional<std::filesystem::path> compare;   // measurements saved before, to compare with
};

// Poses a character as the game does at one moment of an emote, hair and cloth settled, and
// measures it: where the legs and arms are, how high each body part's skin is over the ground,
// skin of one limb inside another, and clothing inside the skin, on the ground or far from the
// body. Saves the numbers, or compares them with ones saved before, so a change to a pose, a
// contact or the cloth shows what it did. Returns the number of problems, or -1 if nothing
// matched.
int checkPose(PoseCheckOptions const &options);

} // namespace grphx
