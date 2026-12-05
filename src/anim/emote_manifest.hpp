#pragma once

#include <array>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace grphx
{

// A group of mannequin bones an emote layer applies to.
enum class BodyPart
{
    FullBody,
    UpperBody, // chest, head, shoulders and arms
    LowerBody, // hips (including their height) and legs
    Arms,
    LeftArm,
    RightArm,
    Head,
};

// Another clip blended over part of the emote's body: legs from one clip, arms from another, or
// a small motion added on top.
struct EmoteLayer
{
    std::string file;             // in assets/motion/
    std::string clip;             // the source clip in that file
    BodyPart    part = BodyPart::UpperBody;
    bool        additive = false; // adds its motion relative to its first frame, else replaces
    float       weight = 1.0f;
    float       start = 0.0f;     // fraction of the source clip where the layer starts
    float       span = 1.0f;      // fraction of the source clip the layer covers
};

// A hand or foot that touches something during part of an emote: the body, the other hand or the
// ground. The emote is made on the mannequin; on a character with another build the game bends
// the limb so the touch lands on that character's body (see emote_fit.hpp).
struct EmoteContact
{
    std::string limb;        // leftHand, rightHand, leftFoot, rightFoot
    std::string on;          // ground, otherHand, or a body part (see kContactTargets)
    float       from = 0.0f; // fraction of the emote where the touch starts
    float       to = 1.0f;   // ... and ends
};

// What a contact may touch besides the ground and the other hand: humanoid bones, each standing
// for the body part from it to the next bone.
inline constexpr std::array<std::string_view, 11> kContactTargets{
    "hips",
    "spine",
    "head",
    "leftUpperLeg",
    "rightUpperLeg",
    "leftLowerLeg",
    "rightLowerLeg",
    "leftUpperArm",
    "rightUpperArm",
    "leftLowerArm",
    "rightLowerArm",
};

// One emote, as an emote manifest (assets/motion/emotes.json) describes it: where its motion
// comes from, how it is baked onto the mannequin, and how it plays.
struct Emote
{
    std::string               name;           // shown in the wheel; also the baked clip's name
    std::string               file;           // in assets/motion/; empty for a built-in clip
    std::string               clip;           // the source clip, or the built-in clip's name
    float                     start = 0.0f;   // fraction of the source clip where the emote starts
    float                     span = 1.0f;    // fraction of the source clip it covers
    bool                      loop = true;    // false: plays once, then ends (or holds, or chains)
    bool                      hold = false;   // a one-shot emote keeps its last pose until moving
    std::string               then;           // a one-shot emote continues with this emote
    bool                      hidden = false; // not in the wheel (only reached through `then`)
    bool                      reverse = false;
    bool                      mirror = false; // swaps left and right
    float                     rate = 1.0f;    // playback speed
    float                     stance = 1.0f;  // scales how far apart the feet stand
    bool                      talks = false;  // the mouth moves as if speaking
    bool                      glides = false; // travels backwards at the clip's speed
    std::vector<EmoteLayer>   layers;
    std::vector<EmoteContact> contacts;
};

// How one character plays an emote differently, from its model's override file: for a build the
// emote doesn't suit (wide hips, a big skirt) when contacts alone don't fix it.
struct EmoteTweak
{
    float armSpread = 0.0f; // degrees the upper arms turn away from the body (< 0: towards)
    float legSpread = 0.0f; // degrees the upper legs turn apart (< 0: together)
    bool  contacts = true;  // false: the emote's contacts are not applied
};

// The emotes of a manifest, and why the others were left out.
struct EmoteManifest
{
    std::vector<Emote>       emotes;
    std::vector<std::string> errors; // one per emote left out
};

// Reads an emote manifest. An emote with an unknown key or a bad value is left out with an error,
// so typos do not go unnoticed; the error is the file's when it cannot be read at all.
std::expected<EmoteManifest, std::string> loadEmoteManifest(std::filesystem::path const &path);

} // namespace grphx
