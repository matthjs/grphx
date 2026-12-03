#pragma once

#include <array>

namespace grphx
{

// An animation the player plays on request from the emote wheel, until they move.
struct Emote
{
    char const *name;           // shown in the wheel
    char const *clip;           // the mannequin clip it plays
    bool        talks = false;  // the mouth moves as if speaking
    bool        glides = false; // travels backwards at the clip's speed
};

inline constexpr std::array<Emote, 2> kEmotes{{
    {.name = "Talk", .clip = "Talk", .talks = true},
    {.name = "Moonwalk", .clip = "Moonwalk", .glides = true},
}};

} // namespace grphx
