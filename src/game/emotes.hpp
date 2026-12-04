#pragma once

#include <string>
#include <vector>

namespace grphx
{

// An animation the player plays on request from the emote wheel, until they move.
struct Emote
{
    std::string name;           // shown in the wheel
    std::string clip;           // the mannequin clip it plays
    bool        talks = false;  // the mouth moves as if speaking
    bool        glides = false; // travels backwards at the clip's speed
};

// The public emotes, always available.
inline std::vector<Emote> publicEmotes()
{
    return {
        {.name = "Talk", .clip = "Talk", .talks = true},
        {.name = "Moonwalk", .clip = "Moonwalk", .glides = true},
    };
}

} // namespace grphx
