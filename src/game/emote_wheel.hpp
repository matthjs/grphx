#pragma once

#include "game/emotes.hpp"

#include <glm/glm.hpp>

#include <optional>
#include <vector>

namespace grphx
{

// The emote wheel: held open with a key, mouse movement points at an emote and releasing the key
// plays it. Slot n holds the emotes passed to setEmotes, starting at the top and going clockwise.
class EmoteWheel
{
    bool               d_open = false;
    glm::vec2          d_aim{0.0f}; // mouse movement since opening, at most kAimReach long
    std::vector<Emote> d_emotes;

    public:
        void setEmotes(std::vector<Emote> emotes) { d_emotes = std::move(emotes); }
        void open();
        // Closes the wheel and returns the emote pointed at, if any.
        std::optional<size_t> close();
        void cancel();
        bool isOpen() const { return d_open; }
        // Mouse movement while open points at a slot instead of turning the camera.
        void aim(float dx, float dy);
        std::optional<size_t> selected() const;
        size_t size() const { return d_emotes.size(); }
        // The emote at slot n (the slots come from setEmotes, filtered by the caller).
        Emote const &emote(size_t slot) const { return d_emotes.at(slot); }
        // Draws the wheel with ImGui when open. `scale`: the display's content scale.
        void draw(float scale) const;
};

} // namespace grphx
