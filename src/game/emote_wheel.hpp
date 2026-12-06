#pragma once

#include "anim/emote_manifest.hpp"

#include <glm/glm.hpp>

#include <optional>
#include <utility>
#include <vector>

namespace grphx
{

// The emote wheel: held open with a key, mouse movement points at an emote and releasing the key
// plays it. The emotes passed to setEmotes fill the slots from the top, clockwise, eight to a
// page; the scroll wheel turns the pages.
class EmoteWheel
{
    bool               d_open = false;
    glm::vec2          d_aim{0.0f}; // mouse movement since opening, at most kAimReach long
    size_t             d_page = 0;
    std::vector<Emote> d_emotes;

    public:
        void setEmotes(std::vector<Emote> emotes);
        void open();
        // Closes the wheel and returns the emote pointed at, if any.
        std::optional<size_t> close();
        void cancel();
        bool isOpen() const { return d_open; }
        // Mouse movement while open points at a slot instead of turning the camera.
        void aim(float dx, float dy);
        // Shows the next (positive) or previous page, wrapping around.
        void turnPage(int pages);
        // The emote pointed at, as an index for emote().
        std::optional<size_t> selected() const;
        // The emote in slot n (0..7) of the page shown, as an index for emote().
        std::optional<size_t> atSlot(size_t slot) const;
        Emote const &emote(size_t idx) const { return d_emotes.at(idx); }
        // Draws the wheel with ImGui when open. `scale`: the display's content scale.
        void draw(float scale) const;
};

} // namespace grphx
