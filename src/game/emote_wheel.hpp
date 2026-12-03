#pragma once

#include <glm/glm.hpp>

#include <optional>

namespace grphx
{

// The emote wheel: held open with a key, mouse movement points at an emote and releasing the key
// plays it. Slot n holds kEmotes[n], starting at the top and going clockwise.
class EmoteWheel
{
    bool      d_open = false;
    glm::vec2 d_aim{0.0f}; // mouse movement since opening, at most kAimReach long

    public:
        void open();
        // Closes the wheel and returns the emote pointed at, if any.
        std::optional<size_t> close();
        void cancel();
        bool isOpen() const { return d_open; }
        // Mouse movement while open points at a slot instead of turning the camera.
        void aim(float dx, float dy);
        std::optional<size_t> selected() const;
        // Draws the wheel with ImGui when open. `scale`: the display's content scale.
        void draw(float scale) const;
};

} // namespace grphx
