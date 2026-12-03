#pragma once

#include "world/level.hpp"

#include <optional>

namespace grphx
{

// The level menu (L): lists the environments; picking one travels there. While it is open the
// mouse is free to click an entry, and the number keys pick one too.
class LevelMenu
{
    bool d_open = false;

    public:
        void open() { d_open = true; }
        void close() { d_open = false; }
        bool isOpen() const { return d_open; }
        // Draws the menu (if open) and returns the level clicked this frame, if any.
        std::optional<Level> draw(Level current, float scale) const;
};

} // namespace grphx
