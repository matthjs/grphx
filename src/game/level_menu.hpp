#pragma once

#include "level/level_desc.hpp"

#include <optional>
#include <string>

namespace grphx
{

// The level menu (L): lists the levels of the index; picking one travels there. While it is open
// the mouse is free to click an entry, and the number keys pick one too.
class LevelMenu
{
    bool d_open = false;

    public:
        void open() { d_open = true; }
        void close() { d_open = false; }
        bool isOpen() const { return d_open; }
        // Draws the menu (if open) and returns the id of the level clicked this frame, if any.
        std::optional<std::string>
        draw(LevelIndex const &index, std::string const &current, float scale) const;
};

} // namespace grphx
