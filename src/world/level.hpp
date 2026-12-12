#pragma once

#include <array>
#include <cstddef>

namespace grphx
{

// The environments the player can be in. All of them exist at once, far apart in one physics
// world; only the current one is drawn.
enum class Level
{
    Meadow,
    Parkour,
    Cloudbreak,
};

struct LevelInfo
{
    Level       level;
    char const *name;
    char const *description;
};

inline constexpr std::array<LevelInfo, 3> kLevels{{
    {Level::Meadow, "Meadow", "Rolling hills, a lake and a tea table"},
    {Level::Parkour, "Parkour arena", "A course of blocks that tests every move"},
    {Level::Cloudbreak, "Cloudbreak", "From a lakeshore to a neon summit as the sun sets"},
}};

inline LevelInfo const &levelInfo(Level level)
{
    return kLevels[static_cast<size_t>(level)];
}

} // namespace grphx
