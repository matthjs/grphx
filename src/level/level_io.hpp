#pragma once

#include "level/level_desc.hpp"

#include <expected>
#include <filesystem>
#include <string>

namespace grphx
{

// The version written into level files; older files are migrated when read.
inline constexpr size_t kLevelFormatVersion = 1;

// Reads a level file (assets/levels/<id>/level.json).
std::expected<LevelDesc, std::string> readLevel(std::filesystem::path const &file);
// The level as the text of its file.
std::string writeLevel(LevelDesc const &level);

// Reads the level index (assets/levels/index.json).
std::expected<LevelIndex, std::string> readLevelIndex(std::filesystem::path const &file);
std::string writeLevelIndex(LevelIndex const &index);

// Writes `text` to `file`, creating its folder. False (and logged) when that fails.
bool saveText(std::filesystem::path const &file, std::string const &text);

} // namespace grphx
