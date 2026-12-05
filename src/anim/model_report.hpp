#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace grphx
{

// Prints what a glTF / GLB / VRM model contains: humanoid bones, meshes with their materials
// and blend shapes, textures with their sizes, spring bones and expressions, plus hints
// (oversized textures, missing bones). Names are as the file has them, which is what
// model overrides (see model_overrides.hpp) and the Blender tool refer to. Returns false if
// the file cannot be read.
bool printModelReport(std::filesystem::path const &path);

// The model files a character name refers to: a path, or every model in assets/ and
// assets/private/ whose file name starts with it.
std::vector<std::filesystem::path> findModels(std::string const &name);

} // namespace grphx
