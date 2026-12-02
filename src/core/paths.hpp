#pragma once

#include <filesystem>

namespace grphx::paths
{

// Where the game's own files live. Development builds use the source tree, so shaders
// hot-reload from where they are edited; packaged builds (GRPHX_PORTABLE) look next to the
// executable, or in Contents/Resources inside a macOS app bundle.
std::filesystem::path shaderDirectory();
std::filesystem::path assetDirectory();

} // namespace grphx::paths
