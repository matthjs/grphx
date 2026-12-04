#pragma once

#include <filesystem>

namespace grphx::paths
{

// Where the game's own files live. Development builds use the source tree, so shaders
// hot-reload from where they are edited; packaged builds (GRPHX_PORTABLE) look next to the
// executable, or in Contents/Resources inside a macOS app bundle.
std::filesystem::path shaderDirectory();
std::filesystem::path assetDirectory();
// Where derived data (compiled shaders, compressed textures) is kept between runs: the user's
// cache folder. Everything in it can be made again, so deleting it is always safe.
std::filesystem::path cacheDirectory();

} // namespace grphx::paths
