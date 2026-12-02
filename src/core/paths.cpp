#include "core/paths.hpp"

#include <SDL3/SDL_filesystem.h>

#include <string>
#include <string_view>

namespace grphx::paths
{

// Build switch: a packaged build has no source tree to point at.
#ifdef GRPHX_PORTABLE

namespace
{

// The executable's directory; for a macOS app bundle, SDL returns Contents/Resources instead.
std::filesystem::path baseDirectory()
{
    char const *base = SDL_GetBasePath();
    if (base == nullptr)
        return std::filesystem::current_path();
    std::string_view const text = base; // UTF-8, also on Windows
    return std::u8string(text.begin(), text.end());
}

} // namespace

std::filesystem::path shaderDirectory()
{
    return baseDirectory() / "shaders";
}

std::filesystem::path assetDirectory()
{
    return baseDirectory() / "assets";
}

#else

std::filesystem::path shaderDirectory()
{
    return GRPHX_SHADER_DIR;
}

std::filesystem::path assetDirectory()
{
    return GRPHX_ASSET_DIR;
}

#endif

} // namespace grphx::paths
