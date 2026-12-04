#include "core/paths.hpp"

#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_stdinc.h>

#include <string>
#include <string_view>

namespace grphx::paths
{

namespace
{

std::filesystem::path fromUtf8(char const *text)
{
    std::string_view const view = text; // SDL's strings are UTF-8, also on Windows
    return std::u8string(view.begin(), view.end());
}

} // namespace

std::filesystem::path cacheDirectory()
{
    // Platform switch: each system has its own place for per-user caches.
#if defined(_WIN32)
    if (char const *local = SDL_getenv("LOCALAPPDATA"))
        return fromUtf8(local) / "grphx" / "cache";
#elif defined(__APPLE__)
    if (char const *home = SDL_getenv("HOME"))
        return fromUtf8(home) / "Library" / "Caches" / "grphx";
#else
    if (char const *xdg = SDL_getenv("XDG_CACHE_HOME"); xdg and *xdg)
        return fromUtf8(xdg) / "grphx";
    if (char const *home = SDL_getenv("HOME"))
        return fromUtf8(home) / ".cache" / "grphx";
#endif
    return std::filesystem::temp_directory_path() / "grphx-cache";
}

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
    return fromUtf8(base);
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
