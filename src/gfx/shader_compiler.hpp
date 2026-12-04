#pragma once

#include "core/hash.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slang
{
struct IGlobalSession;
}

namespace grphx::gfx
{

using Spirv = std::vector<uint32_t>;

// Compiles Slang shaders to SPIR-V at runtime, so shaders can be edited while the game runs.
// What to compile from one shader module (file name without .slang).
struct ShaderRequest
{
    std::string_view module;
    std::span<char const *const> entryPoints;
};

using ShaderResult = std::expected<std::vector<Spirv>, std::string>;

// Compiles Slang shaders to SPIR-V at runtime, so shaders can be edited while the game runs.
// Thread-safe: each compile borrows its own Slang global session from a pool (a single session
// may only be used by one thread at a time), so modules compile in parallel.
class ShaderCompiler
{
    std::mutex d_sessionsMutex;
    std::vector<slang::IGlobalSession *> d_freeSessions;
    std::vector<slang::IGlobalSession *> d_allSessions;
    std::filesystem::path           d_directory;
    std::filesystem::file_time_type d_lastSeen;

    public:
        explicit ShaderCompiler(std::filesystem::path shaderDir);
        ~ShaderCompiler();
        ShaderCompiler(ShaderCompiler const &) = delete;
        ShaderCompiler &operator=(ShaderCompiler const &) = delete;

        // Compiles the entry points of a shader module.
        // Returns one SPIR-V blob per entry point, or the compiler's error message.
        ShaderResult compile(std::string_view moduleName, std::span<char const *const> entryPoints);
        // Compiles several modules on a few threads; results in request order. SPIR-V compiled
        // from the same sources before is read from the cache instead.
        std::vector<ShaderResult> compileAll(std::span<ShaderRequest const> requests);

        // True if any .slang file changed since the last call (main thread only).
        bool shadersChanged();

        std::filesystem::path const &directory() const { return d_directory; }

    private:
        slang::IGlobalSession *acquireSession();
        void releaseSession(slang::IGlobalSession *session);
        std::filesystem::file_time_type newestShaderTime() const;
        // A fingerprint of every shader source and the compiler's version.
        Hash sourceHash() const;
};

} // namespace grphx::gfx
