#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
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
class ShaderCompiler
{
    slang::IGlobalSession           *d_globalSession = nullptr;
    std::filesystem::path            d_directory;
    std::filesystem::file_time_type  d_lastSeen;

    public:
        explicit ShaderCompiler(std::filesystem::path shaderDir);
        ~ShaderCompiler();
        ShaderCompiler(ShaderCompiler const &) = delete;
        ShaderCompiler &operator=(ShaderCompiler const &) = delete;

        // Compiles the entry points of a shader module (file name without .slang).
        // Returns one SPIR-V blob per entry point, or the compiler's error message.
        std::expected<std::vector<Spirv>, std::string>
        compile(std::string_view moduleName, std::span<char const *const> entryPoints);

        // True if any .slang file changed since the last call.
        bool shadersChanged();

        std::filesystem::path const &directory() const { return d_directory; }

    private:
        std::filesystem::file_time_type newestShaderTime() const;
};

} // namespace grphx::gfx
