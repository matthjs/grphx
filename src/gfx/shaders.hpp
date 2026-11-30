#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slang {
struct IGlobalSession;
}

namespace grphx::gfx {

using Spirv = std::vector<uint32_t>;

// Compiles Slang shaders to SPIR-V at runtime, so shaders can be edited while the game runs.
class ShaderCompiler {
public:
    explicit ShaderCompiler(std::filesystem::path shaderDir);
    ~ShaderCompiler();
    ShaderCompiler(const ShaderCompiler&) = delete;
    ShaderCompiler& operator=(const ShaderCompiler&) = delete;

    // Compiles the entry points of a shader module (file name without .slang).
    // Returns one SPIR-V blob per entry point, or the compiler's error message.
    std::expected<std::vector<Spirv>, std::string> compile(std::string_view moduleName,
                                                           std::span<const char* const> entryPoints);

    // True if any .slang file changed since the last call.
    bool shadersChanged();

    const std::filesystem::path& directory() const { return directory_; }

private:
    std::filesystem::file_time_type newestShaderTime() const;

    slang::IGlobalSession* globalSession_ = nullptr;
    std::filesystem::path directory_;
    std::filesystem::file_time_type lastSeen_{};
};

} // namespace grphx::gfx
