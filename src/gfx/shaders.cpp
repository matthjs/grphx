#include "gfx/shaders.hpp"

#include "core/log.hpp"

#include <slang-com-ptr.h>
#include <slang.h>

#include <array>
#include <cstring>

namespace grphx::gfx {

namespace {

std::string blobText(slang::IBlob* blob) {
    if (!blob)
        return {};
    return {static_cast<const char*>(blob->getBufferPointer()), blob->getBufferSize()};
}

} // namespace

ShaderCompiler::ShaderCompiler(std::filesystem::path shaderDir) : directory_(std::move(shaderDir)) {
    if (SLANG_FAILED(slang::createGlobalSession(&globalSession_)))
        fatal("Failed to create Slang global session");
    lastSeen_ = newestShaderTime();
    log::info("Shaders: {}", directory_.string());
}

ShaderCompiler::~ShaderCompiler() {
    if (globalSession_)
        globalSession_->release();
}

std::expected<std::vector<Spirv>, std::string>
ShaderCompiler::compile(std::string_view moduleName, std::span<const char* const> entryPoints) {
    slang::TargetDesc target{};
    target.format = SLANG_SPIRV;
    target.profile = globalSession_->findProfile("spirv_1_6");

    const std::string searchPath = directory_.string();
    const char* searchPaths[] = {searchPath.c_str()};

    // Keep the real entry point names (vertexMain, fragmentMain, ...) in the SPIR-V.
    std::array<slang::CompilerOptionEntry, 1> options{};
    options[0].name = slang::CompilerOptionName::VulkanUseEntryPointName;
    options[0].value.kind = slang::CompilerOptionValueKind::Int;
    options[0].value.intValue0 = 1;

    slang::SessionDesc sessionDesc{};
    sessionDesc.targets = &target;
    sessionDesc.targetCount = 1;
    sessionDesc.searchPaths = searchPaths;
    sessionDesc.searchPathCount = 1;
    // GLM stores matrices column-major; tell Slang to match.
    sessionDesc.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR;
    sessionDesc.compilerOptionEntries = options.data();
    sessionDesc.compilerOptionEntryCount = static_cast<uint32_t>(options.size());

    // A fresh session per compile, so edited files (including imported modules) are always re-read.
    Slang::ComPtr<slang::ISession> session;
    if (SLANG_FAILED(globalSession_->createSession(sessionDesc, session.writeRef())))
        return std::unexpected("Failed to create Slang session");

    Slang::ComPtr<slang::IBlob> diagnostics;
    const std::string name(moduleName);
    slang::IModule* module = session->loadModule(name.c_str(), diagnostics.writeRef());
    if (!module)
        return std::unexpected(blobText(diagnostics));

    std::vector<Slang::ComPtr<slang::IEntryPoint>> entryPointObjects;
    std::vector<slang::IComponentType*> components{module};
    for (const char* entryName : entryPoints) {
        Slang::ComPtr<slang::IEntryPoint> entryPoint;
        if (SLANG_FAILED(module->findEntryPointByName(entryName, entryPoint.writeRef())))
            return std::unexpected(std::format("{}.slang: entry point '{}' not found", name, entryName));
        components.push_back(entryPoint.get());
        entryPointObjects.push_back(entryPoint);
    }

    Slang::ComPtr<slang::IComponentType> composite;
    if (SLANG_FAILED(session->createCompositeComponentType(components.data(), static_cast<SlangInt>(components.size()),
                                                           composite.writeRef(), diagnostics.writeRef())))
        return std::unexpected(blobText(diagnostics));

    Slang::ComPtr<slang::IComponentType> linked;
    if (SLANG_FAILED(composite->link(linked.writeRef(), diagnostics.writeRef())))
        return std::unexpected(blobText(diagnostics));

    std::vector<Spirv> result;
    for (size_t i = 0; i < entryPoints.size(); ++i) {
        Slang::ComPtr<slang::IBlob> code;
        if (SLANG_FAILED(linked->getEntryPointCode(static_cast<SlangInt>(i), 0, code.writeRef(),
                                                   diagnostics.writeRef())))
            return std::unexpected(blobText(diagnostics));
        Spirv spirv(code->getBufferSize() / sizeof(uint32_t));
        std::memcpy(spirv.data(), code->getBufferPointer(), spirv.size() * sizeof(uint32_t));
        result.push_back(std::move(spirv));
    }

    if (std::string warnings = blobText(diagnostics); !warnings.empty())
        log::warn("{}", warnings);
    return result;
}

bool ShaderCompiler::shadersChanged() {
    const auto newest = newestShaderTime();
    if (newest == lastSeen_)
        return false;
    lastSeen_ = newest;
    return true;
}

std::filesystem::file_time_type ShaderCompiler::newestShaderTime() const {
    std::filesystem::file_time_type newest{};
    std::error_code ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(directory_, ec)) {
        if (entry.path().extension() != ".slang")
            continue;
        const auto time = entry.last_write_time(ec);
        if (!ec && time > newest)
            newest = time;
    }
    return newest;
}

} // namespace grphx::gfx
