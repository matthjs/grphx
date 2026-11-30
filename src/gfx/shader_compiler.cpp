#include "gfx/shader_compiler.hpp"

#include "core/log.hpp"

#include <slang-com-ptr.h>
#include <slang.h>

#include <array>
#include <cstring>
#include <functional>
#include <future>
#include <memory>

namespace grphx::gfx
{

namespace
{

std::string blobText(slang::IBlob *blob)
{
    if (not blob)
        return {};
    return {static_cast<char const *>(blob->getBufferPointer()), blob->getBufferSize()};
}

} // namespace

ShaderCompiler::ShaderCompiler(std::filesystem::path shaderDir) :
    d_directory(std::move(shaderDir))
{
    d_lastSeen = newestShaderTime();
    log::info("Shaders: {}", d_directory.string());
}

ShaderCompiler::~ShaderCompiler()
{
    for (slang::IGlobalSession *session : d_allSessions)
        session->release();
}

slang::IGlobalSession *ShaderCompiler::acquireSession()
{
    {
        std::scoped_lock const lock(d_sessionsMutex);
        if (not d_freeSessions.empty())
        {
            slang::IGlobalSession *session = d_freeSessions.back();
            d_freeSessions.pop_back();
            return session;
        }
    }
    // Creating a session takes ~100 ms: done outside the lock, so threads create theirs in
    // parallel.
    slang::IGlobalSession *session = nullptr;
    if (SLANG_FAILED(slang::createGlobalSession(&session)))
        fatal("Failed to create Slang global session");
    std::scoped_lock const lock(d_sessionsMutex);
    d_allSessions.push_back(session);
    return session;
}

void ShaderCompiler::releaseSession(slang::IGlobalSession *session)
{
    std::scoped_lock const lock(d_sessionsMutex);
    d_freeSessions.push_back(session);
}

std::vector<ShaderResult> ShaderCompiler::compileAll(std::span<ShaderRequest const> requests)
{
    std::vector<std::future<ShaderResult>> pending;
    pending.reserve(requests.size());
    for (ShaderRequest const &request : requests)
        pending.push_back(
            std::async(
                std::launch::async,
                [this, request] { return compile(request.module, request.entryPoints); }));
    std::vector<ShaderResult> results;
    results.reserve(requests.size());
    for (std::future<ShaderResult> &result : pending)
        results.push_back(result.get());
    return results;
}

ShaderResult
ShaderCompiler::compile(std::string_view moduleName, std::span<char const *const> entryPoints)
{
    slang::TargetDesc target{};
    target.format = SLANG_SPIRV;
    slang::IGlobalSession *globalSession = acquireSession();
    // Return the session however this function exits.
    std::unique_ptr<slang::IGlobalSession, std::function<void(slang::IGlobalSession *)>> const
        borrowed(
            globalSession, [this](slang::IGlobalSession *session) { releaseSession(session); });
    target.profile = globalSession->findProfile("spirv_1_6");

    std::string const searchPath = d_directory.string();
    char const *searchPaths[] = {searchPath.c_str()};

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
    if (SLANG_FAILED(globalSession->createSession(sessionDesc, session.writeRef())))
        return std::unexpected("Failed to create Slang session");

    Slang::ComPtr<slang::IBlob> diagnostics;
    std::string const name(moduleName);
    slang::IModule *module = session->loadModule(name.c_str(), diagnostics.writeRef());
    if (not module)
        return std::unexpected(blobText(diagnostics));

    std::vector<Slang::ComPtr<slang::IEntryPoint>> entryPointObjects;
    std::vector<slang::IComponentType *> components{module};
    for (char const *entryName : entryPoints)
    {
        Slang::ComPtr<slang::IEntryPoint> entryPoint;
        if (SLANG_FAILED(module->findEntryPointByName(entryName, entryPoint.writeRef())))
            return std::unexpected(
                std::format("{}.slang: entry point '{}' not found", name, entryName));
        components.push_back(entryPoint.get());
        entryPointObjects.push_back(entryPoint);
    }

    Slang::ComPtr<slang::IComponentType> composite;
    if (SLANG_FAILED(session->createCompositeComponentType(
            components.data(),
            static_cast<SlangInt>(components.size()),
            composite.writeRef(),
            diagnostics.writeRef())))
        return std::unexpected(blobText(diagnostics));

    Slang::ComPtr<slang::IComponentType> linked;
    if (SLANG_FAILED(composite->link(linked.writeRef(), diagnostics.writeRef())))
        return std::unexpected(blobText(diagnostics));

    std::vector<Spirv> result;
    for (size_t i = 0; i < entryPoints.size(); ++i)
    {
        Slang::ComPtr<slang::IBlob> code;
        if (SLANG_FAILED(linked->getEntryPointCode(
                static_cast<SlangInt>(i), 0, code.writeRef(), diagnostics.writeRef())))
            return std::unexpected(blobText(diagnostics));
        Spirv spirv(code->getBufferSize() / sizeof(uint32_t));
        std::memcpy(spirv.data(), code->getBufferPointer(), spirv.size() * sizeof(uint32_t));
        result.push_back(std::move(spirv));
    }

    if (std::string warnings = blobText(diagnostics); not warnings.empty())
        log::warn("{}", warnings);
    return result;
}

bool ShaderCompiler::shadersChanged()
{
    auto const newest = newestShaderTime();
    if (newest == d_lastSeen)
        return false;
    d_lastSeen = newest;
    return true;
}

std::filesystem::file_time_type ShaderCompiler::newestShaderTime() const
{
    std::filesystem::file_time_type newest{};
    std::error_code ec;
    for (auto const &entry : std::filesystem::recursive_directory_iterator(d_directory, ec))
    {
        if (entry.path().extension() != ".slang")
            continue;
        auto const time = entry.last_write_time(ec);
        if (not ec and time > newest)
            newest = time;
    }
    return newest;
}

} // namespace grphx::gfx
