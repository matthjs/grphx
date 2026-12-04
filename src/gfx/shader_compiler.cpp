#include "gfx/shader_compiler.hpp"

#include "core/cache.hpp"
#include "core/hash.hpp"
#include "core/log.hpp"

#include <slang-com-ptr.h>
#include <slang.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <thread>

namespace grphx::gfx
{

namespace
{

// Each thread keeps its own Slang global session, and every session holds a full copy of
// Slang's core module (about 170 MB). Four threads compile as fast as one per shader
// at a fraction of the memory.
constexpr size_t kCompileThreads = 4;

// Bump when compile() changes its options: they change the SPIR-V without changing the sources.
constexpr uint64_t kCacheVersion = 1;
constexpr uint32_t kCacheMagic = 0x56505347; // "GSPV"

std::filesystem::path cacheName(std::string_view module)
{
    return std::filesystem::path("shaders") / std::format("{}.spv", module);
}

// The SPIR-V compiled from `module` in an earlier run, if it was compiled from the same input.
std::optional<std::vector<Spirv>> readCache(std::string_view module, uint64_t key, size_t count)
{
    std::optional<std::vector<std::byte>> const data = cache::read(cacheName(module));
    if (not data)
        return std::nullopt;
    cache::Reader reader(*data);
    uint32_t magic = 0;
    uint64_t storedKey = 0;
    uint64_t storedCount = 0;
    if (not reader.read(magic) or not reader.read(storedKey) or not reader.read(storedCount) or
        magic != kCacheMagic or storedKey != key or storedCount != count)
        return std::nullopt;
    std::vector<Spirv> result(count);
    for (Spirv &spirv : result)
    {
        uint64_t words = 0;
        if (not reader.read(words) or words > data->size() / sizeof(uint32_t))
            return std::nullopt;
        spirv.resize(words);
        if (not reader.read(std::as_writable_bytes(std::span(spirv))))
            return std::nullopt;
    }
    return result;
}

void writeCache(std::string_view module, uint64_t key, std::vector<Spirv> const &result)
{
    std::vector<std::byte> data;
    cache::append(data, kCacheMagic);
    cache::append(data, key);
    cache::append(data, uint64_t{result.size()});
    for (Spirv const &spirv : result)
    {
        cache::append(data, uint64_t{spirv.size()});
        auto const bytes = std::as_bytes(std::span(spirv));
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
    cache::write(cacheName(module), data);
}

// What a request's SPIR-V depends on besides the sources: its module and entry points.
uint64_t requestKey(Hash sources, ShaderRequest const &request)
{
    sources.add(request.module);
    for (char const *entry : request.entryPoints)
        sources.add(std::string_view(entry));
    return sources.value();
}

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

Hash ShaderCompiler::sourceHash() const
{
    Hash hash;
    hash.add(kCacheVersion);
    hash.add(std::string_view(spGetBuildTagString())); // the compiler's version
    std::vector<std::filesystem::path> files;
    std::error_code error;
    for (auto const &entry : std::filesystem::recursive_directory_iterator(d_directory, error))
        if (entry.path().extension() == ".slang")
            files.push_back(entry.path());
    std::ranges::sort(files); // the same order every run
    for (std::filesystem::path const &file : files)
    {
        std::ifstream stream(file, std::ios::binary);
        std::ostringstream text;
        text << stream.rdbuf();
        hash.add(file.lexically_relative(d_directory).generic_string());
        hash.add(text.view());
    }
    return hash;
}

std::vector<ShaderResult> ShaderCompiler::compileAll(std::span<ShaderRequest const> requests)
{
    // Any module may import any other, so a change to any source compiles them all again.
    Hash const sources = sourceHash();
    std::vector<ShaderResult> results(requests.size());
    std::vector<uint64_t> keys(requests.size());
    std::vector<size_t> misses;
    for (size_t idx = 0; idx != requests.size(); ++idx)
    {
        ShaderRequest const &request = requests[idx];
        keys[idx] = requestKey(sources, request);
        std::optional<std::vector<Spirv>> cached =
            readCache(request.module, keys[idx], request.entryPoints.size());
        if (cached)
            results[idx] = std::move(*cached);
        else
            misses.push_back(idx);
    }
    if (misses.empty())
        return results;

    std::atomic<size_t> next = 0;
    auto const work = [&]
    {
        for (size_t miss = next++; miss < misses.size(); miss = next++)
        {
            size_t const idx = misses[miss];
            ShaderRequest const &request = requests[idx];
            results[idx] = compile(request.module, request.entryPoints);
            if (results[idx])
                writeCache(request.module, keys[idx], *results[idx]);
        }
    };
    {
        size_t const threads = std::min(kCompileThreads, misses.size());
        std::vector<std::jthread> workers;
        workers.reserve(threads);
        for (size_t idx = 0; idx < threads; ++idx)
            workers.emplace_back(work);
    } // the workers join here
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
