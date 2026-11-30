#pragma once

#include <cstdio>
#include <cstdlib>
#include <format>
#include <print>
#include <source_location>
#include <string_view>

namespace grphx::log
{

template <class... Args> void info(std::format_string<Args...> fmt, Args &&...args)
{
    std::println(stdout, "[info] {}", std::format(fmt, std::forward<Args>(args)...));
    std::fflush(stdout);
}

template <class... Args> void warn(std::format_string<Args...> fmt, Args &&...args)
{
    std::println(stdout, "[warn] {}", std::format(fmt, std::forward<Args>(args)...));
    std::fflush(stdout);
}

template <class... Args> void error(std::format_string<Args...> fmt, Args &&...args)
{
    std::println(stderr, "[error] {}", std::format(fmt, std::forward<Args>(args)...));
    std::fflush(stderr);
}

} // namespace grphx::log

namespace grphx
{

[[noreturn]] inline void
fatal(std::string_view message, std::source_location where = std::source_location::current())
{
    std::println(stderr, "[fatal] {} ({}:{})", message, where.file_name(), where.line());
    std::fflush(stderr);
    std::abort();
}

} // namespace grphx

// A macro (not a function) because it reports the source text of the failing call, which only
// the preprocessor can capture.
#define VK_CHECK(expr)                                                                             \
    do                                                                                             \
    {                                                                                              \
        VkResult const vkCheckResult = (expr);                                                     \
        if (vkCheckResult != VK_SUCCESS)                                                           \
            ::grphx::fatal(                                                                        \
                std::format(                                                                       \
                    "{} failed with VkResult {}", #expr, static_cast<int>(vkCheckResult)));        \
    } while (false)
