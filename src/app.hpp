#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

namespace grphx {

struct AppOptions {
    bool validation = true;
    // Automation (used for testing and screenshots): quit after N frames, optionally saving the last one.
    std::optional<uint64_t> frameLimit;
    std::optional<std::filesystem::path> capturePath;
};

int run(const AppOptions& options);

} // namespace grphx
