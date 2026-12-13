#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <filesystem>

namespace grphx::gfx
{

// One cache per pipeline build, so shader reloads need no synchronization with rendering.
class PipelineCache
{
    VkDevice              d_device;
    VkPipelineCache       d_handle = VK_NULL_HANDLE;
    std::filesystem::path d_path;
    uint64_t              d_key = 0;
    uint64_t              d_checksum = 0;

    public:
        PipelineCache(VkDevice device, VkPhysicalDeviceProperties const &properties);
        ~PipelineCache();
        PipelineCache(PipelineCache const &) = delete;
        PipelineCache &operator=(PipelineCache const &) = delete;

        VkPipelineCache handle() const { return d_handle; }
        void save() const;
};

} // namespace grphx::gfx
