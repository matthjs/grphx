#include "gfx/pipeline_cache.hpp"

#include "core/cache.hpp"
#include "core/hash.hpp"

#include <cstddef>
#include <cstring>
#include <format>
#include <optional>
#include <span>
#include <vector>

namespace grphx::gfx
{

PipelineCache::PipelineCache(VkDevice device, VkPhysicalDeviceProperties const &properties) :
    d_device(device)
{
    Hash key;
    key.add(properties.vendorID);
    key.add(properties.deviceID);
    key.add(properties.driverVersion);
    key.add(sizeof(void *));
    key.add(std::as_bytes(std::span(properties.pipelineCacheUUID)));
    d_key = key.value();
    d_path = std::format("pipelines-{:016x}.bin", key.value());

    VkPipelineCacheCreateInfo info{.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    std::optional<std::vector<std::byte>> data = cache::read(d_path);
    if (data and data->size() >= sizeof(d_checksum) + sizeof(VkPipelineCacheHeaderVersionOne))
    {
        size_t const size = data->size() - sizeof(d_checksum);
        uint64_t stored = 0;
        std::memcpy(&stored, data->data() + size, sizeof(stored));
        Hash hash;
        hash.add(key.value());
        hash.add(std::span(*data).first(size));
        if (hash.value() == stored)
        {
            info.initialDataSize = size;
            info.pInitialData = data->data();
            if (vkCreatePipelineCache(device, &info, nullptr, &d_handle) == VK_SUCCESS)
            {
                d_checksum = stored;
                return;
            }
        }
    }
    info.initialDataSize = 0;
    info.pInitialData = nullptr;
    if (vkCreatePipelineCache(device, &info, nullptr, &d_handle) != VK_SUCCESS)
        d_handle = VK_NULL_HANDLE;
}

PipelineCache::~PipelineCache()
{
    vkDestroyPipelineCache(d_device, d_handle, nullptr);
}

void PipelineCache::save() const
{
    size_t size = 0;
    if (not d_handle or vkGetPipelineCacheData(d_device, d_handle, &size, nullptr) != VK_SUCCESS or
        size <= sizeof(VkPipelineCacheHeaderVersionOne))
        return;
    std::vector<std::byte> data(size);
    if (vkGetPipelineCacheData(d_device, d_handle, &size, data.data()) != VK_SUCCESS)
        return;
    data.resize(size);
    Hash hash;
    hash.add(d_key);
    hash.add(data);
    if (hash.value() == d_checksum)
        return;
    cache::append(data, hash.value());
    cache::write(d_path, data);
}

} // namespace grphx::gfx
