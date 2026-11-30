#pragma once

#include <VkBootstrap.h>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include <string>

struct SDL_Window;

namespace grphx::gfx {

enum class MemoryUsage {
    GpuOnly,  // fastest for the GPU, not CPU-accessible
    Upload,   // CPU writes, GPU reads (persistently mapped)
    Readback, // GPU writes, CPU reads (persistently mapped)
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkDeviceAddress address = 0; // GPU pointer, used directly in shaders
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
};

// Owns the core Vulkan objects: instance, surface, GPU, device, queue and memory allocator.
class Context {
public:
    Context(SDL_Window* window, bool enableValidation);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, MemoryUsage memory);
    void destroyBuffer(Buffer& buffer);
    void flush(const Buffer& buffer);      // make CPU writes visible to the GPU
    void invalidate(const Buffer& buffer); // make GPU writes visible to the CPU

    Image createImage(VkExtent2D extent, VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect);
    void destroyImage(Image& image);

    void waitIdle() const;

    vkb::Instance vkbInstance;
    vkb::PhysicalDevice vkbPhysicalDevice;
    vkb::Device vkbDevice;

    VkInstance instance = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue graphicsQueue = VK_NULL_HANDLE;
    uint32_t graphicsQueueFamily = 0;
    VmaAllocator allocator = nullptr;

    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceVulkan12Properties properties12{};
    std::string gpuName;
};

// Image layout transition using synchronization2.
void imageBarrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, VkImageLayout oldLayout,
                  VkImageLayout newLayout, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                  VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);

} // namespace grphx::gfx
