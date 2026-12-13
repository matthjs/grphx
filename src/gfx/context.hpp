#pragma once

#include <VkBootstrap.h>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <span>
#include <string>

struct SDL_Window;

namespace grphx::gfx
{

enum class MemoryUsage
{
    StaticUpload, // prefer device memory, write directly where visible
    GpuOnly,      // fastest for the GPU, not CPU-accessible
    Upload,       // CPU writes, GPU reads (persistently mapped)
    Readback,     // GPU writes, CPU reads (persistently mapped)
};

struct Buffer
{
    VkBuffer         buffer = VK_NULL_HANDLE;
    VmaAllocation    allocation = nullptr;
    VkDeviceAddress  address = 0; // GPU pointer, used directly in shaders
    void            *mapped = nullptr;
    VkDeviceSize     size = 0;
};

struct Image
{
    VkImage       image = VK_NULL_HANDLE;
    VkImageView   view = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkFormat      format = VK_FORMAT_UNDEFINED;
    VkExtent2D    extent{};
    uint32_t      mipLevels = 1;
};

// What an image is, before it has memory: for images that share an allocation (aliasing).
struct ImageSpec
{
    VkExtent2D         extent{};
    VkFormat           format = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags  usage = 0;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t           layers = 1;
    uint32_t           mipLevels = 1;
    bool               metalExport = false; // VK_EXT_metal_objects may export its MTLTexture
};

struct DeviceMemoryStats
{
    VkDeviceSize allocated = 0;
    VkDeviceSize usage = 0;
    VkDeviceSize budget = 0;
    bool         unified = false;
};

// Owns the core Vulkan objects: instance, surface, GPU, device, queue and memory allocator.
class Context
{
    vkb::Instance       d_vkbInstance;
    vkb::PhysicalDevice d_vkbPhysicalDevice;
    vkb::Device         d_vkbDevice;

    VkInstance       d_instance = VK_NULL_HANDLE;
    VkSurfaceKHR     d_surface = VK_NULL_HANDLE;
    VkPhysicalDevice d_physicalDevice = VK_NULL_HANDLE;
    VkDevice         d_device = VK_NULL_HANDLE;
    VkQueue          d_graphicsQueue = VK_NULL_HANDLE;
    uint32_t         d_graphicsQueueFamily = 0;
    VkQueue          d_computeQueue = VK_NULL_HANDLE; // a second queue for async compute, if any
    uint32_t         d_computeQueueFamily = 0;
    bool             d_computeTimestamps = false;     // its family supports timestamp queries
    bool             d_computeDedicated = false;      // its family can't do graphics: own hardware
    bool             d_unifiedImageLayouts = false;
    bool             d_wireframe = false;             // fillModeNonSolid
    bool             d_memoryBudget = false;
    bool             d_bc7 = false;                   // BC7 textures can be sampled
    bool             d_validation = false;            // validation layers are on
    // VK_GOOGLE_display_timing: the display reports when each present was shown.
    PFN_vkGetPastPresentationTimingGOOGLE d_getPastPresentationTiming = nullptr;
    VmaAllocator                          d_allocator = nullptr;

    VkPhysicalDeviceProperties         d_properties{};
    VkPhysicalDeviceVulkan12Properties d_properties12{};
    std::string                        d_gpuName;

    VkCommandPool d_uploadPool = VK_NULL_HANDLE;
    VkFence       d_uploadFence = VK_NULL_HANDLE;

    public:
        // Synchronization validation also checks barriers (slow; implies validation). With
        // bindless resources it sees attachments and copies, not what shaders read.
        Context(SDL_Window *window, bool enableValidation, bool syncValidation = false);
        ~Context();
        Context(Context const &) = delete;
        Context &operator=(Context const &) = delete;

        Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, MemoryUsage memory);
        void destroyBuffer(Buffer &buffer);
        // GPU-only buffer filled once through a staging copy: the fastest memory for the GPU on
        // any hardware (also without resizable BAR).
        Buffer createBufferWithData(void const *data, VkDeviceSize size, VkBufferUsageFlags usage);
        // Sampled texture (2D, or a 2D array when layers > 1) filled from tightly packed texels.
        Image createTextureWithData(
            VkExtent2D extent,
            VkFormat format,
            uint32_t layers,
            void const *data,
            VkDeviceSize size);
        // Sampled RGBA8 texture with a full mip chain, generated on the GPU by downscaling.
        Image createMipmappedTexture(VkExtent2D extent, VkFormat format, void const *data);
        // Sampled BC7 texture from its blocks, every mip level, largest first (see bc7());
        // sRGB when `linear` is false, plain UNORM data (normals, roughness) when it is.
        Image createBc7Texture(
            VkExtent2D extent, uint32_t mipLevels, std::span<uint8_t const> blocks, bool linear);
        // Records commands into a one-off command buffer and waits for the GPU (load time only).
        void submitNow(std::function<void(VkCommandBuffer)> const &record);
        void flush(Buffer const &buffer);      // make CPU writes visible to the GPU
        void invalidate(Buffer const &buffer); // make GPU writes visible to the CPU

        // layers > 1 creates a 2D array image whose view covers all layers.
        Image createImage(
            VkExtent2D extent,
            VkFormat format,
            VkImageUsageFlags usage,
            VkImageAspectFlags aspect,
            uint32_t layers = 1,
            uint32_t mipLevels = 1,
            bool metalExport = false);
        // Images placed in a shared allocation, which they don't own (render graph aliasing).
        VkMemoryRequirements memoryRequirements(ImageSpec const &spec) const;
        VmaAllocation allocateShared(VkMemoryRequirements const &requirements);
        Image createImageAt(ImageSpec const &spec, VmaAllocation memory, VkDeviceSize offset);
        void freeShared(VmaAllocation &memory);
        // A 2D view of one layer of an array image (e.g. to render into one shadow cascade).
        VkImageView createLayerView(Image const &image, VkImageAspectFlags aspect, uint32_t layer);
        // A 2D view of one mip level (e.g. one step of the bloom chain).
        VkImageView createMipView(Image const &image, VkImageAspectFlags aspect, uint32_t mip);
        void destroyImage(Image &image);

        void waitIdle() const;

        vkb::Device const &vkbDevice() const { return d_vkbDevice; }
        VkInstance instance() const { return d_instance; }
        VkPhysicalDevice physicalDevice() const { return d_physicalDevice; }
        VkDevice device() const { return d_device; }
        VkQueue graphicsQueue() const { return d_graphicsQueue; }
        uint32_t graphicsQueueFamily() const { return d_graphicsQueueFamily; }
        // VK_NULL_HANDLE if the device has no queue besides the graphics queue.
        VkQueue computeQueue() const { return d_computeQueue; }
        uint32_t computeQueueFamily() const { return d_computeQueueFamily; }
        bool computeTimestamps() const { return d_computeTimestamps; }
        bool computeDedicated() const { return d_computeDedicated; }
        // VK_KHR_unified_image_layouts: images may stay in VK_IMAGE_LAYOUT_GENERAL for every use.
        bool unifiedImageLayouts() const { return d_unifiedImageLayouts; }
        bool wireframe() const { return d_wireframe; }
        // BC7 textures (colour and linear data) are supported (createBc7Texture).
        bool bc7() const { return d_bc7; }
        bool validation() const { return d_validation; }
        // VK_GOOGLE_display_timing: presentation timestamps can be queried.
        bool displayTiming() const { return d_getPastPresentationTiming != nullptr; }
        PFN_vkGetPastPresentationTimingGOOGLE getPastPresentationTiming() const
        {
            return d_getPastPresentationTiming;
        }
        VkPhysicalDeviceProperties const &properties() const { return d_properties; }
        VkPhysicalDeviceVulkan12Properties const &properties12() const { return d_properties12; }
        std::string const &gpuName() const { return d_gpuName; }
        DeviceMemoryStats deviceMemoryStats() const;

    private:
        void selectComputeQueue();
};

// Execution + memory dependency for buffers (and anything else without a layout).
void memoryBarrier(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess);

// Image layout transition using synchronization2.
void imageBarrier(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageAspectFlags aspect,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess);

} // namespace grphx::gfx
