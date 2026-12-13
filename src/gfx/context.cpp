#include "gfx/context.hpp"

#include "core/log.hpp"
#include "gfx/dlss.hpp"

#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace grphx::gfx
{

namespace
{

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    VkDebugUtilsMessengerCallbackDataEXT const *data,
    void *)
{
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        log::error("[vulkan] {}", data->pMessage);
    else
        log::warn("[vulkan] {}", data->pMessage);
    return VK_FALSE;
}

#ifdef VK_USE_PLATFORM_METAL_EXT // the Metal export structures exist only there
// vkCreateInstance, allowing MoltenVK to export its command queues (VK_EXT_metal_objects):
// MetalFX commits to the graphics queue's (gfx/metal_fx.mm). vk-bootstrap cannot chain
// structures into VkInstanceCreateInfo, so its loader entry below hands it this one.
VKAPI_ATTR VkResult VKAPI_CALL createInstanceWithQueueExport(
    VkInstanceCreateInfo const *info, VkAllocationCallbacks const *allocator, VkInstance *instance)
{
    VkExportMetalObjectCreateInfoEXT queueExport{
        .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT,
        .pNext = info->pNext,
        .exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_COMMAND_QUEUE_BIT_EXT};
    VkInstanceCreateInfo chained = *info;
    chained.pNext = &queueExport;
    auto const create = reinterpret_cast<PFN_vkCreateInstance>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
    return create(&chained, allocator, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL instanceProcAddr(VkInstance instance, char const *name)
{
    if (std::strcmp(name, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&createInstanceWithQueueExport);
    return vkGetInstanceProcAddr(instance, name);
}
#endif

} // namespace

Context::Context(SDL_Window *window, bool enableValidation, bool syncValidation)
{
    // --- Instance ---
    Uint32 sdlExtensionCount = 0;
    char const *const *sdlExtensions = SDL_Vulkan_GetInstanceExtensions(&sdlExtensionCount);

    // vk-bootstrap loads its functions once, through whichever of these calls comes first.
#ifdef VK_USE_PLATFORM_METAL_EXT
    PFN_vkGetInstanceProcAddr const procAddr = &instanceProcAddr;
#else
    PFN_vkGetInstanceProcAddr const procAddr = &vkGetInstanceProcAddr;
#endif
    vkb::InstanceBuilder instanceBuilder(procAddr);
    instanceBuilder.set_app_name("grphx").set_engine_name("grphx").require_api_version(1, 4, 0);
    for (Uint32 idx = 0; idx < sdlExtensionCount; ++idx)
        instanceBuilder.enable_extension(sdlExtensions[idx]);
    // DLSS's, where present (none without it, gfx/dlss.hpp).
    std::vector<std::string> const dlssInstance = Dlss::instanceExtensions();
    auto const system = vkb::SystemInfo::get_system_info(procAddr);
    for (std::string const &extension : dlssInstance)
        if (system and system->is_extension_available(extension.c_str()))
            instanceBuilder.enable_extension(extension);
    d_validation = enableValidation or syncValidation;
    if (d_validation)
        instanceBuilder.request_validation_layers(true).set_debug_callback(debugCallback);
    if (syncValidation)
        instanceBuilder.add_validation_feature_enable(
            VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT);

    auto instanceResult = instanceBuilder.build();
    if (not instanceResult)
        fatal(
            std::format(
                "Failed to create Vulkan d_instance: {}", instanceResult.error().message()));
    d_vkbInstance = instanceResult.value();
    d_instance = d_vkbInstance.instance;

    // --- Surface ---
    if (not SDL_Vulkan_CreateSurface(window, d_instance, nullptr, &d_surface))
        fatal(std::format("Failed to create window d_surface: {}", SDL_GetError()));

    // --- GPU selection: required features ---
    VkPhysicalDeviceVulkan13Features features13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features13.dynamicRendering = VK_TRUE; // render without VkRenderPass/VkFramebuffer
    features13.synchronization2 = VK_TRUE; // modern barriers and submits
    features13.shaderDemoteToHelperInvocation = VK_TRUE; // `discard` (alpha-tested hair, lashes)

    VkPhysicalDeviceVulkan12Features features12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    features12.bufferDeviceAddress = VK_TRUE; // GPU pointers in shaders
    features12.timelineSemaphore = VK_TRUE;   // CPU/GPU frame sync
    features12.scalarBlockLayout = VK_TRUE;
    // Bindless: one big descriptor array per resource type, indexed from shaders.
    features12.descriptorIndexing = VK_TRUE;
    features12.runtimeDescriptorArray = VK_TRUE;
    features12.descriptorBindingPartiallyBound = VK_TRUE;
    features12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    features12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    features12.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;

    VkPhysicalDeviceVulkan11Features features11{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    features11.shaderDrawParameters = VK_TRUE; // SV_VertexID in Slang uses the draw's base vertex

    VkPhysicalDeviceFeatures features{};
    features.shaderInt64 = VK_TRUE; // needed for GPU pointers
    features.samplerAnisotropy = VK_TRUE;
    features.shaderStorageImageWriteWithoutFormat = VK_TRUE; // compute writes to any format
    features.independentBlend = VK_TRUE; // per-target write masks (the water keeps the motion)

    vkb::PhysicalDeviceSelector selector{d_vkbInstance};
    auto physicalResult = selector.set_surface(d_surface)
                              .set_minimum_version(1, 4)
                              .set_required_features(features)
                              .set_required_features_11(features11)
                              .set_required_features_12(features12)
                              .set_required_features_13(features13)
                              .prefer_gpu_device_type(vkb::PreferredDeviceType::discrete)
                              .select();
    if (not physicalResult)
        fatal(std::format("No suitable GPU found: {}", physicalResult.error().message()));
    d_vkbPhysicalDevice = physicalResult.value();
    d_physicalDevice = d_vkbPhysicalDevice.physical_device;

    d_properties12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceProperties2 properties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &d_properties12};
    vkGetPhysicalDeviceProperties2(d_physicalDevice, &properties2);
    d_properties = properties2.properties;
    d_properties12.pNext = nullptr;
    d_gpuName = d_properties.deviceName;

    // Optional: line fill for the wireframe debug view (e.g. not on KosmicKrisp).
    VkPhysicalDeviceFeatures lines{};
    lines.fillModeNonSolid = VK_TRUE;
    d_wireframe = d_vkbPhysicalDevice.enable_features_if_present(lines);
    // Optional: BC compressed textures (desktop GPUs, Apple silicon); without them textures stay
    // uncompressed.
    VkPhysicalDeviceFeatures compression{};
    compression.textureCompressionBC = VK_TRUE;
    d_bc7 = d_vkbPhysicalDevice.enable_features_if_present(compression);
    d_memoryBudget =
        d_vkbPhysicalDevice.enable_extension_if_present(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

    // Optional: images may stay in the GENERAL layout for every use (the render graph then skips
    // layout transitions). Compiled in only with Vulkan headers that know the extension.
#ifdef VK_KHR_unified_image_layouts
    VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR unified{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR};
    unified.unifiedImageLayouts = VK_TRUE;
    d_unifiedImageLayouts = d_vkbPhysicalDevice.enable_extension_if_present(
                                VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME) and
        d_vkbPhysicalDevice.enable_extension_features_if_present(unified);
#endif

    // Optional: what DLSS needs, if this GPU has it.
    std::vector<std::string> const dlssDevice =
        Dlss::deviceExtensions(d_instance, d_physicalDevice);
    for (std::string const &extension : dlssDevice)
        d_vkbPhysicalDevice.enable_extension_if_present(extension);

    // Optional: exporting Metal objects (gfx/metal_fx.mm). MoltenVK supports it; another
    // Vulkan-on-Metal driver may not, and then MetalFX is unavailable too.
#ifdef VK_USE_PLATFORM_METAL_EXT
    d_vkbPhysicalDevice.enable_extension_if_present(VK_EXT_METAL_OBJECTS_EXTENSION_NAME);
#endif
    // Optional: when the display showed each present, for the FPS reading.
    bool const displayTiming =
        d_vkbPhysicalDevice.enable_extension_if_present(VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);

    // --- Logical d_device + queue ---
    auto deviceResult = vkb::DeviceBuilder{d_vkbPhysicalDevice}.build();
    if (not deviceResult)
        fatal(std::format("Failed to create Vulkan d_device: {}", deviceResult.error().message()));
    d_vkbDevice = deviceResult.value();
    d_device = d_vkbDevice.device;
    d_graphicsQueue = d_vkbDevice.get_queue(vkb::QueueType::graphics).value();
    d_graphicsQueueFamily = d_vkbDevice.get_queue_index(vkb::QueueType::graphics).value();
    selectComputeQueue();
    if (displayTiming)
        d_getPastPresentationTiming = reinterpret_cast<PFN_vkGetPastPresentationTimingGOOGLE>(
            vkGetDeviceProcAddr(d_device, "vkGetPastPresentationTimingGOOGLE"));

    // --- Memory d_allocator ---
    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (d_memoryBudget)
        allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    allocatorInfo.physicalDevice = d_physicalDevice;
    allocatorInfo.device = d_device;
    allocatorInfo.instance = d_instance;
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_4;
    VK_CHECK(vmaCreateAllocator(&allocatorInfo, &d_allocator));

    VkFormatFeatureFlags const sampled =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    auto const samplesBc7 = [&](VkFormat format)
    {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(d_physicalDevice, format, &properties);
        return (properties.optimalTilingFeatures & sampled) == sampled;
    };
    d_bc7 =
        d_bc7 and samplesBc7(VK_FORMAT_BC7_SRGB_BLOCK) and samplesBc7(VK_FORMAT_BC7_UNORM_BLOCK);

    log::info(
        "GPU: {} (Vulkan {}.{}.{})",
        d_gpuName,
        VK_API_VERSION_MAJOR(d_properties.apiVersion),
        VK_API_VERSION_MINOR(d_properties.apiVersion),
        VK_API_VERSION_PATCH(d_properties.apiVersion));
}

DeviceMemoryStats Context::deviceMemoryStats() const
{
    VkPhysicalDeviceMemoryProperties const *memory = nullptr;
    vmaGetMemoryProperties(d_allocator, &memory);
    VmaBudget heaps[VK_MAX_MEMORY_HEAPS]{};
    vmaGetHeapBudgets(d_allocator, heaps);

    DeviceMemoryStats stats{
        .unified = d_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU or
            d_properties.vendorID == 0x106b}; // Apple silicon
    for (size_t idx = 0; idx < memory->memoryHeapCount; ++idx)
    {
        if (not stats.unified and
            (memory->memoryHeaps[idx].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0)
            continue;
        stats.allocated += heaps[idx].statistics.blockBytes;
        if (d_memoryBudget and not stats.unified)
        {
            stats.usage += heaps[idx].usage;
            stats.budget += heaps[idx].budget;
        }
    }
    return stats;
}

Context::~Context()
{
    waitIdle();
    if (d_uploadPool)
    {
        vkDestroyFence(d_device, d_uploadFence, nullptr);
        vkDestroyCommandPool(d_device, d_uploadPool, nullptr);
    }
    vmaDestroyAllocator(d_allocator);
    vkb::destroy_device(d_vkbDevice);
    vkDestroySurfaceKHR(d_instance, d_surface, nullptr);
    vkb::destroy_instance(d_vkbInstance);
}

Buffer Context::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, MemoryUsage memory)
{
    VkBufferCreateInfo bufferInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = size;
    bufferInfo.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    if (memory == MemoryUsage::Upload)
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT;
    else if (memory == MemoryUsage::StaticUpload)
    {
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT;
    }
    else if (memory == MemoryUsage::Readback)
        allocInfo.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    Buffer buffer;
    VmaAllocationInfo info{};
    VK_CHECK(vmaCreateBuffer(
        d_allocator, &bufferInfo, &allocInfo, &buffer.buffer, &buffer.allocation, &info));
    buffer.mapped = info.pMappedData;
    buffer.size = size;

    VkBufferDeviceAddressInfo addressInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer.buffer};
    buffer.address = vkGetBufferDeviceAddress(d_device, &addressInfo);
    return buffer;
}

void Context::submitNow(std::function<void(VkCommandBuffer)> const &record)
{
    if (not d_uploadPool)
    {
        VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = d_graphicsQueueFamily};
        VK_CHECK(vkCreateCommandPool(d_device, &poolInfo, nullptr, &d_uploadPool));
        VkFenceCreateInfo fenceInfo{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(d_device, &fenceInfo, nullptr, &d_uploadFence));
    }

    VkCommandBufferAllocateInfo allocInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = d_uploadPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(d_device, &allocInfo, &cmd));
    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));
    record(cmd);
    VK_CHECK(vkEndCommandBuffer(cmd));

    VkCommandBufferSubmitInfo cmdInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
    VkSubmitInfo2 submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdInfo;
    VK_CHECK(vkQueueSubmit2(d_graphicsQueue, 1, &submit, d_uploadFence));
    VK_CHECK(vkWaitForFences(d_device, 1, &d_uploadFence, VK_TRUE, UINT64_MAX)); // load time only
    VK_CHECK(vkResetFences(d_device, 1, &d_uploadFence));
    vkFreeCommandBuffers(d_device, d_uploadPool, 1, &cmd);
}

Buffer Context::createBufferWithData(void const *data, VkDeviceSize size, VkBufferUsageFlags usage)
{
    Buffer buffer =
        createBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::StaticUpload);
    if (buffer.mapped)
    {
        std::memcpy(buffer.mapped, data, size);
        flush(buffer);
        return buffer;
    }
    Buffer staging = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryUsage::Upload);
    std::memcpy(staging.mapped, data, size);
    flush(staging);
    submitNow(
        [&](VkCommandBuffer cmd)
        {
            VkBufferCopy const region{0, 0, size};
            vkCmdCopyBuffer(cmd, staging.buffer, buffer.buffer, 1, &region);
        });
    destroyBuffer(staging);
    return buffer;
}

Image Context::createTextureWithData(
    VkExtent2D extent, VkFormat format, uint32_t layers, void const *data, VkDeviceSize size)
{
    Image image = createImage(
        extent,
        format,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        layers);
    Buffer staging = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryUsage::Upload);
    std::memcpy(staging.mapped, data, size);
    flush(staging);
    submitNow(
        [&](VkCommandBuffer cmd)
        {
            imageBarrier(
                cmd,
                image.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
            region.imageExtent = {extent.width, extent.height, 1};
            vkCmdCopyBufferToImage(
                cmd, staging.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            imageBarrier(
                cmd,
                image.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        });
    destroyBuffer(staging);
    return image;
}

Image Context::createBc7Texture(
    VkExtent2D extent, uint32_t mipLevels, std::span<uint8_t const> blocks, bool linear)
{
    Image image = createImage(
        extent,
        linear ? VK_FORMAT_BC7_UNORM_BLOCK : VK_FORMAT_BC7_SRGB_BLOCK,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        1,
        mipLevels);
    Buffer staging =
        createBuffer(blocks.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryUsage::Upload);
    std::memcpy(staging.mapped, blocks.data(), blocks.size());
    flush(staging);

    // One copy per level; each is 16 bytes per block of 4x4 texels, partial blocks rounded up.
    std::vector<VkBufferImageCopy> regions;
    VkDeviceSize offset = 0;
    for (uint32_t level = 0; level != mipLevels; ++level)
    {
        uint32_t const width = std::max(extent.width >> level, 1u);
        uint32_t const height = std::max(extent.height >> level, 1u);
        VkBufferImageCopy region{};
        region.bufferOffset = offset;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
        region.imageExtent = {width, height, 1};
        regions.push_back(region);
        offset += VkDeviceSize{(width + 3) / 4} * ((height + 3) / 4) * 16;
    }
    if (offset != blocks.size())
        fatal("BC7 texture data does not match its size");

    submitNow(
        [&](VkCommandBuffer cmd)
        {
            imageBarrier(
                cmd,
                image.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdCopyBufferToImage(
                cmd,
                staging.buffer,
                image.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                static_cast<uint32_t>(regions.size()),
                regions.data());
            imageBarrier(
                cmd,
                image.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        });
    destroyBuffer(staging);
    return image;
}

Image Context::createMipmappedTexture(VkExtent2D extent, VkFormat format, void const *data)
{
    auto const mipLevels =
        static_cast<uint32_t>(std::floor(std::log2(std::max(extent.width, extent.height)))) + 1;
    Image image = createImage(
        extent,
        format,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        1,
        mipLevels);
    VkDeviceSize const size = VkDeviceSize{extent.width} * extent.height * 4;
    Buffer staging = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryUsage::Upload);
    std::memcpy(staging.mapped, data, size);
    flush(staging);

    // One mip level's layout transition.
    auto const transition = [&](VkCommandBuffer cmd,
                                uint32_t level,
                                VkImageLayout from,
                                VkImageLayout to,
                                VkPipelineStageFlags2 srcStage,
                                VkAccessFlags2 srcAccess,
                                VkPipelineStageFlags2 dstStage,
                                VkAccessFlags2 dstAccess)
    {
        VkImageMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = srcStage;
        barrier.srcAccessMask = srcAccess;
        barrier.dstStageMask = dstStage;
        barrier.dstAccessMask = dstAccess;
        barrier.oldLayout = from;
        barrier.newLayout = to;
        barrier.image = image.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, 0, 1};
        VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dependency);
    };

    submitNow(
        [&](VkCommandBuffer cmd)
        {
            for (uint32_t level = 0; level != mipLevels; ++level)
                transition(
                    cmd,
                    level,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_NONE,
                    VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {extent.width, extent.height, 1};
            vkCmdCopyBufferToImage(
                cmd, staging.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            // Each level is the previous one scaled down by half (linear filtering).
            auto width = static_cast<int32_t>(extent.width);
            auto height = static_cast<int32_t>(extent.height);
            for (uint32_t level = 1; level != mipLevels; ++level)
            {
                transition(
                    cmd,
                    level - 1,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT);
                int32_t const nextWidth = std::max(width / 2, 1);
                int32_t const nextHeight = std::max(height / 2, 1);
                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1};
                blit.srcOffsets[1] = {width, height, 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
                blit.dstOffsets[1] = {nextWidth, nextHeight, 1};
                vkCmdBlitImage(
                    cmd,
                    image.image,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    image.image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &blit,
                    VK_FILTER_LINEAR);
                width = nextWidth;
                height = nextHeight;
            }
            for (uint32_t level = 0; level != mipLevels; ++level)
                transition(
                    cmd,
                    level,
                    level + 1 == mipLevels ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                           : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        });
    destroyBuffer(staging);
    return image;
}

void Context::destroyBuffer(Buffer &buffer)
{
    if (buffer.buffer)
        vmaDestroyBuffer(d_allocator, buffer.buffer, buffer.allocation);
    buffer = {};
}

void Context::flush(Buffer const &buffer)
{
    VK_CHECK(vmaFlushAllocation(d_allocator, buffer.allocation, 0, VK_WHOLE_SIZE));
}

void Context::invalidate(Buffer const &buffer)
{
    VK_CHECK(vmaInvalidateAllocation(d_allocator, buffer.allocation, 0, VK_WHOLE_SIZE));
}

Image Context::createImage(
    VkExtent2D extent,
    VkFormat format,
    VkImageUsageFlags usage,
    VkImageAspectFlags aspect,
    uint32_t layers,
    uint32_t mipLevels,
    [[maybe_unused]] bool metalExport)
{
    VkImageCreateInfo imageInfo{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format;
    imageInfo.extent = {extent.width, extent.height, 1};
    imageInfo.mipLevels = mipLevels;
    imageInfo.arrayLayers = layers;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = usage;
#ifdef VK_USE_PLATFORM_METAL_EXT
    VkExportMetalObjectCreateInfoEXT const exportInfo{
        .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT,
        .exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT};
    if (metalExport)
        imageInfo.pNext = &exportInfo;
#endif

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocInfo.flags =
        VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT; // render targets get their own memory

    Image image;
    image.format = format;
    image.extent = extent;
    image.mipLevels = mipLevels;
    VK_CHECK(vmaCreateImage(
        d_allocator, &imageInfo, &allocInfo, &image.image, &image.allocation, nullptr));

    VkImageViewCreateInfo viewInfo{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = image.image;
    viewInfo.viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange = {aspect, 0, mipLevels, 0, layers};
    VK_CHECK(vkCreateImageView(d_device, &viewInfo, nullptr, &image.view));
    return image;
}

namespace
{

VkImageCreateInfo imageCreateInfo(ImageSpec const &spec)
{
    VkImageCreateInfo info{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = spec.format;
    info.extent = {spec.extent.width, spec.extent.height, 1};
    info.mipLevels = spec.mipLevels;
    info.arrayLayers = spec.layers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = spec.usage;
    return info;
}

} // namespace

// How much memory (and which alignment and memory types) an image would need.
VkMemoryRequirements Context::memoryRequirements(ImageSpec const &spec) const
{
    VkImageCreateInfo info = imageCreateInfo(spec);
#ifdef VK_USE_PLATFORM_METAL_EXT
    VkExportMetalObjectCreateInfoEXT const exportInfo{
        .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT,
        .exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT};
    if (spec.metalExport)
        info.pNext = &exportInfo;
#endif
    VkDeviceImageMemoryRequirements query{
        .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, .pCreateInfo = &info};
    VkMemoryRequirements2 requirements{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    vkGetDeviceImageMemoryRequirements(d_device, &query, &requirements);
    return requirements.memoryRequirements;
}

VmaAllocation Context::allocateShared(VkMemoryRequirements const &requirements)
{
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    allocInfo.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    VmaAllocation memory = nullptr;
    VK_CHECK(vmaAllocateMemory(d_allocator, &requirements, &allocInfo, &memory, nullptr));
    return memory;
}

Image Context::createImageAt(ImageSpec const &spec, VmaAllocation memory, VkDeviceSize offset)
{
    VkImageCreateInfo info = imageCreateInfo(spec);
#ifdef VK_USE_PLATFORM_METAL_EXT
    VkExportMetalObjectCreateInfoEXT const exportInfo{
        .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT,
        .exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT};
    if (spec.metalExport)
        info.pNext = &exportInfo;
#endif
    Image image;
    image.format = spec.format;
    image.extent = spec.extent;
    image.mipLevels = spec.mipLevels;
    VK_CHECK(vmaCreateAliasingImage2(d_allocator, memory, offset, &info, &image.image));

    VkImageViewCreateInfo viewInfo{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = image.image;
    viewInfo.viewType = spec.layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = spec.format;
    viewInfo.subresourceRange = {spec.aspect, 0, spec.mipLevels, 0, spec.layers};
    VK_CHECK(vkCreateImageView(d_device, &viewInfo, nullptr, &image.view));
    return image; // no allocation of its own: destroyImage leaves the memory alone
}

void Context::freeShared(VmaAllocation &memory)
{
    if (memory)
        vmaFreeMemory(d_allocator, memory);
    memory = nullptr;
}

VkImageView Context::createLayerView(Image const &image, VkImageAspectFlags aspect, uint32_t layer)
{
    VkImageViewCreateInfo viewInfo{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = image.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = image.format;
    viewInfo.subresourceRange = {aspect, 0, 1, layer, 1};
    VkImageView view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(d_device, &viewInfo, nullptr, &view));
    return view;
}

VkImageView Context::createMipView(Image const &image, VkImageAspectFlags aspect, uint32_t mip)
{
    VkImageViewCreateInfo viewInfo{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = image.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = image.format;
    viewInfo.subresourceRange = {aspect, mip, 1, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(d_device, &viewInfo, nullptr, &view));
    return view;
}

void Context::destroyImage(Image &image)
{
    if (image.view)
        vkDestroyImageView(d_device, image.view, nullptr);
    if (image.image)
        vmaDestroyImage(d_allocator, image.image, image.allocation);
    image = {};
}

void Context::waitIdle() const
{
    if (d_device)
        vkDeviceWaitIdle(d_device);
}

// A queue for async compute: from a compute-only family if there is one (it then runs beside
// graphics work on separate hardware queues), else from any other family that can compute.
// vk-bootstrap creates one queue in every family.
void Context::selectComputeQueue()
{
    std::vector<VkQueueFamilyProperties> const families = d_vkbPhysicalDevice.get_queue_families();
    auto const pick = [&](bool computeOnly) -> bool
    {
        for (size_t idx = 0; idx != families.size(); ++idx)
        {
            VkQueueFlags const flags = families[idx].queueFlags;
            bool const compute = (flags & VK_QUEUE_COMPUTE_BIT) != 0;
            bool const graphics = (flags & VK_QUEUE_GRAPHICS_BIT) != 0;
            if (idx == d_graphicsQueueFamily or not compute or (computeOnly and graphics))
                continue;
            d_computeQueueFamily = static_cast<uint32_t>(idx);
            vkGetDeviceQueue(d_device, d_computeQueueFamily, 0, &d_computeQueue);
            d_computeTimestamps = families[idx].timestampValidBits != 0;
            d_computeDedicated = not graphics;
            return true;
        }
        return false;
    };
    if (not pick(true))
        pick(false);
    if (d_computeQueue)
        log::info(
            "Async compute queue: family {}{}",
            d_computeQueueFamily,
            d_computeDedicated ? " (compute only)" : " (shares the graphics hardware)");
}

void memoryBarrier(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess)
{
    VkMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

void imageBarrier(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageAspectFlags aspect,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess)
{
    VkImageMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};

    VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

} // namespace grphx::gfx
