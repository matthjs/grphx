#pragma once

#include "gfx/context.hpp"

#include <array>
#include <vector>

namespace grphx::gfx
{

// Bindless resources: every texture, sampler and storage image lives in one big descriptor array.
// Shaders receive plain integer indices (e.g. via push constants) instead of per-draw descriptor
// sets. Buffers don't need descriptors at all: shaders access them through GPU pointers.
//
// Must match shaders/common.slang:
//   set 0, binding 0: Texture2D               gTextures[]
//   set 0, binding 1: SamplerState            gSamplers[]
//   set 0, binding 2: RWTexture2D<float4>     gStorageImages[]
//   set 0, binding 3: Texture2DArray          gTextureArrays[]
//   set 0, binding 4: SamplerComparisonState  gComparisonSamplers[]
class Bindless
{
    enum class Binding : uint32_t
    {
        Textures,
        Samplers,
        StorageImages,
        TextureArrays,
        ComparisonSamplers,
        Count,
    };
    static constexpr size_t kBindingCount = static_cast<size_t>(Binding::Count);
    // Below this many texture slots the renderer can't load its own render targets and
    // materials.
    static constexpr uint32_t kMinTextures = 64;

    // A range of descriptor slots with a free list.
    struct Slots
    {
        uint32_t              capacity = 0;
        uint32_t              next = 0;
        std::vector<uint32_t> freed;

        uint32_t allocate();
        void release(uint32_t index) { freed.push_back(index); }
    };

    Context                          &d_context;
    VkDescriptorSetLayout             d_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool                  d_pool = VK_NULL_HANDLE;
    VkDescriptorSet                   d_set = VK_NULL_HANDLE;
    VkPipelineLayout                  d_pipelineLayout = VK_NULL_HANDLE;
    std::array<Slots, kBindingCount>  d_slots{};

    public:
        // Guaranteed minimum push constant size on every Vulkan device.
        static constexpr uint32_t kPushConstantSize = 128;

        explicit Bindless(Context &context);
        ~Bindless();
        Bindless(Bindless const &) = delete;
        Bindless &operator=(Bindless const &) = delete;

        uint32_t addTexture(
            VkImageView view, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        void updateTexture(
            uint32_t index,
            VkImageView view,
            VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        uint32_t addTextureArray(
            VkImageView view, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        void updateTextureArray(
            uint32_t index,
            VkImageView view,
            VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        // Frees a texture slot for reuse; the GPU must be done with it.
        void releaseTexture(uint32_t index);
        uint32_t addStorageImage(VkImageView view);
        void updateStorageImage(uint32_t index, VkImageView view);

        uint32_t addSampler(VkSampler sampler);
        uint32_t addComparisonSampler(VkSampler sampler);

        // Binds the global descriptor set; one call per command buffer and bind point.
        void bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint) const;

        // Every pipeline shares this layout: the bindless set + 128 bytes of push constants.
        VkPipelineLayout pipelineLayout() const { return d_pipelineLayout; }

    private:
        void fitToDevice();
        bool layoutSupported() const;
        std::array<VkDescriptorSetLayoutBinding, kBindingCount> layoutBindings() const;
        void write(
            Binding binding,
            uint32_t index,
            VkImageView view,
            VkImageLayout layout,
            VkSampler sampler = VK_NULL_HANDLE);
};

} // namespace grphx::gfx
