#pragma once

#include "gfx/context.hpp"

#include <vector>

namespace grphx::gfx {

// Bindless resources: every texture, sampler and storage image lives in one big descriptor array.
// Shaders receive plain integer indices (e.g. via push constants) instead of per-draw descriptor sets.
// Buffers don't need descriptors at all: shaders access them through GPU pointers (buffer device address).
//
// Must match shaders/common.slang:
//   set 0, binding 0: Texture2D gTextures[]
//   set 0, binding 1: SamplerState gSamplers[]
//   set 0, binding 2: RWTexture2D<float4> gStorageImages[]
class Bindless {
public:
    static constexpr uint32_t kPushConstantSize = 128; // guaranteed minimum on every Vulkan device

    explicit Bindless(Context& context);
    ~Bindless();
    Bindless(const Bindless&) = delete;
    Bindless& operator=(const Bindless&) = delete;

    uint32_t addSampledImage(VkImageView view, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    void updateSampledImage(uint32_t index, VkImageView view,
                            VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    void removeSampledImage(uint32_t index);

    uint32_t addSampler(VkSampler sampler);

    uint32_t addStorageImage(VkImageView view);
    void updateStorageImage(uint32_t index, VkImageView view);
    void removeStorageImage(uint32_t index);

    // Binds the global descriptor set; one call per command buffer and bind point.
    void bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint) const;

    // Every pipeline shares this layout: the bindless set + 128 bytes of push constants.
    VkPipelineLayout pipelineLayout() const { return pipelineLayout_; }

private:
    struct Slots {
        uint32_t capacity = 0;
        uint32_t next = 0;
        std::vector<uint32_t> freed;
        uint32_t allocate();
        void release(uint32_t index) { freed.push_back(index); }
    };

    void writeImage(uint32_t binding, VkDescriptorType type, uint32_t index, VkImageView view, VkImageLayout layout);

    Context& context_;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    Slots sampledImages_, samplers_, storageImages_;
};

} // namespace grphx::gfx
