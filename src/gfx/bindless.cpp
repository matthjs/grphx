#include "gfx/bindless.hpp"

#include "core/log.hpp"

#include <algorithm>

namespace grphx::gfx
{

namespace
{

constexpr std::array<VkDescriptorType, 5> kDescriptorTypes{
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER,
};

} // namespace

uint32_t Bindless::Slots::allocate()
{
    if (not freed.empty())
    {
        uint32_t const index = freed.back();
        freed.pop_back();
        return index;
    }
    if (next >= capacity)
        fatal("Bindless descriptor array is full");
    return next++;
}

Bindless::Bindless(Context &context) :
    d_context(context)
{
    auto const &limits = context.properties12();
    uint32_t const images =
        std::min(16384u, limits.maxDescriptorSetUpdateAfterBindSampledImages / 2);
    uint32_t const samplers = std::min(128u, limits.maxDescriptorSetUpdateAfterBindSamplers / 2);
    d_slots[static_cast<size_t>(Binding::Textures)].capacity = images;
    d_slots[static_cast<size_t>(Binding::Samplers)].capacity = samplers;
    d_slots[static_cast<size_t>(Binding::StorageImages)].capacity =
        std::min(4096u, limits.maxDescriptorSetUpdateAfterBindStorageImages);
    d_slots[static_cast<size_t>(Binding::TextureArrays)].capacity = std::min(1024u, images);
    d_slots[static_cast<size_t>(Binding::ComparisonSamplers)].capacity = std::min(16u, samplers);

    std::array<VkDescriptorSetLayoutBinding, kBindingCount> bindings{};
    std::array<VkDescriptorPoolSize, kBindingCount> poolSizes{};
    std::array<VkDescriptorBindingFlags, kBindingCount> bindingFlags{};
    for (size_t idx = 0; idx != kBindingCount; ++idx)
    {
        bindings[idx] = {
            static_cast<uint32_t>(idx),
            kDescriptorTypes[idx],
            d_slots[idx].capacity,
            VK_SHADER_STAGE_ALL,
            nullptr};
        poolSizes[idx] = {kDescriptorTypes[idx], d_slots[idx].capacity};
        // Partially bound: unused slots may stay empty. Update-after-bind: slots can be filled
        // while the set is bound.
        bindingFlags[idx] =
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    }

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsInfo.bindingCount = static_cast<uint32_t>(bindingFlags.size());
    flagsInfo.pBindingFlags = bindingFlags.data();

    VkDescriptorSetLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(context.device(), &layoutInfo, nullptr, &d_setLayout));

    VkDescriptorPoolCreateInfo poolInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    VK_CHECK(vkCreateDescriptorPool(context.device(), &poolInfo, nullptr, &d_pool));

    VkDescriptorSetAllocateInfo allocInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = d_pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &d_setLayout;
    VK_CHECK(vkAllocateDescriptorSets(context.device(), &allocInfo, &d_set));

    VkPushConstantRange const pushRange{VK_SHADER_STAGE_ALL, 0, kPushConstantSize};
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &d_setLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;
    VK_CHECK(
        vkCreatePipelineLayout(context.device(), &pipelineLayoutInfo, nullptr, &d_pipelineLayout));

    log::info("Bindless: {} textures, {} samplers", images, samplers);
}

Bindless::~Bindless()
{
    vkDestroyPipelineLayout(d_context.device(), d_pipelineLayout, nullptr);
    vkDestroyDescriptorPool(d_context.device(), d_pool, nullptr);
    vkDestroyDescriptorSetLayout(d_context.device(), d_setLayout, nullptr);
}

void Bindless::write(
    Binding binding, uint32_t index, VkImageView view, VkImageLayout layout, VkSampler sampler)
{
    VkDescriptorImageInfo imageInfo{sampler, view, layout};
    VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = d_set;
    write.dstBinding = static_cast<uint32_t>(binding);
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType = kDescriptorTypes[static_cast<size_t>(binding)];
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(d_context.device(), 1, &write, 0, nullptr);
}

uint32_t Bindless::addTexture(VkImageView view, VkImageLayout layout)
{
    uint32_t const index = d_slots[static_cast<size_t>(Binding::Textures)].allocate();
    updateTexture(index, view, layout);
    return index;
}

void Bindless::updateTexture(uint32_t index, VkImageView view, VkImageLayout layout)
{
    write(Binding::Textures, index, view, layout);
}

uint32_t Bindless::addTextureArray(VkImageView view, VkImageLayout layout)
{
    uint32_t const index = d_slots[static_cast<size_t>(Binding::TextureArrays)].allocate();
    updateTextureArray(index, view, layout);
    return index;
}

void Bindless::updateTextureArray(uint32_t index, VkImageView view, VkImageLayout layout)
{
    write(Binding::TextureArrays, index, view, layout);
}

uint32_t Bindless::addStorageImage(VkImageView view)
{
    uint32_t const index = d_slots[static_cast<size_t>(Binding::StorageImages)].allocate();
    updateStorageImage(index, view);
    return index;
}

void Bindless::updateStorageImage(uint32_t index, VkImageView view)
{
    write(Binding::StorageImages, index, view, VK_IMAGE_LAYOUT_GENERAL);
}

uint32_t Bindless::addSampler(VkSampler sampler)
{
    uint32_t const index = d_slots[static_cast<size_t>(Binding::Samplers)].allocate();
    write(Binding::Samplers, index, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, sampler);
    return index;
}

uint32_t Bindless::addComparisonSampler(VkSampler sampler)
{
    uint32_t const index = d_slots[static_cast<size_t>(Binding::ComparisonSamplers)].allocate();
    write(Binding::ComparisonSamplers, index, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, sampler);
    return index;
}

void Bindless::bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint) const
{
    vkCmdBindDescriptorSets(cmd, bindPoint, d_pipelineLayout, 0, 1, &d_set, 0, nullptr);
}

} // namespace grphx::gfx
