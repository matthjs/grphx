#include "gfx/bindless.hpp"

#include "core/log.hpp"

#include <algorithm>
#include <array>

namespace grphx::gfx
{

namespace
{
enum Binding : uint32_t
{
    SampledImagesBinding = 0,
    SamplersBinding = 1,
    StorageImagesBinding = 2
};
} // namespace

uint32_t Bindless::Slots::allocate()
{
    if (not freed.empty())
    {
        uint32_t index = freed.back();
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
    d_sampledImages.capacity =
        std::min(16384u, limits.maxDescriptorSetUpdateAfterBindSampledImages);
    d_samplers.capacity = std::min(128u, limits.maxDescriptorSetUpdateAfterBindSamplers);
    d_storageImages.capacity = std::min(4096u, limits.maxDescriptorSetUpdateAfterBindStorageImages);

    std::array<VkDescriptorSetLayoutBinding, 3> const bindings{{
        {SampledImagesBinding,
         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         d_sampledImages.capacity,
         VK_SHADER_STAGE_ALL,
         nullptr},
        {SamplersBinding,
         VK_DESCRIPTOR_TYPE_SAMPLER,
         d_samplers.capacity,
         VK_SHADER_STAGE_ALL,
         nullptr},
        {StorageImagesBinding,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         d_storageImages.capacity,
         VK_SHADER_STAGE_ALL,
         nullptr},
    }};
    // Partially bound: unused slots may stay empty. Update-after-bind: slots can be filled while
    // the set is bound.
    VkDescriptorBindingFlags const flags =
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    std::array<VkDescriptorBindingFlags, 3> const bindingFlags{flags, flags, flags};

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

    std::array<VkDescriptorPoolSize, 3> const poolSizes{{
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, d_sampledImages.capacity},
        {VK_DESCRIPTOR_TYPE_SAMPLER, d_samplers.capacity},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, d_storageImages.capacity},
    }};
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

    VkPushConstantRange pushRange{VK_SHADER_STAGE_ALL, 0, kPushConstantSize};
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &d_setLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;
    VK_CHECK(
        vkCreatePipelineLayout(context.device(), &pipelineLayoutInfo, nullptr, &d_pipelineLayout));

    log::info(
        "Bindless: {} textures, {} samplers, {} storage images",
        d_sampledImages.capacity,
        d_samplers.capacity,
        d_storageImages.capacity);
}

Bindless::~Bindless()
{
    vkDestroyPipelineLayout(d_context.device(), d_pipelineLayout, nullptr);
    vkDestroyDescriptorPool(d_context.device(), d_pool, nullptr);
    vkDestroyDescriptorSetLayout(d_context.device(), d_setLayout, nullptr);
}

void Bindless::writeImage(
    uint32_t binding, VkDescriptorType type, uint32_t index, VkImageView view, VkImageLayout layout)
{
    VkDescriptorImageInfo imageInfo{VK_NULL_HANDLE, view, layout};
    VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = d_set;
    write.dstBinding = binding;
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(d_context.device(), 1, &write, 0, nullptr);
}

uint32_t Bindless::addSampledImage(VkImageView view, VkImageLayout layout)
{
    uint32_t index = d_sampledImages.allocate();
    updateSampledImage(index, view, layout);
    return index;
}

void Bindless::updateSampledImage(uint32_t index, VkImageView view, VkImageLayout layout)
{
    writeImage(SampledImagesBinding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, index, view, layout);
}

void Bindless::removeSampledImage(uint32_t index)
{
    d_sampledImages.release(index);
}

uint32_t Bindless::addSampler(VkSampler sampler)
{
    uint32_t index = d_samplers.allocate();
    VkDescriptorImageInfo imageInfo{sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = d_set;
    write.dstBinding = SamplersBinding;
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(d_context.device(), 1, &write, 0, nullptr);
    return index;
}

uint32_t Bindless::addStorageImage(VkImageView view)
{
    uint32_t index = d_storageImages.allocate();
    updateStorageImage(index, view);
    return index;
}

void Bindless::updateStorageImage(uint32_t index, VkImageView view)
{
    writeImage(
        StorageImagesBinding,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        index,
        view,
        VK_IMAGE_LAYOUT_GENERAL);
}

void Bindless::removeStorageImage(uint32_t index)
{
    d_storageImages.release(index);
}

void Bindless::bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint) const
{
    vkCmdBindDescriptorSets(cmd, bindPoint, d_pipelineLayout, 0, 1, &d_set, 0, nullptr);
}

} // namespace grphx::gfx
