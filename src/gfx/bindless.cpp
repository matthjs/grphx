#include "gfx/bindless.hpp"

#include "core/log.hpp"

#include <algorithm>
#include <array>

namespace grphx::gfx {

namespace {
enum Binding : uint32_t { kSampledImages = 0, kSamplers = 1, kStorageImages = 2 };
} // namespace

uint32_t Bindless::Slots::allocate() {
    if (!freed.empty()) {
        uint32_t index = freed.back();
        freed.pop_back();
        return index;
    }
    if (next >= capacity)
        fatal("Bindless descriptor array is full");
    return next++;
}

Bindless::Bindless(Context& context) : context_(context) {
    const auto& limits = context.properties12;
    sampledImages_.capacity = std::min(16384u, limits.maxDescriptorSetUpdateAfterBindSampledImages);
    samplers_.capacity = std::min(128u, limits.maxDescriptorSetUpdateAfterBindSamplers);
    storageImages_.capacity = std::min(4096u, limits.maxDescriptorSetUpdateAfterBindStorageImages);

    const std::array<VkDescriptorSetLayoutBinding, 3> bindings{{
        {kSampledImages, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, sampledImages_.capacity, VK_SHADER_STAGE_ALL, nullptr},
        {kSamplers, VK_DESCRIPTOR_TYPE_SAMPLER, samplers_.capacity, VK_SHADER_STAGE_ALL, nullptr},
        {kStorageImages, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storageImages_.capacity, VK_SHADER_STAGE_ALL, nullptr},
    }};
    // Partially bound: unused slots may stay empty. Update-after-bind: slots can be filled while the set is bound.
    const VkDescriptorBindingFlags flags =
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    const std::array<VkDescriptorBindingFlags, 3> bindingFlags{flags, flags, flags};

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsInfo.bindingCount = static_cast<uint32_t>(bindingFlags.size());
    flagsInfo.pBindingFlags = bindingFlags.data();

    VkDescriptorSetLayoutCreateInfo layoutInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(context.device, &layoutInfo, nullptr, &setLayout_));

    const std::array<VkDescriptorPoolSize, 3> poolSizes{{
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, sampledImages_.capacity},
        {VK_DESCRIPTOR_TYPE_SAMPLER, samplers_.capacity},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storageImages_.capacity},
    }};
    VkDescriptorPoolCreateInfo poolInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    VK_CHECK(vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &pool_));

    VkDescriptorSetAllocateInfo allocInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = pool_;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &setLayout_;
    VK_CHECK(vkAllocateDescriptorSets(context.device, &allocInfo, &set_));

    VkPushConstantRange pushRange{VK_SHADER_STAGE_ALL, 0, kPushConstantSize};
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &setLayout_;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;
    VK_CHECK(vkCreatePipelineLayout(context.device, &pipelineLayoutInfo, nullptr, &pipelineLayout_));

    log::info("Bindless: {} textures, {} samplers, {} storage images", sampledImages_.capacity,
              samplers_.capacity, storageImages_.capacity);
}

Bindless::~Bindless() {
    vkDestroyPipelineLayout(context_.device, pipelineLayout_, nullptr);
    vkDestroyDescriptorPool(context_.device, pool_, nullptr);
    vkDestroyDescriptorSetLayout(context_.device, setLayout_, nullptr);
}

void Bindless::writeImage(uint32_t binding, VkDescriptorType type, uint32_t index, VkImageView view,
                          VkImageLayout layout) {
    VkDescriptorImageInfo imageInfo{VK_NULL_HANDLE, view, layout};
    VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set_;
    write.dstBinding = binding;
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(context_.device, 1, &write, 0, nullptr);
}

uint32_t Bindless::addSampledImage(VkImageView view, VkImageLayout layout) {
    uint32_t index = sampledImages_.allocate();
    updateSampledImage(index, view, layout);
    return index;
}

void Bindless::updateSampledImage(uint32_t index, VkImageView view, VkImageLayout layout) {
    writeImage(kSampledImages, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, index, view, layout);
}

void Bindless::removeSampledImage(uint32_t index) { sampledImages_.release(index); }

uint32_t Bindless::addSampler(VkSampler sampler) {
    uint32_t index = samplers_.allocate();
    VkDescriptorImageInfo imageInfo{sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set_;
    write.dstBinding = kSamplers;
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(context_.device, 1, &write, 0, nullptr);
    return index;
}

uint32_t Bindless::addStorageImage(VkImageView view) {
    uint32_t index = storageImages_.allocate();
    updateStorageImage(index, view);
    return index;
}

void Bindless::updateStorageImage(uint32_t index, VkImageView view) {
    writeImage(kStorageImages, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, index, view, VK_IMAGE_LAYOUT_GENERAL);
}

void Bindless::removeStorageImage(uint32_t index) { storageImages_.release(index); }

void Bindless::bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint) const {
    vkCmdBindDescriptorSets(cmd, bindPoint, pipelineLayout_, 0, 1, &set_, 0, nullptr);
}

} // namespace grphx::gfx
